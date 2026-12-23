"""``python -m noisefloor.reanalysis build|analyze|verify|report`` (E2 and public E3).

``verify`` recomputes every board from its pinned snapshot and compares it with the banked JSON,
with no tolerance (:func:`noisefloor.reanalysis.e2.verify_artifacts` says what is compared and
how). When a file differs it names each differing value, then re-derives every claim in
``artifacts/claims.json`` on that artifact from the recomputed values and says whether the
number the documents show would change; the verdict stays FAIL either way, and stays the last
line even when the claims cannot be compared. ``report --check`` compares the confidence
reports with what the banked results render to and writes nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from noisefloor import claims
from noisefloor.reanalysis import e2, report


def claim_lines(differing: Mapping[str, tuple[Any, Any]]) -> list[str]:
    """``claim <id>: <banked> -> <fresh> (unchanged|CHANGED)`` for each claim on these artifacts.

    Both values are derived the way claimcheck and freshness derive them (:mod:`noisefloor.claims`):
    from the banked tree and from the recomputed one. A missing registry or claimcheck gives one
    ``claims not compared: <why>`` line instead.
    """
    try:
        found = claims.compare(differing, e2.REPO)
    except claims.UnavailableError as exc:
        return [f"claims not compared: {exc}"]
    if not found:
        return ["no claim reads the artifacts that differ"]
    changed = sum(c.changed for c in found)
    return [
        *(c.describe() for c in found),
        f"claims on the artifacts that differ: {len(found) - changed} unchanged, {changed} CHANGED",
    ]


def stale_reports(boards: Sequence[str]) -> list[str]:
    """Leaderboard reports that are missing or differ from what their banked files render to."""
    stale = []
    for board in boards:
        base = report.REPO / "artifacts" / "e2" / board
        results = json.loads((base / "results.json").read_text())
        manifest = json.loads((base / "manifest.json").read_text())
        path = report.REPO / "docs" / "leaderboards" / f"{board}.md"
        if not path.is_file() or path.read_text() != report.render(board, results, manifest):
            stale.append(path.relative_to(report.REPO).as_posix())
    return stale


def _verify(boards: tuple[str, ...]) -> int:
    found = e2.verify_artifacts(boards)
    for problem in found.problems:
        print(f"problem: {problem}")
    if found.differing:
        try:
            lines = claim_lines(found.differing)
        except Exception as exc:  # whatever claimcheck raises, the verdict stays the last line
            lines = [f"claims not compared: {type(exc).__name__}: {exc}"]
        for line in lines:
            print(line)
    verdict = "PASS" if not found.problems else f"FAIL {len(found.problems)} problems"
    print(f"E2-VERIFY: {verdict}")
    return 0 if not found.problems else 1


def _report(boards: tuple[str, ...], check: bool) -> int:
    if not check:
        for path in report.write_reports(boards):
            print(f"wrote {path.relative_to(report.REPO)}")
        return 0
    stale = stale_reports(boards)
    if stale:
        print(f"leaderboard reports: STALE {', '.join(stale)}")
        print("(python -m noisefloor.reanalysis report rewrites them from the banked results)")
        return 1
    print(f"leaderboard reports current ({', '.join(boards)})")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one stage of the reanalysis."""
    parser = argparse.ArgumentParser(prog="python -m noisefloor.reanalysis")
    parser.add_argument("--verify", action="store_true", help="same as the verify command")
    sub = parser.add_subparsers(dest="command")
    b = sub.add_parser("build", help="snapshot and manifest from a raw fetch")
    b.add_argument("board", choices=e2.BOARDS)
    b.add_argument("raw", type=Path)
    a = sub.add_parser("analyze", help="compute and bank the results")
    a.add_argument("boards", nargs="*", default=list(e2.BOARDS))
    v = sub.add_parser("verify", help="recompute and compare with the banked results")
    v.add_argument("boards", nargs="*", default=list(e2.BOARDS))
    r = sub.add_parser("report", help="write docs/leaderboards/<board>.md")
    r.add_argument("boards", nargs="*", default=list(e2.BOARDS))
    r.add_argument(
        "--check", action="store_true", help="compare with docs/leaderboards/; write nothing"
    )
    args = parser.parse_args(argv)
    if args.verify or args.command == "verify":
        return _verify(tuple(getattr(args, "boards", None) or e2.BOARDS))
    if args.command == "build":
        builder = e2.build_tb2 if args.board == "tb2" else e2.build_epoch
        manifest = builder(args.raw)
        print(f"built {manifest['snapshot']} ({manifest['sha256'][:12]})")
        return 0
    if args.command == "analyze":
        results = e2.analyze(tuple(args.boards))
        for board, res in results.items():
            q1 = res["sets"]["primary"]["q1"]
            print(f"{board}: {q1['n_supported']} of {q1['n_pairs']} adjacent pairs supported")
        return 0
    if args.command == "report":
        return _report(tuple(args.boards), args.check)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
