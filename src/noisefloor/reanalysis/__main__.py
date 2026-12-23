"""``python -m noisefloor.reanalysis build|analyze|verify|report`` (E2 and public E3).

``verify`` recomputes every board from its pinned snapshot and requires byte-identical JSON
(:func:`noisefloor.reanalysis.e2.verify_artifacts`). When a file differs it names each
differing value, then re-derives every claim in ``artifacts/claims.json`` on that artifact
from the recomputed values and says whether the number the documents show would change; the
verdict stays FAIL either way. ``report --check`` compares the confidence reports with what
the banked results render to and writes nothing.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

from noisefloor.reanalysis import e2, report

CLAIMCHECK = Path(__file__).resolve().parents[3] / "tools" / "claimcheck.py"


def _claimcheck() -> ModuleType | None:
    """``tools/claimcheck.py`` (a script, so loaded by path), or None if this copy lacks it."""
    if not CLAIMCHECK.is_file():
        return None
    name = "reanalysis_claimcheck"
    spec = importlib.util.spec_from_file_location(name, CLAIMCHECK)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # its dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


def _claim_value(cc: ModuleType, tree: Any, claim: Mapping[str, Any]) -> str:
    """The document string a claim derives from a tree, or the reason it cannot.

    The same steps as claimcheck's ``derive_claim``, on a tree in memory instead of a file.
    """
    pointer, where, fld, spec = (claim.get(k) for k in ("pointer", "where", "field", "format"))
    if not (
        isinstance(pointer, str | None)
        and isinstance(where, dict | None)
        and isinstance(fld, str | None)
        and isinstance(spec, str | None)
    ):
        return "(error: the claim's pointer, where, field, or format has the wrong type)"
    try:
        value = cc.resolve_pointer(tree, pointer or "")
        if claim.get("derive") is not None:
            value = cc.derive(value, str(claim["derive"]), where, fld)
        return str(cc.format_value(value, spec))
    except cc.ClaimError as exc:
        return f"(error: {exc})"


def claim_lines(differing: Mapping[str, tuple[Any, Any]]) -> list[str]:
    """``claim <id>: <banked> -> <fresh> (unchanged|CHANGED)`` for each claim on these artifacts.

    Both values are derived the way claimcheck and freshness derive them: from the banked tree
    and from the recomputed one.
    """
    cc = _claimcheck()
    if cc is None:
        return ["claims not compared: tools/claimcheck.py is not in this copy"]
    claims, registry_problems = cc.load_registry(e2.REPO, cc.REGISTRY)
    if registry_problems and not claims:
        return [f"claims not compared: {registry_problems[0]}"]
    lines, changed = [], 0
    for cid, claim in claims.items():
        artifact = claim.get("artifact")
        if not isinstance(artifact, str) or artifact not in differing:
            continue
        banked, fresh = (_claim_value(cc, tree, claim) for tree in differing[artifact])
        changed += banked != fresh
        status = "unchanged" if banked == fresh else "CHANGED"
        lines.append(f"claim {cid}: {banked} -> {fresh} ({status})")
    if not lines:
        return ["no claim reads the artifacts that differ"]
    unchanged = len(lines) - changed
    return [
        *lines,
        f"claims on the artifacts that differ: {unchanged} unchanged, {changed} CHANGED",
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
        for line in claim_lines(found.differing):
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
