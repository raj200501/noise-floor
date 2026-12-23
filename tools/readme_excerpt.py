"""The README quickstart's output, abridged: synthetic data, checked against a fresh run.

README.md's quickstart runs ``evalstats report fixtures/demo/synthetic_results.csv`` and shows
part of what it prints in a fenced block whose info string is
``text from=artifacts/demo/readme-excerpt.txt``; ``tools/claimcheck.py`` requires that block to
equal the file. This script runs the same command through ``evalstats.cli`` and writes
``artifacts/demo/readme-excerpt.txt``: the report's synthetic-data line first (the fixture's rows
are synthetic, with planted effects; they are not model results), then the rank table, then the
adjacent orderings' summary line and table. The input summary and method lines are left out, so
the excerpt fits the README's column. Usage: ``python tools/readme_excerpt.py`` (``--check``
writes nothing and fails if the file differs from a fresh run).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
from collections.abc import Sequence
from pathlib import Path

from evalstats import cli
from evalstats.report import SYNTHETIC_NOTE

REPO = Path(__file__).resolve().parent.parent
FIXTURE = Path("fixtures") / "demo" / "synthetic_results.csv"
OUT = REPO / "artifacts" / "demo" / "readme-excerpt.txt"
ADJACENT = "## Adjacent orderings"


class ExcerptError(RuntimeError):
    """The report no longer has the parts the excerpt is cut from."""


def report_text() -> str:
    """What the quickstart command prints (stdout only; stderr is left out)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(["report", str(REPO / FIXTURE)])
    if code != 0:
        raise ExcerptError(f"evalstats report {FIXTURE} exited {code}: {err.getvalue().strip()}")
    return out.getvalue()


def _table(lines: list[str], start: int) -> list[str]:
    """The pipe table that begins at or after ``start``."""
    first = next((i for i in range(start, len(lines)) if lines[i].startswith("|")), None)
    if first is None:
        raise ExcerptError("the report has no table where one was expected")
    end = first
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    return lines[first:end]


def excerpt(report: str) -> str:
    """The synthetic-data line, the rank table, and the adjacent orderings, in that order."""
    lines = report.splitlines()
    if SYNTHETIC_NOTE not in lines:
        raise ExcerptError("the report does not say that its rows are synthetic")
    ranks = _table(lines, 0)
    if ADJACENT not in lines:
        raise ExcerptError(f"the report has no {ADJACENT!r} section")
    at = lines.index(ADJACENT) + 1
    summary = next((i for i in range(at, len(lines)) if lines[i].strip()), None)
    if summary is None or lines[summary].startswith("|"):
        raise ExcerptError(f"the {ADJACENT!r} section has no summary line")
    pairs = _table(lines, summary + 1)
    return "\n".join([SYNTHETIC_NOTE, "", *ranks, "", lines[summary], "", *pairs]) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Write the excerpt, or with ``--check`` compare it with a fresh run."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check", action="store_true", help="fail if the banked file differs; write nothing"
    )
    args = parser.parse_args(list(argv) if argv is not None else [])
    try:
        text = excerpt(report_text())
    except ExcerptError as exc:
        print(f"README-EXCERPT: FAIL {exc}")
        return 1
    shown = OUT.relative_to(REPO)
    if args.check:
        same = OUT.exists() and OUT.read_text(encoding="utf-8") == text
        print(f"README-EXCERPT: {'PASS' if same else 'FAIL'} {shown}")
        return 0 if same else 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {shown}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
