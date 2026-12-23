#!/usr/bin/env python3
"""e0_coverage_check: is artifacts/e0/coverage.json what its recorded generator writes?

Usage::

    uv run python tools/e0_coverage_check.py

E0 part 1 (prereg/0003, synthetic data) was banked by ``python -m noisefloor.e0_run bank
prereg/0003-e0-coverage-grid-part1.md``, the command its ``generator`` field records. This check
calls that bank function (pinned ``e0_run.py``, called, never edited) on prereg 0003 alone, into
a temporary directory whose ``raw/`` links to ``artifacts/e0/raw``, and compares the bytes it
writes with the banked file, naming each value that differs. It writes nothing in the
repository. It never banks prereg 0005: E0 part 2 has its own artifact and stopping rule.

``e0_run.bank`` reads the frozen preregistration as committed in HEAD, so the check needs a git
clone; from a source archive it prints SKIPPED. Last line: ``E0-COVERAGE: PASS``,
``E0-COVERAGE: FAIL <n> problems``, or ``E0-COVERAGE: SKIPPED (not a git clone)``; exit 0 on
PASS or SKIPPED, 1 on FAIL.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from noisefloor import e0_run
from noisefloor.reanalysis.e2 import MAX_SHOWN, differences

REPO = Path(__file__).resolve().parent.parent
PREREG = REPO / "prereg" / "0003-e0-coverage-grid-part1.md"
BANKED = REPO / "artifacts" / "e0" / "coverage.json"
RAW = REPO / "artifacts" / "e0" / "raw"
SAME_VALUES = "every value is equal; only the file's formatting differs"


def in_git_clone(repo: Path = REPO) -> bool:
    """True if ``repo`` is inside a git work tree."""
    proc = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and proc.stdout.strip() == "true"


def regenerate(raw: Path = RAW, prereg: Path = PREREG) -> str:
    """The text ``e0_run.bank`` writes for the base grid from the rows in ``raw``.

    The bank goes to a temporary directory, so nothing in the repository is written.
    """
    with tempfile.TemporaryDirectory(prefix="e0-coverage-check-") as tmp:
        root = Path(tmp)
        (root / "raw").symlink_to(raw.resolve(), target_is_directory=True)
        e0_run.bank([prereg], root=root)
        return (root / "coverage.json").read_text()


def check(banked: Path = BANKED, raw: Path = RAW, prereg: Path = PREREG) -> list[str]:
    """One line per value in which the banked file differs from a fresh bank (empty if none)."""
    fresh = regenerate(raw, prereg)
    text = banked.read_text()
    if text == fresh:
        return []
    try:
        old = json.loads(text)
    except ValueError:
        return [f"{banked.name} is not valid JSON"]
    diffs = differences(old, json.loads(fresh))
    return [d.describe() for d in diffs] or [SAME_VALUES]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tools/e0_coverage_check.py",
        description="Compare artifacts/e0/coverage.json with what its generator writes now.",
    )
    parser.parse_args(argv)
    shown = "artifacts/e0/coverage.json"
    if not in_git_clone():
        print("e0_run bank reads prereg/0003 as committed in HEAD, so this check needs a git clone")
        print("E0-COVERAGE: SKIPPED (not a git clone)")
        return 0
    try:
        problems = check(BANKED, RAW, PREREG)
    except ValueError as exc:  # e0_run.bank refuses, e.g. a preregistration that changed
        print(f"problem: {exc}")
        print("E0-COVERAGE: FAIL 1 problems")
        return 1
    if not problems:
        print(f"E0-COVERAGE: PASS ({shown} is what {e0_run.__name__} bank writes for prereg 0003)")
        return 0
    print(f"problem: {shown} differs from what its generator writes now:")
    for line in problems[:MAX_SHOWN]:
        print(f"    {line}")
    if len(problems) > MAX_SHOWN:
        print(f"    and {len(problems) - MAX_SHOWN} more")
    print(f"E0-COVERAGE: FAIL {len(problems)} problems")
    return 1


if __name__ == "__main__":
    sys.exit(main())
