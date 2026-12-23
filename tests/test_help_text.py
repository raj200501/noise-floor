"""The Makefile's help line for reproduce and CI's step name say what each one runs."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_reproduce_help_names_both_reanalyses() -> None:
    exe = shutil.which("make")
    assert exe is not None, "make is required (the documented entry point is make test)"
    proc = subprocess.run(
        [exe, "-s", "help"], cwd=REPO, capture_output=True, text=True, timeout=60, check=True
    )
    lines = [ln.split(None, 1) for ln in proc.stdout.splitlines() if ln.strip()]
    help_for = {words[0]: words[1] for words in lines if len(words) == 2}
    # E2's results.json holds E3's bounds on the public data (its q3), and reproduce re-derives it.
    assert help_for["reproduce"] == (
        "recompute E2 and E3 from the pinned snapshots and check the derived files"
    )


def test_ci_step_name_lists_what_make_ci_runs() -> None:
    text = (REPO / ".github" / "workflows" / "ci.yml").read_text()
    names = re.findall(r"^\s*- name:\s*(.+?)\s*$", text, re.M)
    step = [n for n in names if n.startswith("ci (")]
    assert step == [
        "ci (lint, typecheck, test, offline demo, secrets scan, claim, freshness, and"
        " preregistration checks)"
    ]
    make = (REPO / "Makefile").read_text()
    prereqs = re.search(r"^ci:(.*)$", make, re.M)
    assert prereqs is not None
    # Every prerequisite of make ci is named in the step, in order (D-053 added the scan, D-064
    # the claim, freshness, and preregistration checks).
    assert prereqs.group(1).split() == [
        "lint",
        "typecheck",
        "test",
        "demo",
        "secrets-scan",
        "claimcheck",
        "freshness",
        "prereg-verify",
    ]
