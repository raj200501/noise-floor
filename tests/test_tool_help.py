"""Tools explain themselves: --help prints usage, exits 0, and writes nothing (REPRO-9).

Also the Makefile's help and ci rules, and the CI checkout that the secrets scan needs.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
# Every tool here acted on any argument before it had a parser (noise_floor, validity_summary
# and budget ran, prepush would start a fresh-clone build); prereg and review are kept honest.
TOOLS = (
    "noise_floor.py",
    "validity_summary.py",
    "budget.py",
    "prepush.py",
    "secrets_scan.py",
    "prereg.py",
    "review.py",
)


def tracked_mtimes() -> dict[str, int]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=REPO, capture_output=True, check=True)
    mtimes = {}
    for name in (f.decode() for f in out.stdout.split(b"\0") if f):
        path = REPO / name
        if path.is_file():
            mtimes[name] = path.stat().st_mtime_ns
    return mtimes


def status() -> str:
    cmd = ["git", "status", "--porcelain", "--untracked-files=all"]
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=True).stdout


@pytest.mark.parametrize("tool", TOOLS)
def test_help_exits_zero_and_writes_nothing(tool: str, tmp_path: Path) -> None:
    before, before_status = tracked_mtimes(), status()
    # GIT_DIR points nowhere, so a tool that ignored --help and reached git (prepush would clone
    # and build) fails at once instead of running.
    env = {**os.environ, "GIT_DIR": str(tmp_path / "no-git")}
    proc = subprocess.run(
        [sys.executable, str(REPO / "tools" / tool), "--help"],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith("usage:"), proc.stdout[:200]
    assert tracked_mtimes() == before
    assert status() == before_status


def make(*args: str) -> subprocess.CompletedProcess[str]:
    exe = shutil.which("make")
    assert exe is not None, "make is required (the documented entry point is make test)"
    return subprocess.run(
        [exe, "--no-print-directory", *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def phony_targets() -> list[str]:
    text = (REPO / "Makefile").read_text()
    m = re.search(r"^\.PHONY:((?:.*\\\n)*.*)$", text, re.M)
    assert m is not None
    return m.group(1).replace("\\\n", " ").split()


def test_make_alone_prints_help_naming_every_target() -> None:
    bare, named = make("-s"), make("-s", "help")
    assert bare.returncode == 0 and named.returncode == 0, bare.stderr + named.stderr
    assert bare.stdout == named.stdout
    text = (REPO / "Makefile").read_text()
    for target in phony_targets():
        assert re.search(rf"^{re.escape(target)}:", text, re.M), f"no rule for {target}"
        if target != "help":
            assert re.search(rf"^  {re.escape(target)} ", bare.stdout, re.M), target


def test_make_ci_runs_the_secrets_scan() -> None:
    proc = make("-n", "ci")
    assert proc.returncode == 0, proc.stderr
    assert "tools/secrets_scan.py" in proc.stdout


def test_make_ci_runs_the_checks_the_readme_badges_state() -> None:
    proc = make("-n", "ci")
    assert proc.returncode == 0, proc.stderr
    for command in ("tools/claimcheck.py", "tools/freshness.py", "tools/prereg.py verify"):
        assert command in proc.stdout, command


def test_ci_checkout_has_full_history_and_no_persisted_credentials() -> None:
    text = (REPO / ".github" / "workflows" / "ci.yml").read_text()
    step = re.search(r"- uses: actions/checkout@\S+\n((?:[ \t]+[^-\s].*\n|[ \t]*#.*\n)*)", text)
    assert step is not None
    settings = step.group(1)
    assert re.search(r"^\s+fetch-depth: 0$", settings, re.M), settings
    assert re.search(r"^\s+persist-credentials: false$", settings, re.M), settings
    assert re.search(r"run:\s*make\s+ci\b", text)  # G3's pattern
