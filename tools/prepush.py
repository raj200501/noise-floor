#!/usr/bin/env python3
"""Pre-push check (DECISIONS.md D-015): `make setup` and `make ci` on a fresh clone of HEAD.

Run before every push so nothing that reaches GitHub fails CI. Standard library only.
CI runs the same job on Python 3.11 and 3.12, and uv.lock gives them different NumPy and
SciPy versions, so where `python3.11` is installed the check runs CI's job a second time
under it, in a separate environment (D-060, D-061): `uv sync --locked`, which is `make
setup` without R as on CI's runners, then `make ci`. Where it is not installed, that step
prints a skip line.
Prints one line per step and a final `PREPUSH: PASS <sha>` or `PREPUSH: FAIL <step>`.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.parse_args(list(argv) if argv is not None else [])
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()
    tmp = Path(tempfile.mkdtemp(prefix="prepush-"))
    try:
        clone = tmp / "clone"
        subprocess.run(
            ["git", "clone", "--quiet", "--no-hardlinks", str(REPO), str(clone)], check=True
        )
        subprocess.run(
            ["git", "-C", str(clone), "checkout", "--quiet", "--detach", head], check=True
        )
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        # pytest gets its own temp root, so a concurrent pytest session cannot prune it.
        env["PYTEST_ADDOPTS"] = f"--basetemp={tmp / 'pytest'}"
        for step in ("setup", "ci"):
            proc = subprocess.run(
                ["make", "-s", "--no-print-directory", step],
                cwd=clone,
                capture_output=True,
                text=True,
                check=False,
                env=env,
            )
            (tmp / f"{step}.log").write_text(proc.stdout + proc.stderr)
            print(f"make {step}: exit {proc.returncode}")
            if proc.returncode != 0:
                tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-15:])
                print(tail)
                print(f"PREPUSH: FAIL make {step}")
                return 1
        # CI's other Python: uv.lock gives 3.11 older NumPy and SciPy (type stubs, rounding).
        py311 = shutil.which("python3.11")
        if py311 is None:
            print("make ci (Python 3.11): skipped, python3.11 not found")
        else:
            env311 = {
                **env,
                "UV_PYTHON": py311,
                "UV_PROJECT_ENVIRONMENT": str(tmp / "venv311"),
                "PYTEST_ADDOPTS": f"--basetemp={tmp / 'pytest311'}",
            }
            out = ""
            code = 0
            for cmd in (
                ["uv", "sync", "--locked", "--quiet"],
                ["make", "-s", "--no-print-directory", "ci"],
            ):
                proc = subprocess.run(
                    cmd, cwd=clone, capture_output=True, text=True, check=False, env=env311
                )
                out += proc.stdout + proc.stderr
                code = proc.returncode
                if code != 0:
                    break
            (tmp / "ci-3.11.log").write_text(out)
            print(f"make ci (Python 3.11): exit {code}")
            if code != 0:
                print("\n".join(out.strip().splitlines()[-15:]))
                print("PREPUSH: FAIL make ci (Python 3.11)")
                return 1
        print(f"PREPUSH: PASS {head}")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
