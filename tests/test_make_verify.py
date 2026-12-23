"""`make verify` names a skipped step in its last line instead of a bare PASS (review N26)."""

import os
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_make_verify_names_the_skipped_cross_checks_in_its_last_line(tmp_path: Path) -> None:
    exe = shutil.which("make")
    assert exe is not None, "make is required (the documented entry point is make verify)"
    # The real verify recipe, with stand-in steps: the cross-checks as they print without R.
    (tmp_path / "Makefile").write_text(
        f"include {REPO / 'Makefile'}\n"
        'crosscheck:\n\t@echo "E0-CROSSCHECK: SKIPPED (not available here: R (Rscript))"\n'
        'step-ok:\n\t@echo "STEP: PASS"\n'
        'step-bad:\n\t@echo "STEP: FAIL"; exit 3\n'
    )
    env = {k: v for k, v in os.environ.items() if k not in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL")}

    def verify(steps: str) -> tuple[int, list[str]]:
        proc = subprocess.run(
            [exe, "-s", "--no-print-directory", "verify", f"VERIFY_STEPS={steps}"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return proc.returncode, proc.stdout.splitlines()

    code, lines = verify("step-ok crosscheck")
    assert code == 0, lines
    assert lines[:2] == ["== make step-ok", "STEP: PASS"]
    assert "E0-CROSSCHECK: SKIPPED (not available here: R (Rscript))" in lines
    assert lines[-1] == (
        "VERIFY: PASS except the E0 cross-checks, skipped (not available here: R (Rscript))"
    )
    # Nothing skipped: the bare PASS, as before.
    code, lines = verify("step-ok")
    assert code == 0 and lines[:2] == ["== make step-ok", "STEP: PASS"]
    assert lines[-1] == "VERIFY: PASS"
    # A failed step still fails verify, after every step ran.
    code, lines = verify("step-bad crosscheck step-ok")
    assert code != 0 and lines[-1] == "VERIFY: FAIL step-bad"
    assert "== make step-ok" in lines
