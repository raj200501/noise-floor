"""Reproduction checks that compare and write nothing (REPRO-3, REPRO-4, REPRO-5; D-052).

The leaderboard-report check, the E0 cross-check check, and the E0 part 1 coverage check. Each
runs against temporary copies when it needs a file changed; the repository is only read.
"""

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import ModuleType

import pytest

from noisefloor import e0_crosscheck
from noisefloor.reanalysis import __main__ as cli
from noisefloor.reanalysis import e2, report

REPO = Path(__file__).resolve().parent.parent


def load_tool(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"tools_{name}", REPO / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_report_check_passes_on_current_pages_and_names_stale_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["report", "--check"]) == 0  # the committed pages are current
    assert capsys.readouterr().out == "leaderboard reports current (tb2, epoch-swebench)\n"
    for board in e2.BOARDS:
        for name in ("results.json", "manifest.json"):
            (tmp_path / "artifacts" / "e2" / board).mkdir(parents=True, exist_ok=True)
            shutil.copy(
                REPO / "artifacts" / "e2" / board / name, tmp_path / "artifacts" / "e2" / board
            )
        (tmp_path / "docs" / "leaderboards").mkdir(parents=True, exist_ok=True)
        shutil.copy(
            REPO / "docs" / "leaderboards" / f"{board}.md", tmp_path / "docs" / "leaderboards"
        )
    monkeypatch.setattr(report, "REPO", tmp_path)
    assert cli.main(["report", "--check"]) == 0
    capsys.readouterr()
    page = tmp_path / "docs" / "leaderboards" / "tb2.md"
    edited = page.read_text().replace("## Summary", "## Overview", 1)
    page.write_text(edited)
    (tmp_path / "docs" / "leaderboards" / "epoch-swebench.md").unlink()
    assert cli.main(["report", "--check"]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[0] == (
        "leaderboard reports: STALE docs/leaderboards/tb2.md, docs/leaderboards/epoch-swebench.md"
    )
    # Checked, not rewritten: the edit stays and the missing page stays missing.
    assert page.read_text() == edited
    assert not (tmp_path / "docs" / "leaderboards" / "epoch-swebench.md").exists()
    assert cli.main(["report", "--check", "tb2"]) == 1
    assert "STALE docs/leaderboards/tb2.md\n" in capsys.readouterr().out


def test_crosscheck_check_skips_cleanly_without_a_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def never() -> list[dict[str, object]]:
        raise AssertionError("no check runs when a backend is missing")

    monkeypatch.setattr(e0_crosscheck, "OUT", tmp_path / "crosscheck.json")
    monkeypatch.setattr(e0_crosscheck, "library_checks", never)
    monkeypatch.setattr(e0_crosscheck, "glmm_checks", never)
    monkeypatch.setattr(e0_crosscheck, "STATSMODELS_ERROR", None)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(e0_crosscheck, "lme4_available", lambda: False)
    assert e0_crosscheck.main(["--check"]) == 0
    last = capsys.readouterr().out.splitlines()[-1]
    assert last == "E0-CROSSCHECK: SKIPPED (not available here: rpy2 with R's lme4)"
    monkeypatch.setattr(e0_crosscheck, "lme4_available", lambda: True)
    monkeypatch.setattr(e0_crosscheck, "STATSMODELS_ERROR", ImportError("no statsmodels"))
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert e0_crosscheck.main(["--check"]) == 0
    last = capsys.readouterr().out.splitlines()[-1]
    assert last == "E0-CROSSCHECK: SKIPPED (not available here: statsmodels, R (Rscript))"
    assert not (tmp_path / "crosscheck.json").exists()
    with pytest.raises(ImportError, match="no statsmodels"):
        e0_crosscheck.main()  # writing the artifact needs statsmodels, and says so


def test_crosscheck_check_compares_with_the_banked_file_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    check = e0_crosscheck.check
    a, b = check("a", 1.0, 1.0 + 1e-12, 1e-10, "ref"), check("b", 0.5, 0.51, 0.05, "ref")
    banked = tmp_path / "crosscheck.json"
    banked.write_text(json.dumps({"checks": [a, b], "generator": "g", "python": "3"}))
    before = banked.read_text()
    monkeypatch.setattr(e0_crosscheck, "OUT", banked)
    monkeypatch.setattr(e0_crosscheck, "missing_backends", lambda: [])
    monkeypatch.setattr(e0_crosscheck, "library_checks", lambda: [a])

    def run(*glmm: dict[str, object]) -> tuple[int, list[str]]:
        monkeypatch.setattr(e0_crosscheck, "glmm_checks", lambda: list(glmm))
        code = e0_crosscheck.main(["--check"])
        return code, capsys.readouterr().out.splitlines()

    code, out = run(b)
    assert code == 0 and out[-1] == (
        f"E0-CROSSCHECK: PASS 2 checks within tolerance, as listed in {banked}"
    )
    code, out = run(check("b", 0.5, 0.6, 0.05, "ref"))
    assert code == 1 and "problem: b: difference 0.1 is outside its tolerance 0.05" in out
    code, out = run(check("c", 0.5, 0.5, 0.05, "ref"))
    assert code == 1 and out[-3:] == [
        "problem: banked checks that did not run: b",
        "problem: checks that are not in the banked file: c",
        "E0-CROSSCHECK: FAIL 2 problems",
    ]
    monkeypatch.setattr(e0_crosscheck, "library_checks", lambda: [b])
    code, out = run(a)
    assert (
        code == 1
        and "problem: the checks ran in another order than the banked file lists them" in out
    )
    monkeypatch.setattr(e0_crosscheck, "library_checks", lambda: [a])
    code, out = run(check("b", 0.5, 0.51, 0.1, "ref"))
    assert code == 1 and "problem: b: tolerance 0.1, banked 0.05" in out
    assert banked.read_text() == before  # --check never writes
    banked.unlink()
    code, out = run(b)
    assert code == 1 and out == [
        f"problem: {banked} does not exist",
        "E0-CROSSCHECK: FAIL 1 problems",
    ]


def test_e0_coverage_check_passes_on_a_temporary_root_and_names_a_changed_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tool = load_tool("e0_coverage_check")
    real = (REPO / "artifacts" / "e0" / "coverage.json").read_bytes()
    banked = tmp_path / "coverage.json"
    banked.write_text(tool.regenerate())  # what bank writes for prereg 0003 from the banked rows
    assert json.loads(banked.read_text())["synthetic"] is True
    assert tool.check(banked) == []
    monkeypatch.setattr(tool, "BANKED", banked)
    assert tool.main([]) == 0
    assert capsys.readouterr().out.startswith("E0-COVERAGE: PASS")
    data = json.loads(banked.read_text())
    covered = data["cells"][3]["covered"]
    data["cells"][3]["covered"] = covered + 1
    banked.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    rel = 1 / (covered + 1)
    assert tool.check(banked) == [
        f"/cells/3/covered: banked {covered + 1}, fresh {covered} (abs 1, rel {rel:.2g})"
    ]
    assert tool.main([]) == 1
    assert capsys.readouterr().out.splitlines()[-1] == "E0-COVERAGE: FAIL 1 problems"
    banked.write_text(json.dumps(json.loads(tool.regenerate())))  # same values, other layout
    assert tool.check(banked) == [tool.SAME_VALUES]
    banked.write_text("{")
    assert tool.check(banked) == ["coverage.json is not valid JSON"]
    # The repository's own banked file is only read.
    assert (REPO / "artifacts" / "e0" / "coverage.json").read_bytes() == real


def test_e0_coverage_check_outside_git_and_when_bank_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tool = load_tool("e0_coverage_check")
    assert tool.in_git_clone() and not tool.in_git_clone(tmp_path)
    monkeypatch.setattr(tool, "in_git_clone", lambda repo=None: False)
    assert tool.main([]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "E0-COVERAGE: SKIPPED (not a git clone)"
    monkeypatch.setattr(tool, "in_git_clone", lambda repo=None: True)

    def refuse(*args: object) -> list[str]:
        raise ValueError("prereg/0003-e0-coverage-grid-part1.md changed after it was frozen")

    monkeypatch.setattr(tool, "check", refuse)
    assert tool.main([]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "problem: prereg/0003-e0-coverage-grid-part1.md changed after it was frozen",
        "E0-COVERAGE: FAIL 1 problems",
    ]
    many = [f"/cells/{i}/covered: banked 1, fresh 2" for i in range(25)]
    monkeypatch.setattr(tool, "check", lambda *args: many)
    assert tool.main([]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[-2:] == ["    and 5 more", "E0-COVERAGE: FAIL 25 problems"]
