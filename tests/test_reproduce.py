"""Reproduction checks that compare and write nothing (REPRO-3, REPRO-4, REPRO-5; D-052).

The leaderboard-report check, the E0 cross-check check, and the E0 part 1 coverage check. Each
runs against temporary copies when it needs a file changed; the repository is only read.
"""

import copy
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from noisefloor import claims, e0_crosscheck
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


def claim(cid: str, pointer: str, fmt: str, **extra: Any) -> dict[str, Any]:
    """A registry entry on the banked cross-check file (value and digest are not read here)."""
    return {
        "id": cid,
        "artifact": e0_crosscheck.ARTIFACT,
        "pointer": pointer,
        "format": fmt,
        "value": "0",
        "artifact_sha256": "0" * 64,
        **extra,
    }


# The shapes of the real claims on artifacts/e0/crosscheck.json, and one on another artifact.
CLAIMS = [
    claim("t.n", "/checks", "d", derive="len"),
    claim("t.maxdiff", "/checks", ".3f", derive="max", field="abs_diff"),
    claim("t.tol", "/checks/1/tolerance", ".2f"),
    {**claim("t.other", "/sets", "d"), "artifact": "artifacts/e2/tb2/results.json"},
]


def crosscheck_root(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    banked: list[dict[str, Any]],
    registry: list[dict[str, Any]] | None = None,
) -> Path:
    """A temporary repository root with a banked cross-check file and a claim registry."""
    out = root / e0_crosscheck.ARTIFACT
    out.parent.mkdir(parents=True, exist_ok=True)
    tree = {"checks": banked, "generator": "g", "python": "3"}
    out.write_text(json.dumps(tree, indent=1, sort_keys=True) + "\n")
    entries = CLAIMS if registry is None else registry
    (root / "artifacts" / "claims.json").write_text(
        json.dumps({"schema": "noise-floor/claims/1", "generator": "g.py", "claims": entries})
    )
    monkeypatch.setattr(e0_crosscheck, "REPO", root)
    monkeypatch.setattr(e0_crosscheck, "OUT", out)
    monkeypatch.setattr(e0_crosscheck, "missing_backends", lambda: [])
    return out


def run_check(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *fresh: dict[str, Any],
) -> tuple[int, list[str]]:
    """``--check`` with these checks as the fresh run."""
    monkeypatch.setattr(e0_crosscheck, "library_checks", lambda: list(fresh))
    monkeypatch.setattr(e0_crosscheck, "glmm_checks", lambda: [])
    code = e0_crosscheck.main(["--check"])
    return code, capsys.readouterr().out.splitlines()


def test_crosscheck_check_compares_with_the_banked_file_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    check = e0_crosscheck.check
    a, b = check("a", 1.0, 1.0 + 1e-12, 1e-10, "ref 1.2"), check("b", 0.5, 0.51, 0.05, "ref 1.2")
    banked = crosscheck_root(tmp_path, monkeypatch, [a, b])
    before = banked.read_text()
    code, out = run_check(monkeypatch, capsys, a, b)
    assert code == 0 and out[-4:] == [
        "claim t.n: 2 -> 2 (unchanged)",
        "claim t.maxdiff: 0.010 -> 0.010 (unchanged)",
        "claim t.tol: 0.05 -> 0.05 (unchanged)",
        "E0-CROSSCHECK: PASS 2 checks within tolerance and within 1e-06 of "
        "artifacts/e0/crosscheck.json; 3 claims on it unchanged",
    ]
    # Run-to-run movement within D-040's 1e-6, and another library version, still pass.
    code, out = run_check(monkeypatch, capsys, a, check("b", 0.5 + 5e-7, 0.51, 0.05, "ref 1.3"))
    assert code == 0, out
    code, out = run_check(monkeypatch, capsys, a, check("b", 0.5, 0.6, 0.05, "ref 1.2"))
    assert code == 1 and "problem: b: difference 0.1 is outside its tolerance 0.05" in out
    code, out = run_check(monkeypatch, capsys, a, check("c", 0.5, 0.51, 0.05, "ref 1.2"))
    assert code == 1 and out[-3:] == [
        "problem: banked checks that did not run: b",
        "problem: checks that are not in the banked file: c",
        "E0-CROSSCHECK: FAIL 2 problems",
    ]
    code, out = run_check(monkeypatch, capsys, b, a)
    assert (
        code == 1
        and "problem: the checks ran in another order than the banked file lists them" in out
    )
    code, out = run_check(monkeypatch, capsys, a, check("b", 0.5, 0.51, 0.1, "ref 1.2"))
    assert code == 1 and "problem: b: tolerance 0.1, banked 0.05" in out
    assert "problem: claim t.tol: 0.05 -> 0.10 (CHANGED)" in out
    code, out = run_check(monkeypatch, capsys, a, check("b", 0.5, 0.51, 0.05, "other 1.2"))
    assert code == 1 and out[-2:] == [
        "problem: b: reference implementation 'other 1.2', banked 'ref 1.2'",
        "E0-CROSSCHECK: FAIL 1 problems",
    ]
    assert banked.read_text() == before  # --check never writes
    banked.write_text("[1]")
    code, out = run_check(monkeypatch, capsys, a, b)
    assert code == 1 and out == [
        "problem: artifacts/e0/crosscheck.json is not a JSON object",
        "E0-CROSSCHECK: FAIL 1 problems",
    ]
    banked.unlink()
    code, out = run_check(monkeypatch, capsys, a, b)
    assert code == 1 and out == [
        "problem: artifacts/e0/crosscheck.json does not exist",
        "E0-CROSSCHECK: FAIL 1 problems",
    ]


def test_crosscheck_check_names_a_banked_difference_unlike_the_fresh_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A banked abs_diff that the fresh run does not give fails, though within tolerance."""
    check = e0_crosscheck.check
    a, b = check("a", 1.0, 1.0 + 1e-12, 1e-10, "ref 1.2"), check("b", 0.5, 0.51, 0.05, "ref 1.2")
    # The banked difference alone edited (the audit's case), well inside b's tolerance.
    crosscheck_root(tmp_path, monkeypatch, [a, {**b, "abs_diff": 0.04}])
    code, out = run_check(monkeypatch, capsys, a, b)
    gap = abs(0.04 - b["abs_diff"])
    assert code == 1 and out[-4:] == [
        "claim t.tol: 0.05 -> 0.05 (unchanged)",
        f"problem: b: abs_diff banked 0.04, fresh {b['abs_diff']!r} (abs {gap:.2g}, "
        f"rel {gap / 0.04:.2g}; D-040 allows 1e-06)",
        "problem: claim t.maxdiff: 0.040 -> 0.010 (CHANGED)",
        "E0-CROSSCHECK: FAIL 2 problems",
    ]
    # A consistent edit (reference and difference together) is named the same way.
    crosscheck_root(tmp_path, monkeypatch, [a, check("b", 0.5, 0.53, 0.05, "ref 1.2")])
    code, out = run_check(monkeypatch, capsys, a, b)
    assert code == 1 and out[-1] == "E0-CROSSCHECK: FAIL 3 problems"
    assert [line.split(" banked ")[0] for line in out[-4:-2]] == [
        "problem: b: reference",
        "problem: b: abs_diff",
    ]
    assert out[-2] == "problem: claim t.maxdiff: 0.030 -> 0.010 (CHANGED)"
    # A move beyond 1e-6 that no displayed number shows is still named.
    crosscheck_root(tmp_path, monkeypatch, [a, check("b", 0.5, 0.51 + 2e-5, 0.05, "ref 1.2")])
    code, out = run_check(monkeypatch, capsys, a, b)
    assert code == 1 and "claim t.maxdiff: 0.010 -> 0.010 (unchanged)" in out
    assert out[-1] == "E0-CROSSCHECK: FAIL 2 problems"
    # A banked value that is not a number.
    crosscheck_root(tmp_path, monkeypatch, [a, {**b, "value": "0.5"}])
    code, out = run_check(monkeypatch, capsys, a, b)
    assert code == 1 and "problem: b: value banked '0.5' is not a number" in out


def test_crosscheck_check_fails_when_its_claims_cannot_be_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    check = e0_crosscheck.check
    a, b = check("a", 1.0, 1.0 + 1e-12, 1e-10, "ref 1.2"), check("b", 0.5, 0.51, 0.05, "ref 1.2")
    crosscheck_root(tmp_path, monkeypatch, [a, b], [claim("t.gone", "/checks/5/tolerance", ".2f")])
    code, out = run_check(monkeypatch, capsys, a, b)
    error = "(error: pointer '/checks/5/tolerance': no list index '5')"
    assert code == 1 and out[-2:] == [
        f"problem: claim t.gone cannot be derived: banked {error}, fresh {error}",
        "E0-CROSSCHECK: FAIL 1 problems",
    ]
    crosscheck_root(tmp_path, monkeypatch, [a, b], [CLAIMS[-1]])
    code, out = run_check(monkeypatch, capsys, a, b)
    assert code == 0 and out[-1].endswith("; no claim reads it")
    (tmp_path / "artifacts" / "claims.json").unlink()
    code, out = run_check(monkeypatch, capsys, a, b)
    assert code == 1 and out[-2:] == [
        "problem: claims not compared: artifacts/claims.json does not exist",
        "E0-CROSSCHECK: FAIL 1 problems",
    ]
    crosscheck_root(tmp_path, monkeypatch, [a, b])
    monkeypatch.setattr(claims, "CLAIMCHECK", tmp_path / "tools" / "claimcheck.py")
    code, out = run_check(monkeypatch, capsys, a, b)
    assert (
        code == 1 and "problem: claims not compared: tools/claimcheck.py is not in this copy" in out
    )
    broken = tmp_path / "tools" / "claimcheck.py"
    broken.parent.mkdir()
    real = (REPO / "tools" / "claimcheck.py").read_text()
    broken.write_text(real + "\n\ndef derive(*args, **kwargs):\n    raise RuntimeError('boom')\n")
    code, out = run_check(monkeypatch, capsys, a, b)
    assert code == 1 and out[-2:] == [
        "problem: claims not compared: RuntimeError: boom",
        "E0-CROSSCHECK: FAIL 1 problems",
    ]


def test_crosscheck_check_on_the_banked_file_and_its_registered_claims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The audit's tamper: the banked largest difference set to 0.2, under its 0.25 tolerance."""
    text = (REPO / e0_crosscheck.ARTIFACT).read_text()
    real = json.loads(text)
    registry = json.loads((REPO / "artifacts" / "claims.json").read_text())["claims"]
    on_file = [c for c in registry if c["artifact"] == e0_crosscheck.ARTIFACT]
    out = crosscheck_root(tmp_path, monkeypatch, [], registry)
    out.write_text(text)
    fresh = copy.deepcopy(real["checks"])  # a fresh run that gives the banked values
    code, lines = run_check(monkeypatch, capsys, *fresh)
    assert code == 0 and lines[-1] == (
        f"E0-CROSSCHECK: PASS {len(fresh)} checks within tolerance and within 1e-06 of "
        f"{e0_crosscheck.ARTIFACT}; {len(on_file)} claims on it unchanged"
    )
    assert sum(line.endswith("(unchanged)") for line in lines) == len(on_file) > 0
    worst = max(range(len(fresh)), key=lambda i: fresh[i]["abs_diff"])
    assert fresh[worst]["abs_diff"] < 0.2 <= fresh[worst]["tolerance"]
    tampered = copy.deepcopy(real)
    tampered["checks"][worst]["abs_diff"] = 0.2
    out.write_text(json.dumps(tampered, indent=1, sort_keys=True) + "\n")
    code, lines = run_check(monkeypatch, capsys, *fresh)
    name = fresh[worst]["name"]
    assert code == 1
    assert any(line.startswith(f"problem: {name}: abs_diff banked 0.2, fresh ") for line in lines)
    largest = [c for c in on_file if c.get("derive") == "max" and c.get("field") == "abs_diff"]
    assert largest  # REPORT shows the largest difference
    for c in largest:
        banked, shown = format(0.2, c["format"]), format(fresh[worst]["abs_diff"], c["format"])
        assert f"problem: claim {c['id']}: {banked} -> {shown} (CHANGED)" in lines
    assert lines[-1] == f"E0-CROSSCHECK: FAIL {1 + len(largest)} problems"
    assert (REPO / e0_crosscheck.ARTIFACT).read_text() == text  # only read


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
