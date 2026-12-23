"""G10's claim sources: every cited artifact is re-derived by a check that ran (review B4)."""

import hashlib
import importlib.util
import json
import math
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
TOOLS = REPO / "tools"


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"tools_{name}", TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ship_check = load("ship_check")
CHECKS = {check.name: check for check in ship_check.DERIVED_CHECKS}
BOUNDS = "artifacts/e3/bounds.json"
CROSSCHECK = "artifacts/e0/crosscheck.json"
# The boards whose results.json the E2 recompute compares (and whose bounds entries it recomputes).
BOARDS = [p.split("/")[2] for p in CHECKS["E2 results and E3 bounds"].covers if p != BOUNDS]
# What each check that compares a file only in part does, as G10's failures say it.
BOUNDS_WHY = ship_check.PARTLY_COMPARED[BOUNDS][1]
CROSSCHECK_WHY = ship_check.PARTLY_COMPARED[CROSSCHECK][1]
CROSSCHECK_PASS = (
    "E0-CROSSCHECK: PASS 22 checks within tolerance and within 1e-06 of "
    "artifacts/e0/crosscheck.json; 4 claims on it unchanged"
)
# What each derived check prints when it compared its files (the shapes its tool prints; see
# test_each_derived_check_reads_the_line_its_tool_prints) or, for the validation summaries, the
# state of this repository: neither source banked, so nothing compared.
PRINTS = {
    "noise floor": "NOISE-FLOOR: PASS artifacts/e2/noise_floor.json",
    "method pilots": "method pilots: summary current",
    "validation summaries": "VALIDITY-SUMMARY: nothing banked yet",
    "E0 validity outputs": "e0 validity: outputs current",
    "E0 cross-checks": "claim e0.crosschecks: 22 -> 22 (unchanged)\n" + CROSSCHECK_PASS,
    "README excerpt": "README-EXCERPT: PASS artifacts/demo/readme-excerpt.txt",
    "E2 results and E3 bounds": "E2-VERIFY: PASS",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _claim(cid: str, artifact: str, sha: str = "0" * 64) -> dict[str, Any]:
    return {
        "id": cid,
        "artifact": artifact,
        "pointer": "/x",
        "format": "d",
        "value": "1",
        "artifact_sha256": sha,
    }


def _g6_source() -> dict[str, Any]:
    rows = [
        {"seed": i, "components": {"task": {"planted": 1.0, "estimate": 1.1, "lo": 0.5, "hi": 1.5}}}
        for i in range(200)
    ]
    return {"prereg": "p", "nominal": 0.95, "failed_fits": 0, "datasets": rows}


def _bounds(*extra: Any) -> dict[str, Any]:
    """Synthetic E3 bounds: the given entries first (as merge_bounds orders other sources), then
    one entry per board."""
    boards = [{"source": b, "analysis_set": "primary", "n_robust": 0} for b in BOARDS]
    return {"prereg": "p", "confirmatory": True, "entries": [*extra, *boards]}


def _crosscheck(**keys: Any) -> dict[str, Any]:
    """Synthetic cross-checks with the top-level keys e0_crosscheck writes, updated by ``keys``."""
    out = {"generator": "python -m noisefloor.e0_crosscheck", "python": "3.12.3", "checks": []}
    return {**out, **keys}


def _root(tmp_path: Path, claims: list[dict[str, Any]], readme: str = "# Doc\n") -> Path:
    """The files g10 reads itself: the two documents, the Makefile rules, the registry, and the
    two files that a derived check compares only in part."""
    _write(tmp_path / "README.md", readme)
    _write(tmp_path / "docs" / "REPORT.md", "# Report\n")
    rules = "\ttool README.md docs/REPORT.md\n\n"
    _write(tmp_path / "Makefile", f"claimcheck:\n{rules}freshness:\n{rules}")
    registry = {"schema": "noise-floor/claims/1", "claims": claims}
    _write(tmp_path / "artifacts" / "claims.json", json.dumps(registry))
    _write(tmp_path / BOUNDS, json.dumps(_bounds()))
    _write(tmp_path / CROSSCHECK, json.dumps(_crosscheck()))
    return tmp_path


def _pin(monkeypatch: pytest.MonkeyPatch, path: str, file: Path) -> None:
    """Pin a synthetic primary record as PRIMARY_RECORDS pins the real ones."""
    record = ship_check.PrimaryRecord(_sha(file), "a synthetic fetch record")
    monkeypatch.setitem(ship_check.PRIMARY_RECORDS, path, record)


def _ctx(root: Path) -> Any:
    ctx = ship_check.Ctx(repo=root, clone=root, tmp=root, fast=True, env={}, netns=[])
    ctx.setup_ok = True
    return ctx


def _g10(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    prints: dict[str, str] | None = None,
    codes: dict[str, int] | None = None,
    grids: tuple[str, ...] = (),
) -> tuple[str, list[list[str]]]:
    """g10 with make and the derived checks replaced: its evidence and the commands it ran."""
    out = {**PRINTS, **(prints or {})}
    ran: list[list[str]] = []

    def fake_make(ctx: Any, target: str, **kw: Any) -> Any:
        line = f"{target.upper()}: PASS"
        return ship_check.Result(0, line, 0.0, line)

    def fake_run(ctx: Any, name: str, cmd: list[str], **kw: Any) -> Any:
        ran.append(cmd)
        check = next(c for c in ship_check.DERIVED_CHECKS if name == f"derived-{c.name}")
        text = out[check.name] + "\n"
        return ship_check.Result((codes or {}).get(check.name, 0), text, 0.0, text)

    monkeypatch.setattr(ship_check, "make", fake_make)
    monkeypatch.setattr(ship_check, "run", fake_run)
    monkeypatch.setattr(ship_check, "e0_grids", lambda ctx: [("prereg/x.md", g) for g in grids])
    return ship_check.g10(_ctx(root)), ran


def _fails(monkeypatch: pytest.MonkeyPatch, root: Path, **kw: Any) -> str:
    with pytest.raises(ship_check.GateError) as err:
        _g10(monkeypatch, root, **kw)
    return str(err.value)


def test_g10_runs_every_derived_check_and_accounts_for_every_cited_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _write(tmp_path / "artifacts/e2/tb2/manifest.json", "{}\n")
    _pin(monkeypatch, "artifacts/e2/tb2/manifest.json", manifest)
    claims = [
        _claim("a", "artifacts/e2/noise_floor.json"),
        _claim("b", "artifacts/e3/bounds.json"),
        _claim("c", "artifacts/e0/coverage.json"),
        _claim("d", "artifacts/e2/tb2/manifest.json", _sha(manifest)),
        _claim("e", "./artifacts/e0/crosscheck.json"),  # another spelling of one file
    ]
    root = _root(tmp_path, claims)
    evidence, ran = _g10(monkeypatch, root, grids=("artifacts/e0/coverage.json",))
    assert ran == [["uv", "run", "--no-sync", *c.cmd] for c in ship_check.DERIVED_CHECKS]
    assert evidence.endswith(
        "5 cited artifacts: 3 compared by 7 derived checks, 1 recounted by G5, 1 pinned"
    )
    problems, how = ship_check.claim_sources(
        _ctx(root), {"artifacts/e2/noise_floor.json": "noise floor"}
    )
    assert how == {
        "artifacts/e0/coverage.json": "G5",
        "artifacts/e2/noise_floor.json": "noise floor",
        "artifacts/e2/tb2/manifest.json": "primary record",
    }
    assert problems == [
        "artifacts/e0/crosscheck.json (claim e): E0 cross-checks compared nothing for it",
        "artifacts/e3/bounds.json (claim b): E2 results and E3 bounds compared nothing for it",
    ]


def test_g10_fails_when_a_claim_cites_a_summary_that_no_check_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The review's construction: a hand-written artifacts/g6/summary.json with no
    # artifacts/g6/recovery.json, cited by a claim. --check said "nothing banked yet" and exited
    # 0, so G10 passed. Now the claim fails G10 even if the check exits 0 that way...
    root = _root(tmp_path, [_claim("g6.task.cov", "artifacts/g6/summary.json")])
    assert _fails(monkeypatch, root) == (
        "artifacts/g6/summary.json (claim g6.task.cov): validation summaries compared nothing "
        "for it"
    )
    # ... or compares only the other study's outputs,
    e0_only = "VALIDITY-SUMMARY: PASS compared artifacts/e0/summary-0005.json"
    assert "validation summaries compared nothing" in _fails(
        monkeypatch, root, prints={"validation summaries": e0_only}
    )
    # and the check itself now fails on the orphan.
    orphan = (
        "orphan: artifacts/g6/summary.json exists but its source artifacts/g6/recovery.json is "
        "not banked\nVALIDITY-SUMMARY: FAIL artifacts/g6/summary.json"
    )
    assert _fails(
        monkeypatch,
        root,
        prints={"validation summaries": orphan},
        codes={"validation summaries": 1},
    ) == (
        "validation summaries does not reproduce: VALIDITY-SUMMARY: FAIL artifacts/g6/summary.json"
    )
    # A banked summary that the check compared passes.
    both = "VALIDITY-SUMMARY: PASS compared artifacts/g6/summary.json, artifacts/g6/summary.txt"
    evidence, _ = _g10(monkeypatch, root, prints={"validation summaries": both})
    assert evidence.endswith(
        "1 cited artifacts: 1 compared by 7 derived checks, 0 recounted by G5, 0 pinned"
    )


def test_g10_fails_on_a_cited_artifact_that_no_entry_accounts_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path, [_claim("new.x", "artifacts/new/thing.json")])
    assert _fails(monkeypatch, root) == (
        "artifacts/new/thing.json (claim new.x): no derived check, gate, or primary record "
        "re-derives it"
    )
    # G5 accounts only for the artifacts of the frozen E0 grids, not for any coverage-NNNN file.
    root = _root(tmp_path, [_claim("e0.x", "artifacts/e0/coverage-0099.json")])
    assert _fails(monkeypatch, root, grids=("artifacts/e0/coverage.json",)).endswith(
        "no derived check, gate, or primary record re-derives it"
    )


def test_g10_fails_when_a_derived_check_printed_skipped_and_names_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As G1 fails when R-backed tests skip, whether or not any claim reads the file.
    root = _root(tmp_path, [])
    skipped = (
        "the cross-checks compare with statsmodels and with lme4 called from R\n"
        "E0-CROSSCHECK: SKIPPED (not available here: R (Rscript), rpy2 with R's lme4)"
    )
    assert _fails(monkeypatch, root, prints={"E0 cross-checks": skipped}) == (
        "E0 cross-checks compared nothing: E0-CROSSCHECK: SKIPPED (not available here: "
        "R (Rscript), rpy2 with R's lme4)"
    )


def test_g10_fails_on_a_derived_check_that_does_not_reproduce(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path, [])
    stale = {"noise floor": "NOISE-FLOOR: FAIL artifacts/e2/noise_floor.json"}
    assert _fails(monkeypatch, root, prints=stale, codes={"noise floor": 1}) == (
        "noise floor does not reproduce: NOISE-FLOOR: FAIL artifacts/e2/noise_floor.json"
    )


def test_g10_fails_on_a_primary_record_that_a_claim_does_not_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = "artifacts/e2/epoch-swebench/manifest.json"
    record = _write(tmp_path / path, '{"fetch_failures": []}\n')
    _pin(monkeypatch, path, record)
    digest = _sha(record)
    root = _root(tmp_path, [_claim("a", path, digest), _claim("b", path, "1" * 64)])
    assert _fails(monkeypatch, root) == (
        f"{path} (claim a): a primary record that is not pinned (every claim on it must carry "
        "its sha256 in artifacts/claims.json)"
    )
    root = _root(tmp_path, [_claim("a", path, digest), _claim("b", path, digest)])
    evidence, _ = _g10(monkeypatch, root)
    assert evidence.endswith(
        "1 cited artifacts: 0 compared by 7 derived checks, 0 recounted by G5, 1 pinned"
    )
    # Shown by a from= block alone, no claim pins it.
    root = _root(tmp_path, [], readme=f"# Doc\n\n```text from={path}\n{{}}\n```\n")
    assert _fails(monkeypatch, root).startswith(f"{path} (README.md:3): a primary record")


def test_g10_fails_on_a_primary_record_changed_since_its_pin_though_claims_carry_its_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # tools/freshness.py --regenerate rewrites the claims' hashes after a hand edit, so the
    # claims' pins alone would accept one; PRIMARY_RECORDS' pin is rewritten by no tool.
    path = "artifacts/e2/tb2/manifest.json"
    _pin(monkeypatch, path, _write(tmp_path / path, '{"submissions": 75}\n'))
    edited = _write(tmp_path / path, '{"submissions": 76}\n')  # synthetic values
    root = _root(tmp_path, [_claim("a", path, _sha(edited))])
    assert _fails(monkeypatch, root) == (
        f"{path} (claim a): a primary record whose sha256 differs from its pin in "
        "PRIMARY_RECORDS (nothing re-derives it, so a changed record needs a new pin there)"
    )
    (tmp_path / path).unlink()
    assert _fails(monkeypatch, root) == f"{path} (claim a): a primary record that is missing"


# Two derived checks compare a file only in part: they recompute some of it and hold the rest to
# the banked file, so G10 counts the file as compared only when that rest holds nothing.


def test_g10_fails_on_a_bounds_entry_that_no_check_recomputes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The construction that showed the gap: an entry from another source, first as merge_bounds
    # orders them, read by a claim. reanalysis --verify printed PASS, as it copies such an entry
    # into the file it compares with (synthetic values).
    hand = {"source": "hand-typed", "analysis_set": "primary", "n_robust": 77}
    root = _root(tmp_path, [_claim("e3.handtyped.robust", BOUNDS)])
    _write(root / BOUNDS, json.dumps(_bounds(hand)))
    assert _fails(monkeypatch, root) == (
        f'{BOUNDS}: no check recomputes /entries/0 (source "hand-typed") ({BOUNDS_WHY})'
    )
    # With no claim on the file too, and for an entry that is not an object or names no source.
    root = _root(tmp_path, [])
    _write(root / BOUNDS, json.dumps(_bounds(hand, 77, {"n_robust": 77})))
    assert _fails(monkeypatch, root) == (
        f'{BOUNDS}: no check recomputes /entries/0 (source "hand-typed"), /entries/1 (not an '
        f"object), /entries/2 (source null) ({BOUNDS_WHY})"
    )
    # An entry counts only for a board whose results.json this run compared.
    _write(root / BOUNDS, json.dumps(_bounds()))
    e2_check = CHECKS["E2 results and E3 bounds"]
    one_board = replace(e2_check, covers=(f"artifacts/e2/{BOARDS[0]}/results.json", BOUNDS))
    narrowed = tuple(one_board if c is e2_check else c for c in ship_check.DERIVED_CHECKS)
    monkeypatch.setattr(ship_check, "DERIVED_CHECKS", narrowed)
    assert _fails(monkeypatch, root) == (
        f'{BOUNDS}: no check recomputes /entries/1 (source "{BOARDS[1]}") ({BOUNDS_WHY})'
    )


def test_g10_passes_on_the_boards_bounds_entries_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path, [_claim("e3.x", BOUNDS)])
    evidence, _ = _g10(monkeypatch, root)
    assert evidence.endswith(
        "1 cited artifacts: 1 compared by 7 derived checks, 0 recounted by G5, 0 pinned"
    )


def test_g10_fails_on_a_crosscheck_key_that_no_check_recomputes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # e0_crosscheck --check derives the claims on the file from the fresh rows and the bank's
    # other top-level keys, so a hand-typed key would be compared with itself (synthetic value).
    root = _root(tmp_path, [_claim("e0.cc.max", CROSSCHECK)])
    _write(root / CROSSCHECK, json.dumps(_crosscheck(max_abs_diff=7.7e-7)))
    assert _fails(monkeypatch, root) == (
        f"{CROSSCHECK}: no check recomputes /max_abs_diff ({CROSSCHECK_WHY})"
    )
    # generator and python must be what the tool writes, not numbers put there.
    _write(root / CROSSCHECK, json.dumps(_crosscheck(generator="x", python=0.022)))
    assert _fails(monkeypatch, root) == (
        f"{CROSSCHECK}: no check recomputes /generator, /python ({CROSSCHECK_WHY})"
    )
    for python in ("77", "3.12.3,77", "3.12"):
        _write(root / CROSSCHECK, json.dumps(_crosscheck(python=python)))
        assert _fails(monkeypatch, root).startswith(f"{CROSSCHECK}: no check recomputes /python")
    _write(root / CROSSCHECK, json.dumps(_crosscheck(python="3.13.0rc1")))
    evidence, _ = _g10(monkeypatch, root)
    assert evidence.endswith(
        "1 cited artifacts: 1 compared by 7 derived checks, 0 recounted by G5, 0 pinned"
    )


def test_the_partly_compared_rules_hold_what_the_tools_copy_from_the_bank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from noisefloor import e0_crosscheck
    from noisefloor.reanalysis import e2

    # merge_bounds, which reanalysis --verify compares the bounds file with, copies an entry
    # from any source but the boards unchanged; the rule names exactly that entry.
    hand = {"source": "hand-typed", "n_robust": 77}
    fresh = {b: {"sets": {"primary": {"q3": {"n_robust": 0}}}} for b in e2.BOARDS}
    merged = e2.merge_bounds({"entries": [hand]}, fresh)
    assert merged["entries"][0] == hand
    compared = {f"artifacts/e2/{b}/results.json": "E2" for b in e2.BOARDS}
    assert ship_check.bounds_held(merged, compared) == ['/entries/0 (source "hand-typed")']
    assert ship_check.bounds_held(e2.merge_bounds({}, fresh), compared) == []
    # e0_crosscheck writes generator and python beside checks, which the rule accepts.
    monkeypatch.setattr(e0_crosscheck, "OUT", tmp_path / "crosscheck.json")
    monkeypatch.setattr(e0_crosscheck, "STATSMODELS_ERROR", None)
    monkeypatch.setattr(e0_crosscheck, "library_checks", lambda: [])
    monkeypatch.setattr(e0_crosscheck, "glmm_checks", lambda: [])
    assert e0_crosscheck.main([]) == 0
    written = json.loads((tmp_path / "crosscheck.json").read_text())
    assert sorted(written) == ["checks", "generator", "python"]
    assert ship_check.crosscheck_held(written, {}) == []
    assert set(ship_check.PARTLY_COMPARED) == {BOUNDS, CROSSCHECK}
    for path in ship_check.PARTLY_COMPARED:
        assert any(path in c.covers for c in ship_check.DERIVED_CHECKS)


def test_g10_counts_the_files_that_from_blocks_show(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    readme = "# Doc\n\n```text from=artifacts/g6/summary.txt\ntask  0.990  pass\n```\n"
    root = _root(tmp_path, [], readme=readme)
    assert _fails(monkeypatch, root) == (
        "artifacts/g6/summary.txt (README.md:3): validation summaries compared nothing for it"
    )
    both = "VALIDITY-SUMMARY: PASS compared artifacts/g6/summary.json, artifacts/g6/summary.txt"
    evidence, _ = _g10(monkeypatch, root, prints={"validation summaries": both})
    assert evidence.endswith(
        "1 cited artifacts: 1 compared by 7 derived checks, 0 recounted by G5, 0 pinned"
    )


def test_derived_check_counts_only_the_files_it_covers_and_names() -> None:
    check = CHECKS["validation summaries"]
    named = "VALIDITY-SUMMARY: PASS compared artifacts/g6/summary.json, artifacts/other.json"
    assert check.compared(named) == ["artifacts/g6/summary.json"]
    assert check.compared("VALIDITY-SUMMARY: PASS") == []  # names nothing, compared nothing
    assert CHECKS["E2 results and E3 bounds"].compared("E2-VERIFY: FAIL 1 problems") == []
    assert CHECKS["noise floor"].compared("x\nNOISE-FLOOR: PASS artifacts/e2/noise_floor.json\n")


def test_each_derived_check_reads_the_line_its_tool_prints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The real tools' output, so a changed line cannot make a check count as comparing."""
    from noisefloor import e0_crosscheck, e0_validity, method_pilots
    from noisefloor.reanalysis import __main__ as reanalysis
    from noisefloor.reanalysis import e2

    def printed(fn: Callable[[], int]) -> str:
        fn()
        return capsys.readouterr().out

    noise_floor, vs = load("noise_floor"), load("validity_summary")
    out = printed(lambda: noise_floor.main(["--check"]))
    assert CHECKS["noise floor"].compared(out) == ["artifacts/e2/noise_floor.json"]
    out = printed(lambda: method_pilots.main(["--check"]))
    assert CHECKS["method pilots"].compared(out) == ["artifacts/method_pilots/summary.json"]
    out = printed(lambda: e0_validity.main(["--check"]))
    assert CHECKS["E0 validity outputs"].compared(out) == list(CHECKS["E0 validity outputs"].covers)
    # The validation summaries: nothing banked compares nothing; banked ones are named.
    out = printed(lambda: vs.main(["--check"], repo=tmp_path))
    assert out == "VALIDITY-SUMMARY: nothing banked yet\n"
    assert CHECKS["validation summaries"].compared(out) == []
    _write(tmp_path / vs.G6_SOURCE, json.dumps(_g6_source()))
    for path, text in vs.build(tmp_path).items():
        _write(tmp_path / path, text)
    out = printed(lambda: vs.main(["--check"], repo=tmp_path))
    assert CHECKS["validation summaries"].compared(out) == [vs.G6_OUT, vs.G6_TXT]
    # The cross-checks, with the banked values as a fresh run (no R needed), then skipped.
    banked = json.loads((REPO / e0_crosscheck.ARTIFACT).read_text())["checks"]
    monkeypatch.setattr(e0_crosscheck, "missing_backends", lambda: [])
    monkeypatch.setattr(e0_crosscheck, "library_checks", lambda: [dict(c) for c in banked])
    monkeypatch.setattr(e0_crosscheck, "glmm_checks", lambda: [])
    out = printed(e0_crosscheck.check_banked)
    assert CHECKS["E0 cross-checks"].compared(out) == ["artifacts/e0/crosscheck.json"]
    assert not ship_check.SKIPPED_RE.search(out)
    monkeypatch.setattr(e0_crosscheck, "missing_backends", lambda: ["R (Rscript)"])
    out = printed(e0_crosscheck.check_banked)
    assert CHECKS["E0 cross-checks"].compared(out) == [] and ship_check.SKIPPED_RE.search(out)
    # The E2 recompute: its verdict line, PASS and FAIL.
    found = e2.Verification([], {})
    monkeypatch.setattr(e2, "verify_artifacts", lambda boards: found)
    out = printed(lambda: reanalysis.main(["--verify"]))
    assert CHECKS["E2 results and E3 bounds"].compared(out) == [
        "artifacts/e2/tb2/results.json",
        "artifacts/e2/epoch-swebench/results.json",
        "artifacts/e3/bounds.json",
    ]
    found = e2.Verification(["tb2: recomputed results differ"], {})
    out = printed(lambda: reanalysis.main(["--verify"]))
    assert CHECKS["E2 results and E3 bounds"].compared(out) == []
    # The README's quoted demo output: a fresh report run, then a stale banked file.
    excerpt = load("readme_excerpt")
    out = printed(lambda: excerpt.main(["--check"]))
    assert CHECKS["README excerpt"].compared(out) == ["artifacts/demo/readme-excerpt.txt"]
    monkeypatch.setattr(excerpt, "OUT", _write(tmp_path / "demo" / "stale.txt", "stale\n"))
    monkeypatch.setattr(excerpt, "REPO", tmp_path)
    out = printed(lambda: excerpt.main(["--check"]))
    assert out.startswith("README-EXCERPT: FAIL") and CHECKS["README excerpt"].compared(out) == []


def test_each_derived_check_covers_the_files_its_tool_compares() -> None:
    from noisefloor import e0_crosscheck, e0_validity, method_pilots
    from noisefloor.reanalysis import e2

    def shown(path: Path) -> str:
        return path.relative_to(REPO).as_posix()

    noise_floor, vs = load("noise_floor"), load("validity_summary")
    assert CHECKS["noise floor"].covers == (shown(noise_floor.OUT),)
    assert CHECKS["method pilots"].covers == (shown(method_pilots.DIR / "summary.json"),)
    summaries = {path for outs in vs.OUTPUTS.values() for path in outs}
    assert set(CHECKS["validation summaries"].covers) == summaries
    validity = {shown(e0_validity.VALIDITY), shown(e0_validity.HEADLINE)}
    assert set(CHECKS["E0 validity outputs"].covers) == validity
    assert CHECKS["E0 cross-checks"].covers == (e0_crosscheck.ARTIFACT,)
    results = {f"artifacts/e2/{board}/results.json" for board in e2.BOARDS}
    assert set(CHECKS["E2 results and E3 bounds"].covers) == results | {e2.BOUNDS}


def test_every_artifact_cited_today_is_accounted_for_and_the_primary_records_are_pinned() -> None:
    claims = json.loads((REPO / "artifacts" / "claims.json").read_text())["claims"]
    covered = {path: c.name for c in ship_check.DERIVED_CHECKS for path in c.covers}
    problems, how = ship_check.claim_sources(_ctx(REPO), covered)
    assert problems == []
    assert set(how) == set(ship_check.cited_artifacts(REPO, claims))
    assert how["artifacts/e0/coverage.json"] == "G5"
    assert {p for p, v in how.items() if v == "primary record"} == set(ship_check.PRIMARY_RECORDS)
    for path, record in ship_check.PRIMARY_RECORDS.items():
        assert _sha(REPO / path) == record.sha256, path
    assert how["artifacts/e0/crosscheck.json"] == "E0 cross-checks"  # wired in by this change
    # Each file a check compares only in part holds nothing beyond what the check recomputes.
    for path, (held, _) in ship_check.PARTLY_COMPARED.items():
        assert held(json.loads((REPO / path).read_text()), covered) == [], path


# G5 re-derives the coverage artifact of every frozen E0 grid from raw lines, which is what lets
# G10 accept a claim on one without a derived check (G10 asks e0_grids for the list).


def _cell(cid: str) -> dict[str, Any]:
    return {"cell": cid, "method": "m", "interval_type": "bootstrap", "nominal": 0.95}


def _bank(root: Path, art: str, prereg: str, cid: str, covered: int, **extra: Any) -> None:
    """A coverage artifact as the bank writes one: coverage and mcse agree with covered."""
    cov = covered / 500
    cell = {**_cell(cid), "replicates": 500, "covered": covered, "coverage": cov}
    cell.update(mcse=math.sqrt(cov * (1 - cov) / 500), params={})
    _write(root / "artifacts/e0" / art, json.dumps({"prereg": prereg, "cells": [cell], **extra}))


def _e0_grids(root: Path) -> dict[str, tuple[str, str, int, dict[str, Any]]]:
    """A base grid and an amendment, one cell each, with raw lines and banked artifacts."""
    grids = {"0003-grid.md": ("S-a", ""), "0005-more.md": ("S-b", "---\namends: 0003\n---\n")}
    chain = ""
    for name, (cid, front) in grids.items():
        block = json.dumps([{**_cell(cid), "replicates": 500}])
        _write(root / "prereg" / name, f"{front}```json e0-grid\n{block}\n```\n")
        chain += json.dumps({"file": f"prereg/{name}", "frozen_at": "2026-11-11T00:00:00Z"}) + "\n"
    _write(root / "prereg" / "CHAIN.jsonl", chain)
    stamp = {
        "env": "e" * 16,
        "analysis": "a" * 16,
        "src_dirty": False,
        "at": "2026-11-12T00:00:00Z",
    }
    rows_a = [{"i": i, "hit": i % 10 != 0} for i in range(500)]
    rows_b = [{"i": i, "hit": i % 20 != 0, "stamp": stamp} for i in range(500)]
    for cid, rows in (("S-a", rows_a), ("S-b", rows_b)):
        _write(root / f"artifacts/e0/raw/{cid}.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    stamps = {"environment": {"env": "e" * 16}, "analysis_code": "a" * 16}
    banked = {
        "coverage.json": ("prereg/0003-grid.md", "S-a", 450, {}),
        "coverage-0005.json": ("prereg/0005-more.md", "S-b", 475, stamps),
    }
    for art, (prereg, cid, covered, extra) in banked.items():
        _bank(root, art, prereg, cid, covered, **extra)
    return banked


def test_g5_re_derives_the_coverage_artifact_of_every_frozen_e0_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    banked = _e0_grids(tmp_path)
    ctx = _ctx(tmp_path)
    arts = [art for _, art in ship_check.e0_grids(ctx)]
    assert arts == ["artifacts/e0/coverage.json", "artifacts/e0/coverage-0005.json"]
    monkeypatch.setattr(ship_check, "check_prereg_link", lambda *args: None)  # needs git history
    with pytest.raises(ship_check.GateError, match="names no headline cells"):  # past each recount
        ship_check.g5(ctx)
    for art, (prereg, cid, covered, extra) in banked.items():
        _bank(tmp_path, art, prereg, cid, covered + 1, **extra)  # one more than the raw lines
        with pytest.raises(ship_check.GateError) as err:
            ship_check.g5(ctx)
        assert (
            str(err.value) == f"cell {cid}: banked covered count does not match its raw replicates"
        )
        _bank(tmp_path, art, prereg, cid, covered, **extra)
