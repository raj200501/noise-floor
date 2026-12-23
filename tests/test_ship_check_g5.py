"""G5 re-derives the coverage and MCSE of every banked E0 cell (review B5).

It also holds each artifact to its grid's cells in the grid's order, refuses a coverage
artifact of no frozen grid, and re-derives each cross-check's banked difference. E0 simulates
its data, so every value here is synthetic, the banked artifacts' included.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
PART1 = "artifacts/e0/coverage.json"
CROSS = "artifacts/e0/crosscheck.json"
NOT_COUNTS = r"^synthetic cell S-x: covered .+ of .+ replicates are not counts$"


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"g5_tests_{name}", REPO / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ship_check = load("ship_check")


def part1_cells() -> dict[str, dict[str, Any]]:
    """The banked cells of E0 part 1 (synthetic data), by id."""
    return {c["cell"]: c for c in json.loads((REPO / PART1).read_text())["cells"]}


def summary_message(art: str, cell: dict[str, Any], key: str, banked: Any, want: Any) -> str:
    """The whole failure text G5 gives for one field, as a regular expression."""
    text = (
        f"{art} cell {cell['cell']}: banked {key} {json.dumps(banked)}, re-derived "
        f"{json.dumps(want)} (covered {cell['covered']} of {cell['replicates']} replicates)"
    )
    return f"^{re.escape(text)}$"


def pinned_summary(covered: int, reps: int) -> dict[str, Any]:
    """The cell summary pinned ``noisefloor.e0.summarize`` banks for these counts, read back."""
    from noisefloor import e0, e0_run

    cell = e0.Cell("S-x", "score_interval", "cluster_t", 0.95, reps, {})
    rows = [e0.Replicate(0.5, 0.0, 1.0, 0.5, hit=i < covered) for i in range(reps)]
    text = json.dumps(e0_run._clean(e0.summarize(cell, rows)), allow_nan=False)
    return dict(json.loads(text))


def test_e0_summary_restates_the_pinned_bank_bit_for_bit() -> None:
    """Every pair of counts up to 40 replicates, and a spread at the grids' 500 and 2,000."""
    pairs = [(k, n) for n in range(41) for k in range(n + 1)]
    for n in (500, 2000):
        pairs += [(k, n) for k in (*range(1, n, 37), 0, n - 1, n)]
    for covered, reps in pairs:
        banked = pinned_summary(covered, reps)
        want = ship_check.e0_summary(covered, reps)
        assert (banked["covered"], banked["replicates"]) == (covered, reps)
        assert {key: banked[key] for key in want} == want, (covered, reps)  # exact; null at 0
        ship_check.check_e0_summary("synthetic", banked)


@pytest.mark.usefixtures("unfrozen_ok")
def test_the_pinned_bank_passes_for_every_kind_of_raw_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Synthetic raw lines of each kind, banked by pinned ``e0_run.bank``, pass the check.

    A joint verdict (``hit``, as the simultaneous rank cells record), an interval around a
    truth, a missing bound or truth (a failed fit, or a grouped cell's absent component), lines
    past a cell's replicates, a later line replacing an index, and a cell with no lines. The
    bank lists the cells in the grid's order (not sorted), which G5 requires.
    """
    from noisefloor import e0_run

    root = tmp_path.resolve()
    monkeypatch.setattr(e0_run, "REPO", root)

    def cell(cid: str, method: str, reps: int) -> dict[str, Any]:
        return {
            "cell": cid,
            "method": method,
            "interval_type": "t",
            "nominal": 0.95,
            "replicates": reps,
            "params": {"n_tasks": 20},
        }

    def line(i: int, truth: Any = 0.5, lo: Any = 0.0, hi: Any = 1.0, hit: Any = None) -> str:
        row = {"i": i, "truth": truth, "lo": lo, "hi": hi, "estimate": truth, "hit": hit}
        return json.dumps(row) + "\n"

    grid = [
        cell("R-x", "rank_simultaneous", 7),
        cell("S-x", "score_interval", 9),
        cell("G-x", "glmm_component", 5),
        cell("P-x", "paired_difference", 4),
    ]
    prereg = root / "0003-grid.md"
    prereg.write_text("```json e0-grid\n" + json.dumps(grid) + "\n```\n")
    raw = root / "e0" / "raw"
    raw.mkdir(parents=True)
    lines = {
        "R-x": [line(i, None, 0.0, 2.0, hit=i % 3 != 0) for i in range(7)],
        "S-x": [line(i, lo=0.6 if i % 4 == 0 else 0.4) for i in range(11)],
        "G-x": [line(0, None, None, None), line(1, lo=None), line(2), line(3), line(4)],
    }  # P-x has no lines
    lines["G-x"].append(line(2, truth=2.0))  # a later line for index 2, outside its interval
    for cid, rows in lines.items():
        (raw / f"{cid}.jsonl").write_text("".join(rows))
    e0_run.bank([prereg], root / "e0")
    banked = json.loads((root / "e0" / "coverage.json").read_text())["cells"]
    assert [c["cell"] for c in banked] == ["R-x", "S-x", "G-x", "P-x"]  # the grid's order
    counts = {c["cell"]: (c["covered"], c["replicates"]) for c in banked}
    assert counts == {"R-x": (4, 7), "S-x": (6, 9), "G-x": (2, 5), "P-x": (0, 0)}
    for c in banked:
        ship_check.check_e0_summary("synthetic coverage.json", c)
    empty = next(c for c in banked if c["cell"] == "P-x")
    assert empty["coverage"] is None and empty["mcse"] is None  # NaN, written as null


def test_every_banked_e0_cell_passes() -> None:
    """The real artifacts: coverage.json now, and coverage-0005.json once E0 part 2 banks.

    Every coverage artifact on file is a frozen grid's, lists that grid's cells in its order,
    and every cell in it passes.
    """
    ctx = ship_check.Ctx(REPO, REPO, REPO, True, {}, [])
    grids = ship_check.e0_grids(ctx)
    found = (REPO / "artifacts" / "e0").glob("coverage*.json")
    on_file = {p.relative_to(REPO).as_posix() for p in found}
    assert PART1 in on_file <= {art for _, art in grids}
    checked = 0
    for prereg, art in grids:
        if art not in on_file:  # coverage-0005.json until E0 part 2 banks
            continue
        cells = json.loads((REPO / art).read_text())["cells"]
        grid = ship_check.prereg_block(ctx, prereg, "e0-grid")
        assert [c["cell"] for c in cells] == [c["cell"] for c in grid], art
        for cell in cells:
            ship_check.check_e0_summary(art, cell)
            checked += 1
    assert checked >= len(part1_cells()) > 0


def test_the_reviews_tampered_coverage_fails() -> None:
    """Review B5's edit: P-small-boot's coverage changed, its covered count left as banked."""
    cell = part1_cells()["P-small-boot"]
    want = cell["covered"] / cell["replicates"]
    assert cell["coverage"] == want != 0.931
    tampered = {**cell, "coverage": 0.931}
    with pytest.raises(
        ship_check.GateError, match=summary_message(PART1, cell, "coverage", 0.931, want)
    ):
        ship_check.check_e0_summary(PART1, tampered)


def test_a_tampered_mcse_fails() -> None:
    cells = part1_cells()
    for cid in ("S-tb2-t", "R-tb2-sim"):  # an MCSE above zero, and one at zero (all covered)
        cell = cells[cid]
        bad = cell["mcse"] / 2 if cell["mcse"] else 0.001
        with pytest.raises(
            ship_check.GateError, match=summary_message(PART1, cell, "mcse", bad, cell["mcse"])
        ):
            ship_check.check_e0_summary(PART1, {**cell, "mcse": bad})


def test_a_negative_zero_fails_though_it_equals_zero() -> None:
    """``-0.0 == 0.0`` in Python, but REPORT would print -0.000, and the bank never writes it.

    The bank's zeros are positive: 0 / n for a coverage, sqrt(0.0) for an MCSE.
    """
    assert f"{-0.0:.3f}" == "-0.000" and -0.0 == 0.0
    full = part1_cells()["R-tb2-sim"]  # every replicate covered, so an MCSE of zero
    assert full["covered"] == full["replicates"] and full["mcse"] == 0.0
    assert math.copysign(1.0, full["mcse"]) == 1.0
    with pytest.raises(ship_check.GateError, match=summary_message(PART1, full, "mcse", -0.0, 0.0)):
        ship_check.check_e0_summary(PART1, {**full, "mcse": -0.0})
    none = {"cell": "S-0", "replicates": 500, "covered": 0, **ship_check.e0_summary(0, 500)}
    ship_check.check_e0_summary("synthetic", none)  # no replicate covered: both values 0.0
    for key in ("coverage", "mcse"):
        assert math.copysign(1.0, none[key]) == 1.0
        with pytest.raises(ship_check.GateError, match=f"banked {key} -0.0, re-derived 0.0 "):
            ship_check.check_e0_summary("synthetic", {**none, key: -0.0})


def test_one_unit_in_the_last_place_fails_in_every_banked_cell() -> None:
    """The comparison is exact, so the smallest change to either value fails, in every cell."""
    for cid, cell in part1_cells().items():
        for key in ("coverage", "mcse"):
            for toward in (-1.0, 2.0):
                moved = math.nextafter(cell[key], toward)
                with pytest.raises(ship_check.GateError, match=f"cell {cid}: banked {key} "):
                    ship_check.check_e0_summary(PART1, {**cell, key: moved})


def test_no_tolerance_because_one_unit_moves_a_printed_tie() -> None:
    """At 2,000 replicates every odd covered count gives a three-decimal tie (synthetic cell).

    A change of one unit in the last place, far inside any tolerance such as 1e-12, then
    changes the coverage printed at three decimals, as REPORT's claims print it.
    """
    covered, reps = 1901, 2000
    summary = ship_check.e0_summary(covered, reps)
    cell = {"cell": "S-tie", "replicates": reps, "covered": covered, **summary}
    ship_check.check_e0_summary("synthetic", cell)
    c = summary["coverage"]
    assert isinstance(c, float)
    near = (math.nextafter(c, 0.0), math.nextafter(c, 1.0))
    moved = [x for x in near if f"{x:.3f}" != f"{c:.3f}"]
    assert moved
    for x in moved:
        assert abs(x - c) < 1e-12
        with pytest.raises(ship_check.GateError, match="banked coverage"):
            ship_check.check_e0_summary("synthetic", {**cell, "coverage": x})


@pytest.mark.parametrize(
    ("covered", "reps"),
    [(454.0, 500), (454, 500.0), (True, 500), ("454", 500), (None, 500), (501, 500), (-1, 500)],
)
def test_counts_must_be_integers_in_range(covered: Any, reps: Any) -> None:
    cell = {"cell": "S-x", "replicates": reps, "covered": covered, "coverage": 0.9, "mcse": 0.01}
    with pytest.raises(ship_check.GateError, match=NOT_COUNTS):
        ship_check.check_e0_summary("synthetic", cell)


def test_missing_or_mistyped_values_fail_and_no_replicates_banks_null() -> None:
    summary = ship_check.e0_summary(5, 8)
    cell = {"cell": "S-x", "replicates": 8, "covered": 5, **summary}
    ship_check.check_e0_summary("synthetic", cell)
    for key, value in summary.items():
        for bad in (None, str(value), True, float("nan")):
            with pytest.raises(ship_check.GateError, match=f"banked {key} "):
                ship_check.check_e0_summary("synthetic", {**cell, key: bad})
        with pytest.raises(ship_check.GateError, match=f"banked {key} null"):
            ship_check.check_e0_summary("synthetic", {k: v for k, v in cell.items() if k != key})
    # The bank writes floats: an integer equal to the value is not what it wrote.
    full = {"cell": "S-1", "replicates": 8, "covered": 8, **ship_check.e0_summary(8, 8)}
    assert (full["coverage"], full["mcse"]) == (1.0, 0.0)
    ship_check.check_e0_summary("synthetic", full)
    for key, value in (("coverage", 1), ("mcse", 0)):
        with pytest.raises(ship_check.GateError, match=f"banked {key} {value},"):
            ship_check.check_e0_summary("synthetic", {**full, key: value})
    # With no replicates the bank's NaN is written as null, for both values.
    empty = {"cell": "S-0", "replicates": 0, "covered": 0, "coverage": None, "mcse": None}
    ship_check.check_e0_summary("synthetic", empty)
    with pytest.raises(
        ship_check.GateError, match=re.escape("banked coverage 0.0, re-derived null")
    ):
        ship_check.check_e0_summary("synthetic", {**empty, "coverage": 0.0})


# --------------------------------------------------------------------------- g5 itself


def all_covered(cell: dict[str, Any]) -> dict[str, Any]:
    """A grid cell banked with every replicate covered."""
    reps = int(cell["replicates"])
    return {**cell, "covered": reps, **ship_check.e0_summary(reps, reps)}


def two_grids(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A base grid and an amendment under ``root``, each banked (synthetic); returns artifacts/e0.

    The base grid names no headline cells, so G5 stops there once every cell has passed. The
    commit order (git) and the raw recount have their own tests and are stubbed here.
    """
    base: list[dict[str, Any]] = [
        {
            "cell": "S-a",
            "method": "m",
            "interval_type": "t",
            "nominal": 0.95,
            "replicates": 2000,
            "params": {"n_tasks": 20, "runs": 1},
        }
    ]
    glmm: list[dict[str, Any]] = [
        {
            "cell": f"G-e1-{component}",
            "method": "m",
            "interval_type": "parametric_bootstrap",
            "nominal": 0.95,
            "replicates": 500,
            "params": {"group": "e1", "component": component},
        }
        for component in ("task", "day")
    ]
    pre = root / "prereg"
    pre.mkdir(parents=True)
    (pre / "0003-grid.md").write_text("```json e0-grid\n" + json.dumps(base) + "\n```\n")
    config = {"planted": {"task_var": 4.0}}
    (pre / "0005-glmm.md").write_text(
        "---\namends: 0003\n---\n```json e0-grid\n" + json.dumps(glmm) + "\n```\n\n"
        "```json recovery-config\n" + json.dumps(config) + "\n```\n"
    )
    chain = [
        {"file": f"prereg/{name}", "frozen_at": "2026-11-11T00:00:00Z"}
        for name in ("0003-grid.md", "0005-glmm.md")
    ]
    (pre / "CHAIN.jsonl").write_text("".join(json.dumps(e) + "\n" for e in chain))
    e0 = root / "artifacts" / "e0"
    e0.mkdir(parents=True)
    stamps = {"environment": {"env": "e" * 16}, "analysis_code": "a" * 16}
    for art, prereg, cells in (
        ("coverage.json", "prereg/0003-grid.md", base),
        ("coverage-0005.json", "prereg/0005-glmm.md", glmm),
    ):
        extra = stamps if art != "coverage.json" else {}
        banked = [all_covered(c) for c in cells]
        (e0 / art).write_text(json.dumps({"prereg": prereg, "cells": banked, **extra}))
    monkeypatch.setattr(ship_check, "check_prereg_link", lambda *args: None)
    monkeypatch.setattr(ship_check, "raw_covered", lambda ctx, cell, reps, **kw: reps)
    return e0


def edit(path: Path, change: Any) -> None:
    data = json.loads(path.read_text())
    change(data["cells"])
    path.write_text(json.dumps(data))


def g5_error(root: Path) -> str:
    ctx = ship_check.Ctx(repo=root, clone=root, tmp=root, fast=True, env={}, netns=[])
    with pytest.raises(ship_check.GateError) as caught:
        ship_check.g5(ctx)
    return str(caught.value)


def test_g5_passes_every_cell_of_clean_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    two_grids(tmp_path, monkeypatch)
    assert g5_error(tmp_path).endswith("names no headline cells")  # after the cells


def test_g5_names_the_artifact_cell_field_and_both_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e0 = two_grids(tmp_path / "part2", monkeypatch)
    edit(e0 / "coverage-0005.json", lambda cells: cells[0].update(coverage=0.99))
    assert g5_error(tmp_path / "part2") == (
        "artifacts/e0/coverage-0005.json cell G-e1-task: banked coverage 0.99, re-derived 1.0 "
        "(covered 500 of 500 replicates)"
    )
    e0 = two_grids(tmp_path / "part1", monkeypatch)
    edit(e0 / "coverage.json", lambda cells: cells[0].update(mcse=0.001))
    assert g5_error(tmp_path / "part1") == (
        "artifacts/e0/coverage.json cell S-a: banked mcse 0.001, re-derived 0.0 "
        "(covered 2000 of 2000 replicates)"
    )


def test_g5_refuses_cells_out_of_their_grids_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A claim reads a cell by its position, so swapping two cells would move what it reads.

    Each swapped entry is consistent in itself (its id, params, counts, coverage, and MCSE
    agree, and its raw lines give its count), so only the order rule stops the swap.
    """
    e0 = two_grids(tmp_path, monkeypatch)
    counts = {"G-e1-task": 470, "G-e1-day": 495}  # of 500 replicates each

    def counted(cells: list[dict[str, Any]]) -> None:
        for c in cells:
            c.update(covered=counts[c["cell"]], **ship_check.e0_summary(counts[c["cell"]], 500))

    def recount(ctx: object, cell: str, reps: int, **kw: object) -> int:
        return counts.get(cell, reps)  # the base cell stays all covered, as two_grids banks it

    edit(e0 / "coverage-0005.json", counted)
    monkeypatch.setattr(ship_check, "raw_covered", recount)
    assert g5_error(tmp_path).endswith("names no headline cells")  # after the cells
    edit(e0 / "coverage-0005.json", lambda cells: cells.reverse())
    assert g5_error(tmp_path) == (
        "artifacts/e0/coverage-0005.json does not list the cells of prereg/0005-glmm.md in its "
        "grid's order"
    )


@pytest.mark.parametrize("name", ["coverage-0007.json", "coverage-old.json", "coverage2.json"])
def test_g5_refuses_a_coverage_artifact_of_no_frozen_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """``noisefloor.e0_validity`` merges every coverage-*.json into its outputs, and a claim may
    cite any artifact, so one that G5 does not check fails, here a copy citing the base grid."""
    e0 = two_grids(tmp_path, monkeypatch)
    (e0 / name).write_text((e0 / "coverage.json").read_text())
    assert g5_error(tmp_path) == f"coverage artifact of no frozen E0 grid: artifacts/e0/{name}"


def test_g5_refuses_a_cell_listed_twice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A claim reads a cell by its position, so a second, edited copy must not go unchecked.

    The copy here is consistent in itself (its coverage and MCSE follow from its counts), so
    only the listing rule stops it; the raw recount reads one entry per cell id.
    """
    e0 = two_grids(tmp_path, monkeypatch)
    copy = {"covered": 450, **ship_check.e0_summary(450, 500)}
    edit(e0 / "coverage-0005.json", lambda cells: cells.insert(0, {**cells[0], **copy}))
    assert g5_error(tmp_path) == "artifacts/e0/coverage-0005.json lists G-e1-task more than once"


def test_g5_requires_the_grids_params(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Claims read task and run counts from a cell's banked params, copied from the grid."""
    e0 = two_grids(tmp_path / "edited", monkeypatch)
    edit(e0 / "coverage.json", lambda cells: cells[0]["params"].update(n_tasks=21))
    assert g5_error(tmp_path / "edited") == "cell S-a params differ from prereg"
    e0 = two_grids(tmp_path / "dropped", monkeypatch)
    edit(e0 / "coverage-0005.json", lambda cells: cells[1].pop("params"))
    assert g5_error(tmp_path / "dropped") == "cell G-e1-day params differ from prereg"
    # A grid cell with no params is banked with an empty object (noisefloor.e0.cells_from_grid).
    root = tmp_path / "none"
    e0 = two_grids(root, monkeypatch)
    grid = root / "prereg" / "0003-grid.md"
    text = grid.read_text().replace(', "params": {"n_tasks": 20, "runs": 1}', "")
    assert text != grid.read_text()
    grid.write_text(text)
    edit(e0 / "coverage.json", lambda cells: cells[0].update(params={}))
    assert g5_error(root).endswith("names no headline cells")  # after the cells


def test_every_banked_e0_cell_carries_its_grids_params() -> None:
    """The real artifacts, each against the frozen grid it cites."""
    ctx = ship_check.Ctx(REPO, REPO, REPO, True, {}, [])
    checked = 0
    for prereg, art in ship_check.e0_grids(ctx):
        if (REPO / art).exists():  # coverage-0005.json once E0 part 2 banks
            grid = {c["cell"]: c for c in ship_check.prereg_block(ctx, prereg, "e0-grid")}
            for cell in json.loads((REPO / art).read_text())["cells"]:
                plan = grid[cell["cell"]]
                assert cell.get("params", {}) == plan.get("params", {}), cell["cell"]
                checked += 1
    assert checked >= len(part1_cells()) > 0


def headlined(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """``two_grids`` run to G5's end: ``S-a`` is the base grid's headline cell, one cross-check
    is banked (synthetic, exact in binary), and the library and pytest runs pass (stubbed)."""
    e0 = two_grids(root, monkeypatch)
    grid = root / "prereg" / "0003-grid.md"
    grid.write_text(
        grid.read_text() + "\nHeadline cells (synthetic): `S-a`. Every headline cell.\n"
    )
    (root / "artifacts" / "headline_cells.json").write_text(json.dumps({"cells": ["S-a"]}))
    check = {"name": "synthetic check", "value": 0.5, "reference": 0.4375, "tolerance": 0.25}
    check.update(reference_impl="statsmodels (synthetic)", abs_diff=0.0625)
    (e0 / "crosscheck.json").write_text(json.dumps({"checks": [check]}))
    printed = {"unsupported": "[]", "property": ""}

    def ran(ctx: Any, name: str, cmd: list[str], **kw: Any) -> Any:
        return ship_check.Result(0, printed[name], 0.0, printed[name])

    monkeypatch.setattr(ship_check, "run", ran)
    monkeypatch.setattr(ship_check, "junit_counts", lambda path: (1, 0))
    return e0


def test_g5_rederives_each_banked_cross_check_difference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REPORT cites the largest ``abs_diff``, so G5 re-derives each one from value and reference.

    Halving it, as a reviewer did with every banked one, leaves it inside the tolerance, so only
    the re-derivation stops it.
    """
    e0 = headlined(tmp_path, monkeypatch)
    ctx = ship_check.Ctx(tmp_path, tmp_path, tmp_path, True, {}, [], setup_ok=True)
    assert ship_check.g5(ctx) == (
        "3 cells, 0 failing (all unsupported), headline 1 pass; 1 cross-checks; 1 property tests"
    )
    path = e0 / "crosscheck.json"
    data = json.loads(path.read_text())
    data["checks"][0]["abs_diff"] /= 2  # value and reference as banked
    path.write_text(json.dumps(data))
    with pytest.raises(ship_check.GateError) as caught:
        ship_check.g5(ctx)
    assert str(caught.value) == (
        "cross-check synthetic check: banked abs_diff 0.03125, re-derived 0.0625"
    )


# --------------------------------------------------------------------------- cross-checks


def cross_checks() -> list[dict[str, Any]]:
    """The banked E0 cross-checks (the synthetic demo fixture and simulated GLMM data)."""
    return list(json.loads((REPO / CROSS).read_text())["checks"])


def cross_message(check: dict[str, Any], banked: Any, want: float) -> str:
    """The whole failure text for a cross-check's difference, as a regular expression."""
    text = f"cross-check {check['name']}: banked abs_diff {json.dumps(banked)}, re-derived "
    return f"^{re.escape(text + json.dumps(want))}$"


def test_every_banked_cross_check_passes() -> None:
    checks = cross_checks()
    assert checks
    for c in checks:
        ship_check.check_crosscheck(c)


def test_the_largest_banked_difference_halved_fails() -> None:
    """The one REPORT cites (``report.e0.cc.maxdiff``), halved inside its tolerance."""
    worst = max(cross_checks(), key=lambda c: float(c["abs_diff"]))
    diff = abs(worst["value"] - worst["reference"])
    assert worst["abs_diff"] == diff > 0 and diff / 2 <= worst["tolerance"]
    with pytest.raises(ship_check.GateError, match=cross_message(worst, diff / 2, diff)):
        ship_check.check_crosscheck({**worst, "abs_diff": diff / 2})


def test_each_banked_difference_is_compared_bit_for_bit() -> None:
    """One unit in the last place either way fails, and so does a negative zero for a zero."""
    for c in cross_checks():
        diff = abs(c["value"] - c["reference"])
        moved = [math.nextafter(diff, -1.0), math.nextafter(diff, 1.0)]
        for bad in [*moved, -0.0] if diff == 0.0 else moved:
            with pytest.raises(ship_check.GateError, match=cross_message(c, bad, diff)):
                ship_check.check_crosscheck({**c, "abs_diff": bad})


def test_a_missing_or_mistyped_difference_fails() -> None:
    zero = next(c for c in cross_checks() if c["value"] == c["reference"])
    for bad in (0, True, "0.0", None, float("nan")):
        with pytest.raises(ship_check.GateError, match=r"banked abs_diff .+, re-derived 0\.0$"):
            ship_check.check_crosscheck({**zero, "abs_diff": bad})
    gone = {k: v for k, v in zero.items() if k != "abs_diff"}
    with pytest.raises(ship_check.GateError, match=cross_message(zero, None, 0.0)):
        ship_check.check_crosscheck(gone)


def test_a_cross_check_states_a_tolerance_and_meets_it() -> None:
    """The rules G5 already had, now in the helper (synthetic changes to a banked check)."""
    first = cross_checks()[0]
    with pytest.raises(ship_check.GateError, match=r"states no tolerance$"):
        ship_check.check_crosscheck({**first, "tolerance": 0.0})
    off = {**first, "value": 0.5, "reference": 0.25, "abs_diff": 0.25}
    with pytest.raises(ship_check.GateError, match=r" off by 0\.25 > 1e-10$"):
        ship_check.check_crosscheck(off)
