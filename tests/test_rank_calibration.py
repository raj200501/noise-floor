"""Tests for tools/rank_calibration.py (exploratory, D-051).

Simulated score matrices are synthetic and the E2 sandbox holds mock snapshots; the tests that
build the banked-score configurations read the banked E2 entry scores.
"""

import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evalstats import EvalResults, rank_confidence
from evalstats.rank import _pairwise
from evalstats.rank_studentized import rank_confidence_studentized
from noisefloor import e0
from noisefloor.e0_run import grid_from_prereg
from noisefloor.reanalysis import e2
from test_e2 import sandbox_repo  # noqa: F401  (mock E2 snapshots, used by name)

TOOLS = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))  # spawned workers import the tool by this name
tool = importlib.import_module("rank_calibration")

CELLS = {c.cell: c for c in grid_from_prereg(tool.GRID)}


def matrix_results(scores: np.ndarray) -> EvalResults:
    rows = [
        (f"m{m}", f"t{t:03d}", "0", float(scores[t, m]))
        for t in range(scores.shape[0])
        for m in range(scores.shape[1])
    ]
    return EvalResults.from_frame(pd.DataFrame(rows, columns=["model", "task", "run", "outcome"]))


def small_config(n_boot: int = 100) -> "tool.Config":
    return next(c for c in tool.configurations(n_boot) if c.name == "R-small-sim/spread")


@pytest.mark.parametrize("cell", ["R-small-sim", "R-tb2-sim"])
def test_draw_scores_is_e0s_rank_frame(cell: str) -> None:
    p = CELLS[cell].params
    res, effects = e0._rank_frame(CELLS[cell], np.random.default_rng(5))
    n_tasks = int(p["n_tasks"])
    expected = (
        res.frame.pivot_table(index="task", columns="model", values="outcome", aggfunc="mean")
        .reindex(index=[f"t{t}" for t in range(n_tasks)])
        .reindex(columns=[f"m{m}" for m in range(len(effects))])
        .to_numpy()
    )
    got = tool.draw_scores(
        np.random.default_rng(5),
        effects,
        n_tasks=n_tasks,
        runs=int(p["runs"]),
        intercept=float(p.get("intercept", 0.0)),
        task_sd=float(p["task_sd"]),
        model_task_sd=float(p.get("model_task_sd", 0.0)),
    )
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-15)


def test_critical_values_are_the_library_methods() -> None:
    scores = np.random.default_rng(2).beta(2.0, 3.0, size=(30, 5))
    res = matrix_results(scores)
    fixed, stud = tool.critical_values(scores, 300, 0.9, 17)
    assert fixed == rank_confidence(res, level=0.9, n_boot=300, seed=17).critical_value
    assert stud == rank_confidence_studentized(res, level=0.9, n_boot=300, seed=17).critical_value


def claims_for(scores: list[float], truth: list[float], crit: float) -> tuple:
    m = np.array(scores)
    mean = m[:, None] - m[None, :]
    se = np.full_like(mean, 0.01)
    np.fill_diagonal(se, 0.0)
    return tool.score_claims(mean, se, crit, np.array(truth))


def test_score_claims() -> None:
    # No orderings: every interval is [1, M], which holds any truth.
    assert claims_for([0.5, 0.4, 0.3], [0.4, 0.4, 0.4], 100.0) == (True, True, True, 3.0)
    # Every pair ordered, as in truth; the pairwise intervals miss the true differences.
    assert claims_for([0.5, 0.4, 0.3], [0.6, 0.4, 0.2], 1.0) == (False, True, True, 1.0)
    # Every pair ordered, all truly tied: orderings between tied entries are false.
    assert claims_for([0.5, 0.4, 0.3], [0.4, 0.4, 0.4], 1.0) == (False, False, False, 1.0)
    # Entries 0 and 1 tied in truth, ordered by the method: entry 1 could rank first.
    _, rank_ok, no_false, _ = claims_for([0.5, 0.4, 0.1], [0.5, 0.5, 0.1], 1.0)
    assert not rank_ok and not no_false
    # Tied entries left unordered, the third ordered below both: covered.
    assert claims_for([0.5, 0.5, 0.1], [0.5, 0.5, 0.1], 1.0) == (True, True, True, 2.0)
    # Ordered against the truth.
    assert claims_for([0.5, 0.4], [0.4, 0.5], 1.0)[1:3] == (False, False)


def test_realized_max_t() -> None:
    mean = np.array([[0.0, 0.2], [-0.2, 0.0]])
    se = np.array([[0.0, 0.1], [0.1, 0.0]])
    assert tool.realized_max_t(mean, se, np.array([0.5, 0.4])) == pytest.approx(1.0)
    zero = np.zeros((2, 2))
    assert tool.realized_max_t(zero, zero, np.array([0.5, 0.5])) == 0.0
    assert tool.realized_max_t(zero, zero, np.array([0.5, 0.4])) == np.inf


def test_replicates_do_not_depend_on_chunks() -> None:
    config = small_config()
    each = [tool.run_replicate(config, 7, i) for i in range(3)]
    assert tool.run_chunk((config, 7, 0, 3))[2] == each
    assert tool.run_chunk((config, 7, 1, 3))[2] == each[1:]
    assert tool.run_replicate(config, 8, 0) != each[0]
    jobs = list(tool.jobs_for([config, config], 7, 7, 2))
    assert [(start, stop) for _, _, start, stop in jobs[: len(jobs) // 2]] == [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 6),
        (6, 7),
    ]


def test_configurations_follow_the_grid() -> None:
    names = [c.name for c in tool.configurations(100)]
    assert names == [
        "R-tb2-sim/spread",
        "R-tb2-sim/tied",
        "R-tb2-sim/banked-tb2",
        "R-ep-sim/spread",
        "R-ep-sim/tied",
        "R-ep-sim/banked-epoch-swebench",
        "R-small-sim/spread",
        "R-small-sim/tied",
    ]
    configs = {c.name: c for c in tool.configurations()}
    small = configs["R-small-sim/spread"]
    p = CELLS["R-small-sim"].params
    assert small.effects == tuple(p["effects"]) and small.n_boot == p["n_boot"]
    assert len(set(configs["R-tb2-sim/tied"].truths().tolist())) == 1
    banked = configs["R-tb2-sim/banked-tb2"]
    path = e2.ARTIFACTS / "e2" / "tb2" / "results.json"
    entries = json.loads(path.read_text())["sets"]["primary"]["entries"]
    np.testing.assert_allclose(banked.truths(), [e["score"] for e in entries], atol=1e-9)
    assert banked.truth_source.startswith("artifacts/e2/tb2/results.json sha256 ")


def test_banked_effects() -> None:
    p = CELLS["R-ep-sim"].params
    effects = tool.banked_effects([0.2, 0.5, 0.9], p)
    assert [e0._true_score(e, p) for e in effects] == pytest.approx([0.2, 0.5, 0.9], abs=1e-9)
    with pytest.raises(tool.CalibrationError):
        tool.banked_effects([1.0], p)


def test_clean() -> None:
    assert tool.clean({"a": [1.0, float("nan")], 2: (float("inf"), "x")}) == {
        "a": [1.0, None],
        "2": [None, "x"],
    }


def test_arguments() -> None:
    for argv in (["--quick"], ["--workers", "0"], ["--replicates", "0"]):
        with pytest.raises(SystemExit):
            tool.parse_args(argv)


def test_default_output_needs_a_full_run_of_committed_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_build(*args: object) -> None:
        raise AssertionError("the run must not start")

    monkeypatch.setattr(tool, "build", no_build)
    monkeypatch.setattr(tool.provenance, "environment", lambda: {"src_dirty": True})
    assert tool.main([]) == 1
    monkeypatch.setattr(tool.provenance, "environment", lambda: {"src_dirty": False})
    monkeypatch.setattr(tool, "git_dirty", lambda path: False)
    assert tool.main(["--quick", "--out", str(tool.OUT)]) == 1


@pytest.mark.usefixtures("sandbox_repo")
def test_quick_run_writes_a_labeled_artifact(tmp_path: Path) -> None:
    e2.analyze()
    out = tmp_path / "out" / "calibration.json"
    assert tool.main(["--quick", "--out", str(out), "--workers", "1", "--seed", "3"]) == 0
    art = json.loads(out.read_text())
    assert art["quick"] is True and art["label"].startswith("exploratory, not preregistered")
    assert "prereg" not in art
    prov = art["provenance"]
    script = (TOOLS / "rank_calibration.py").read_bytes()
    assert prov["script_sha256"] == hashlib.sha256(script).hexdigest()
    assert prov["module_sha256"] == hashlib.sha256(tool.MODULE.read_bytes()).hexdigest()
    assert prov["git_sha"] == prov["environment"]["commit"] and prov["environment"]["analysis"]
    assert prov["command"].startswith("python tools/rank_calibration.py --quick --out ")
    sims = art["simulations"]
    assert sims["label"].startswith("synthetic")
    configs = {c["name"]: c for c in sims["configurations"]}
    assert len(configs) == 8 and art["settings"]["replicates"] == 2
    for config in configs.values():
        assert config["replicates"] == 2 and config["params"]["n_boot"] == tool.QUICK_N_BOOT
        for method in tool.METHODS:
            for metric in tool.METRICS:
                entry = config["methods"][method][metric]
                assert 0 <= entry["rate"] <= 1 and entry["mcse"] >= 0
    assert configs["R-tb2-sim/spread"]["headline_cell"] is True
    assert configs["R-small-sim/tied"]["headline_cell"] is False
    assert configs["R-small-sim/tied"]["true_scores"]["n_distinct"] == 1
    reanalysis = art["reanalysis"]
    assert reanalysis["label"].startswith("exploratory") and reanalysis["n_boot"] == e2.N_BOOT
    for board in e2.BOARDS:
        got = reanalysis["boards"][board]
        banked = json.loads((e2.ARTIFACTS / "e2" / board / "results.json").read_text())
        q2 = banked["sets"]["primary"]["q2"]
        assert got["reproduced"] is True
        assert got["fixed_se"]["critical_value"] == q2["critical_value"]
        assert got["studentized"]["critical_value"] > 0
        assert set(got["studentized_stepdown"]["top_set"]) <= set(got["studentized"]["top_set"])
        assert len(got["intervals"]) == got["n_entries"]


@pytest.mark.usefixtures("sandbox_repo")
def test_a_failed_reproduction_stops_the_run(tmp_path: Path) -> None:
    e2.analyze()
    path = e2.ARTIFACTS / "e2" / "tb2" / "results.json"
    banked = json.loads(path.read_text())
    banked["sets"]["primary"]["q2"]["critical_value"] += 1e-12
    path.write_text(json.dumps(banked))
    out = tmp_path / "calibration.json"
    assert tool.main(["--quick", "--out", str(out)]) == 1 and not out.exists()
    (e2.TB2_SNAPSHOT / "jobs.csv.gz").write_bytes(b"tampered")
    with pytest.raises(tool.CalibrationError, match="manifest hash"):
        tool.reanalyze("tb2")


def test_workers_do_not_change_the_rows() -> None:
    configs = [small_config(50)]
    one = tool.simulate(configs, 5, 11, 1)
    two = tool.simulate(configs, 5, 11, 2)
    assert one["R-small-sim/spread"][0] == two["R-small-sim/spread"][0]
    assert len(one["R-small-sim/spread"][0]) == 5
    scores = tool.draw_scores(
        tool.replicate_seeds(11, configs[0].name, 0)[0],
        configs[0].effects,
        n_tasks=40,
        runs=1,
        intercept=0.0,
        task_sd=1.0,
        model_task_sd=0.5,
    )
    mean, se = _pairwise(scores)
    assert one["R-small-sim/spread"][0][0][0] == tool.realized_max_t(mean, se, configs[0].truths())
