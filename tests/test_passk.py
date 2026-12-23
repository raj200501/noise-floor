"""pass@k and pass^k (evalstats.passk): estimators, intervals, paired comparisons, example.

Every table here is synthetic (labeled synthetic; for tests only).
"""

import dataclasses
import itertools
import math
import subprocess
import sys
import warnings
from collections.abc import Callable, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evalstats import (
    EvalResults,
    PairedComparison,
    SchemaError,
    paired_difference,
    read_csv,
    score_interval,
)
from evalstats.intervals import cluster_wilson_interval
from evalstats.passk import (
    METRICS,
    KComparison,
    NearBoundaryWarning,
    paired_k,
    pass_at_k,
    pass_hat_k,
    task_estimates,
    task_pass_at_k,
    task_pass_hat_k,
)
from synth import make_results

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "docs" / "examples" / "07_pass_at_k.py"
DEMO = REPO / "fixtures" / "demo" / "synthetic_results.csv"

Spec = dict[str, dict[str, list[int]]]


def brute(outcomes: Sequence[int], k: int, metric: str) -> Fraction:
    """Average, over every set of k runs, of: any success (pass@k) or all successes (pass^k)."""
    agg = any if metric == "pass@k" else all
    subsets = list(itertools.combinations(outcomes, k))
    return Fraction(sum(agg(s) for s in subsets), len(subsets))


def frame(spec: Spec) -> EvalResults:
    """Synthetic results from {model: {task: outcomes in run order}}."""
    rows = [
        {"model": model, "task": task, "run": run, "outcome": float(y)}
        for model, tasks in spec.items()
        for task, ys in tasks.items()
        for run, y in enumerate(ys)
    ]
    return EvalResults.from_frame(pd.DataFrame(rows))


def per_task_table(spec: Spec, k: int, metric: str) -> EvalResults:
    """One row per (model, task) with at least k runs, holding the brute-force estimate."""
    rows = [
        {"model": model, "task": task, "run": 0, "outcome": float(brute(ys, k, metric))}
        for model, tasks in spec.items()
        for task, ys in tasks.items()
        if len(ys) >= k
    ]
    return EvalResults.from_frame(pd.DataFrame(rows))


def ragged_pair(seed: int = 7) -> Spec:
    """Two synthetic models with uneven run counts; b never attempted the last four tasks."""
    rng = np.random.default_rng(seed)
    spec: Spec = {"a": {}, "b": {}}
    for t in range(40):
        p = 1 / (1 + math.exp(-rng.normal(0.3, 1.2)))
        for model, low, shift in (("a", 2, 0.1), ("b", 1, -0.1)):
            if model == "b" and t >= 36:
                continue
            runs = int(rng.integers(low, 7))
            prob = min(1.0, max(0.0, p + shift))
            spec[model][f"t{t:02d}"] = [int(rng.random() < prob) for _ in range(runs)]
    return spec


def ceiling_pair() -> Spec:
    """Two synthetic models that succeed on almost every run (4 runs on each of 20 tasks)."""
    a = {f"t{i:02d}": [1, 1, 1, 1] for i in range(18)} | {"t18": [1, 0, 1, 1], "t19": [0, 0, 0, 1]}
    b = {task: [1, 1, 1, 0] if i % 2 else [1, 1, 1, 1] for i, task in enumerate(a)}
    return {"a": a, "b": b}


def quiet(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NearBoundaryWarning)
        return fn(*args, **kwargs)


SHARED_FIELDS = [f.name for f in dataclasses.fields(PairedComparison)]


def assert_same_comparison(got: KComparison, ref: PairedComparison) -> None:
    for name in SHARED_FIELDS:
        assert getattr(got, name) == getattr(ref, name), name


# The per-task estimators.


def test_closed_forms_equal_subset_averages_exhaustively() -> None:
    for n in range(1, 9):
        for c in range(n + 1):
            outcomes = [1] * c + [0] * (n - c)
            for k in range(1, n + 1):
                assert task_pass_at_k(n, c, k) == float(brute(outcomes, k, "pass@k"))
                assert task_pass_hat_k(n, c, k) == float(brute(outcomes, k, "pass^k"))


@pytest.mark.property
@settings(max_examples=150, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=10), st.data())
def test_closed_forms_equal_subset_averages_in_any_run_order(
    outcomes: list[bool], data: st.DataObject
) -> None:
    k = data.draw(st.integers(min_value=1, max_value=len(outcomes)))
    n, c = len(outcomes), sum(outcomes)
    assert task_pass_at_k(n, c, k) == float(brute(outcomes, k, "pass@k"))
    assert task_pass_hat_k(n, c, k) == float(brute(outcomes, k, "pass^k"))


def test_pass_hat_k_is_one_when_every_run_succeeds_and_below_pass_at_k_on_mixed_tasks() -> None:
    for n in range(1, 13):
        for k in range(1, n + 1):
            assert task_pass_hat_k(n, n, k) == task_pass_at_k(n, n, k) == 1.0
            assert task_pass_hat_k(n, 0, k) == task_pass_at_k(n, 0, k) == 0.0
            for c in range(1, n):
                hat, at = task_pass_hat_k(n, c, k), task_pass_at_k(n, c, k)
                if k == 1:
                    assert hat == at == c / n  # the success rate, to the last bit
                else:
                    assert hat < c / n < at


def test_per_task_pass_at_k_rises_and_pass_hat_k_falls_with_k() -> None:
    for n in range(1, 11):
        for c in range(n + 1):
            at = [task_pass_at_k(n, c, k) for k in range(1, n + 1)]
            hat = [task_pass_hat_k(n, c, k) for k in range(1, n + 1)]
            assert at == sorted(at) and hat == sorted(hat, reverse=True)


@pytest.mark.parametrize(("n", "c", "k"), [(3, 4, 1), (3, -1, 1), (3, 1, 4), (3, 1, 0), (0, 0, 1)])
def test_task_estimators_check_their_counts(n: int, c: int, k: int) -> None:
    for fn in (task_pass_at_k, task_pass_hat_k):
        with pytest.raises(ValueError, match="must be"):
            fn(n, c, k)


# A model's pass@k and pass^k.


@st.composite
def ragged_tasks(draw: st.DrawFn) -> dict[str, list[int]]:
    n_tasks = draw(st.integers(min_value=1, max_value=8))
    runs = st.lists(st.integers(min_value=0, max_value=1), min_size=1, max_size=6)
    return {f"t{i}": draw(runs) for i in range(n_tasks)}


@pytest.mark.property
@settings(max_examples=100, deadline=None)
@given(ragged_tasks(), st.integers(min_value=1, max_value=6), st.sampled_from(METRICS))
def test_score_is_the_equal_weight_mean_over_tasks_with_k_runs(
    tasks: dict[str, list[int]], k: int, metric: str
) -> None:
    results = frame({"m": tasks})
    fn = pass_at_k if metric == "pass@k" else pass_hat_k
    kept = [ys for ys in tasks.values() if len(ys) >= k]
    if not kept:
        with pytest.raises(SchemaError, match=f"at least {k} runs"):
            fn(results, "m", k)
        return
    got = quiet(fn, results, "m", k)
    expected = float(np.mean([float(brute(ys, k, metric)) for ys in kept]))
    assert got.estimate == pytest.approx(expected, abs=1e-12)
    assert (got.n_tasks, got.n_dropped) == (len(kept), len(tasks) - len(kept))
    assert (got.model, got.metric, got.k) == ("m", metric, k)


@pytest.mark.parametrize("method", ["cluster_t", "bootstrap", "bca", "cluster_wilson"])
def test_k_of_one_equals_score_interval_exactly(results: EvalResults, method: str) -> None:
    ref = score_interval(results, "a", method=method, n_boot=2000, seed=3)
    for fn in (pass_at_k, pass_hat_k):
        got = fn(results, "a", 1, method=method, n_boot=2000, seed=3)
        assert got.interval == ref.interval
        assert (got.se, got.n_tasks, got.runs_per_task) == (ref.se, ref.n_tasks, ref.runs_per_task)
        assert got.n_dropped == 0 and not got.exploratory
    assert pass_at_k(results, "a", 1).estimate == pytest.approx(results.score("a"), abs=1e-15)


def test_k_of_one_on_the_synthetic_demo_fixture_equals_score_interval() -> None:
    demo = read_csv(DEMO)
    for model in demo.models:
        ref = score_interval(demo, model).interval
        assert pass_at_k(demo, model, 1).interval == ref
        assert pass_hat_k(demo, model, 1).interval == ref


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("method", ["cluster_t", "bootstrap", "bca", "cluster_wilson"])
def test_k_above_one_is_score_interval_on_the_per_task_estimates(metric: str, method: str) -> None:
    spec = ragged_pair()
    table = per_task_table(spec, 3, metric)
    ref = score_interval(table, "a", method=method, n_boot=1000, seed=2)
    fn = pass_at_k if metric == "pass@k" else pass_hat_k
    got = quiet(fn, frame(spec), "a", 3, method=method, n_boot=1000, seed=2)
    assert (got.interval, got.se, got.n_tasks) == (ref.interval, ref.se, ref.n_tasks)
    kept = [len(ys) for ys in spec["a"].values() if len(ys) >= 3]
    assert got.n_dropped == len(spec["a"]) - len(kept) > 0
    assert got.runs_per_task == pytest.approx(float(np.mean(kept)))
    assert got.exploratory


def test_wilson_for_k_above_one_counts_each_task_once(results: EvalResults) -> None:
    got = pass_hat_k(results, "a", 2, method="cluster_wilson")
    est = task_estimates(results, "a", 2, metric="pass^k")
    assert got.interval == cluster_wilson_interval(est.values, np.ones(est.values.size))


def test_pass_at_k_rises_and_pass_hat_k_falls_as_k_grows() -> None:
    results = make_results(n_tasks=40, runs=6, seed=2)
    at = [quiet(pass_at_k, results, "a", k).estimate for k in range(1, 7)]
    hat = [quiet(pass_hat_k, results, "a", k).estimate for k in range(1, 7)]
    assert at == sorted(at) and hat == sorted(hat, reverse=True)
    assert at[0] == hat[0] == score_interval(results, "a").interval.estimate
    assert at[-1] > at[0] > hat[-1]


def test_tasks_with_fewer_than_k_runs_are_dropped_and_counted() -> None:
    results = frame({"m": {"t3": [0, 0, 1], "t1": [1, 0, 1, 1], "t4": [1], "t2": [1, 1]}})
    est = task_estimates(results, "m", 3, metric="pass^k")
    assert est.tasks == ("t1", "t3") and est.dropped == ("t2", "t4") and est.n_dropped == 2
    assert est.runs.tolist() == [4, 3] and est.successes.tolist() == [3, 1]
    assert est.values.tolist() == [0.25, 0.0]  # C(3, 3) / C(4, 3) and C(1, 3) / C(3, 3)
    score = pass_hat_k(results, "m", 3)
    assert (score.n_tasks, score.n_dropped, score.runs_per_task) == (2, 2, 3.5)
    assert score.estimate == 0.125
    empty = task_estimates(results, "m", 5, metric="pass@k")
    assert empty.tasks == () and empty.values.size == 0 and empty.n_dropped == 4
    with pytest.raises(SchemaError, match="no task of 'm' has at least 5 runs"):
        pass_at_k(results, "m", 5)


def test_non_binary_outcomes_are_refused() -> None:
    results = frame({"m": {"t1": [1, 0, 1]}, "other": {"t1": [1, 0, 1]}})
    rows = results.frame.copy()
    rows.loc[1, "outcome"] = 0.5  # model m, task t1, run 1
    partial = EvalResults.from_frame(rows)
    for call in (
        lambda: pass_at_k(partial, "m", 2),
        lambda: pass_hat_k(partial, "m", 1),
        lambda: task_estimates(partial, "m", 2, metric="pass@k"),
        lambda: paired_k(partial, "m", "other", 2, metric="pass^k"),
        lambda: paired_k(partial, "other", "m", 1, metric="pass@k"),
    ):
        with pytest.raises(SchemaError, match="binary outcomes"):
            call()
    # Partial credit in another model's rows does not matter.
    assert quiet(pass_at_k, partial, "other", 2).n_tasks == 1


# Paired comparisons.


@pytest.mark.parametrize("method", ["cluster_t", "bootstrap", "bca", "mover_wilson"])
def test_paired_k_of_one_equals_paired_difference_exactly(
    results: EvalResults, method: str
) -> None:
    ref = paired_difference(results, "a", "b", method=method, n_boot=2000, seed=5)
    for metric in METRICS:
        got = paired_k(results, "a", "b", 1, metric=metric, method=method, n_boot=2000, seed=5)
        assert_same_comparison(got, ref)
        assert (got.n_dropped_a, got.n_dropped_b, got.exploratory) == (0, 0, False)
        assert got.supported == ref.supported


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("method", ["cluster_t", "bootstrap", "bca", "mover_wilson"])
def test_paired_k_is_paired_difference_on_the_per_task_estimates(
    k: int, metric: str, method: str
) -> None:
    spec = ragged_pair()
    ref = paired_difference(
        per_task_table(spec, k, metric), "a", "b", method=method, n_boot=1000, seed=11
    )
    got = quiet(
        paired_k, frame(spec), "a", "b", k, metric=metric, method=method, n_boot=1000, seed=11
    )
    assert_same_comparison(got, ref)
    assert got.n_dropped_a == sum(len(ys) < k for ys in spec["a"].values())
    assert got.n_dropped_b == sum(len(ys) < k for ys in spec["b"].values()) > 0
    assert got.unpaired_tasks_a >= 4  # b never attempted the last four tasks
    assert (got.metric, got.k, got.exploratory) == (metric, k, True)
    assert got.label == ("pass@" if metric == "pass@k" else "pass^") + str(k)


def test_paired_k_needs_shared_tasks_with_k_runs() -> None:
    results = frame({"a": {"t1": [1, 1, 1], "t2": [1]}, "b": {"t1": [1], "t2": [1, 0, 1]}})
    with pytest.raises(SchemaError, match="share no task with at least 2 runs"):
        paired_k(results, "a", "b", 2, metric="pass@k")
    with pytest.raises(ValueError, match="two different models"):
        paired_k(results, "a", "a", 1, metric="pass@k")


# Flags, warnings, and argument checks.


def test_labels_and_flags(results: EvalResults) -> None:
    one, two = pass_at_k(results, "a", 1), pass_hat_k(results, "a", 2)
    assert (one.label, two.label) == ("pass@1", "pass^2")
    assert not one.exploratory and two.exploratory
    assert not one.degenerate and not two.degenerate


def test_zero_width_intervals_are_flagged_degenerate() -> None:
    perfect = {f"t{i}": [1, 1, 1] for i in range(10)}
    results = frame({"a": perfect, "b": {t: [1, 1, 0] for t in perfect}})
    with pytest.warns(NearBoundaryWarning):
        t = pass_hat_k(results, "a", 2)
    assert t.estimate == 1.0 and t.interval.width == 0.0 and t.degenerate
    w = pass_hat_k(results, "a", 2, method="cluster_wilson")
    assert w.estimate == 1.0 and w.interval.hi == pytest.approx(1.0) and w.interval.lo < 0.9
    assert not w.degenerate
    with pytest.warns(NearBoundaryWarning):
        cmp = paired_k(results, "a", "b", 3, metric="pass^k")
    assert cmp.difference.width == 0.0 and cmp.degenerate and cmp.supported


def test_near_boundary_warning_names_the_wilson_type_alternative(results: EvalResults) -> None:
    ceiling = frame(ceiling_pair())
    with pytest.warns(NearBoundaryWarning, match="within 0.1 of 1: .*'cluster_wilson'") as record:
        pass_at_k(ceiling, "a", 3)
    assert {w.filename for w in record if w.category is NearBoundaryWarning} == {__file__}
    with pytest.warns(NearBoundaryWarning, match="method='mover_wilson'") as record:
        paired_k(ceiling, "a", "b", 3, metric="pass@k")
    assert {w.filename for w in record if w.category is NearBoundaryWarning} == {__file__}
    with warnings.catch_warnings():
        warnings.simplefilter("error", NearBoundaryWarning)
        pass_at_k(ceiling, "a", 3, method="cluster_wilson")
        paired_k(ceiling, "a", "b", 3, metric="pass@k", method="mover_wilson")
        pass_at_k(ceiling, "a", 1)  # k = 1 is score_interval's, which does not warn
        pass_hat_k(results, "a", 2)  # not near 0 or 1


@pytest.mark.parametrize("k", [0, -2, 2.0, True, "3", None])
def test_k_must_be_a_positive_integer(results: EvalResults, k: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        pass_at_k(results, "a", k)
    with pytest.raises(ValueError, match="positive integer"):
        paired_k(results, "a", "b", k, metric="pass^k")


def test_numpy_integers_are_accepted_as_k(results: EvalResults) -> None:
    got = pass_at_k(results, "a", np.int64(2))
    assert got.k == 2 and type(got.k) is int


def test_unknown_metric_and_model_are_refused(results: EvalResults) -> None:
    with pytest.raises(ValueError, match=r"unknown metric 'pass@2'; choose from pass@k, pass\^k"):
        task_estimates(results, "a", 2, metric="pass@2")
    with pytest.raises(ValueError, match="unknown metric"):
        paired_k(results, "a", "b", 2, metric="mean")
    with pytest.raises(SchemaError, match=r"unknown model: 'zzz' \(models: a, b\)"):
        pass_at_k(results, "zzz", 1)


# The example.


def test_the_example_runs_on_labeled_synthetic_data() -> None:
    res = subprocess.run(
        [sys.executable, str(EXAMPLE)],
        cwd=EXAMPLE.parent,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.startswith("Synthetic data drawn in this script (not model results)")
    for text in ("pass@1", "pass^3", "exploratory", "dropped", "cluster_wilson", "shared tasks"):
        assert text in res.stdout, text
