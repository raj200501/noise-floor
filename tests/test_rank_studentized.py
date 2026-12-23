"""Tests for the studentized rank-confidence method (exploratory, D-051). All data is synthetic."""

import math

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from scipy import stats

import evalstats
from evalstats import EvalResults, SchemaError
from evalstats import rank as fixed
from evalstats import rank_studentized as rs
from evalstats.rank import _pairwise, complete_score_matrix, rank_confidence
from evalstats.rank_studentized import (
    rank_confidence_studentized,
    resample_counts,
    studentized_draws,
    studentized_t,
)
from synth import make_results

FloatArray = npt.NDArray[np.float64]


def matrix_results(scores: FloatArray) -> EvalResults:
    """EvalResults with one run per (model, task) whose outcome is the given score (synthetic)."""
    n_tasks, n_models = scores.shape
    rows = [
        {"model": f"m{m}", "task": f"t{t:03d}", "run": 0, "outcome": float(scores[t, m])}
        for m in range(n_models)
        for t in range(n_tasks)
    ]
    return EvalResults.from_frame(pd.DataFrame(rows))


def leaderboard(
    gaps: tuple[float, ...], n_tasks: int = 60, runs: int = 2, seed: int = 0
) -> EvalResults:
    names = tuple(f"m{i}" for i in range(len(gaps)))
    probs = tuple(1 / (1 + np.exp(-g)) for g in gaps)
    return make_results(n_tasks=n_tasks, runs=runs, models=names, p=probs, seed=seed)


def brute_t(scores: FloatArray, counts: npt.NDArray[np.int64]) -> FloatArray:
    """t*[b, j, k] by an explicit loop over resampled task indices and pairs (the documented rule).

    A variance at or below the rounding tolerance counts as zero: a pair with zero original se
    contributes 0, and a resample with zero se* uses the original se.
    """
    n_tasks, n_models = scores.shape
    mean, se = _pairwise(scores)
    top = np.abs(scores).max(axis=0)
    eps = float(np.finfo(np.float64).eps)
    out = np.zeros((len(counts), n_models, n_models))
    for b, row in enumerate(counts):
        sample = scores[np.repeat(np.arange(n_tasks), row)]
        for j in range(n_models):
            for k in range(n_models):
                tol = rs.ROUNDING_FACTOR * n_tasks * eps * (top[j] + top[k]) ** 2
                if j == k or se[j, k] ** 2 * (n_tasks - 1) <= tol:
                    continue
                diffs = sample[:, j] - sample[:, k]
                dev = diffs.mean() - mean[j, k]
                popvar = float(diffs.var(ddof=0))
                se_star = math.sqrt(popvar / (n_tasks - 1)) if popvar > tol else 0.0
                out[b, j, k] = abs(dev) / (se_star if se_star > 0 else se[j, k])
    return out


def test_vectorized_t_equals_brute_force_loop() -> None:
    rng = np.random.default_rng(11)
    scores = rng.beta(2.0, 3.0, size=(23, 5))
    counts = np.vstack(list(resample_counts(23, 60, np.random.default_rng(3))))
    assert np.allclose(studentized_t(scores, counts), brute_t(scores, counts), rtol=0, atol=1e-12)


def test_vectorized_t_equals_brute_force_with_constant_resamples() -> None:
    # Models 0 and 1 differ on one task only, so many resamples hold a constant difference
    # (se* = 0) and take the original se; the brute-force loop applies the same rule exactly.
    rng = np.random.default_rng(12)
    scores = rng.integers(0, 4, size=(15, 4)) / 3.0
    scores[:, 1] = scores[:, 0]
    scores[4, 1] = 1.0 - scores[4, 0]
    counts = np.vstack(list(resample_counts(15, 200, np.random.default_rng(4))))
    sample_has = counts[:, 4] > 0
    assert sample_has.any() and (~sample_has).any()
    vec = studentized_t(scores, counts)
    assert np.allclose(vec, brute_t(scores, counts), rtol=0, atol=1e-12)
    mean, se = _pairwise(scores)
    without = vec[~sample_has, 0, 1]
    assert np.allclose(without, abs(mean[0, 1]) / se[0, 1], rtol=0, atol=1e-12)


def test_resamples_are_rank_py_resamples() -> None:
    # Same seed and n_boot: the same task resamples as evalstats.rank, so the fixed-se draws
    # rebuilt from these counts equal rank.py's own draws exactly.
    rng = np.random.default_rng(5)
    scores = rng.beta(2.0, 2.0, size=(31, 4))
    mean, se = _pairwise(scores)
    n_boot = 1234
    rebuilt = []
    for counts in resample_counts(31, n_boot, np.random.default_rng(77)):
        boot_means = (counts / 31) @ scores
        boot_diff = boot_means[:, :, None] - boot_means[:, None, :]
        t = np.abs(boot_diff - mean[None]) / np.where(se > 0, se, np.inf)[None]
        rebuilt.append(t.max(axis=2))
    expected = fixed._max_t(scores, mean, se, n_boot, np.random.default_rng(77))
    assert np.array_equal(np.vstack(rebuilt), expected)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_two_models_on_normal_data_match_the_paired_t_quantile(seed: int) -> None:
    rng = np.random.default_rng(1000 + seed)
    scores = 0.5 + 0.1 * rng.normal(size=(30, 2))
    res = matrix_results(scores)
    stud = rank_confidence_studentized(res, n_boot=4000, seed=seed)
    fixed_se = rank_confidence(res, n_boot=4000, seed=seed)
    t_quantile = float(stats.t.ppf(0.975, 29))
    assert abs(stud.critical_value - t_quantile) < 0.15
    assert stud.critical_value > fixed_se.critical_value


def test_one_discordant_task_gives_a_finite_critical_value() -> None:
    scores = np.tile(np.array([[0.0], [1.0]]), (20, 2)).astype(np.float64)
    scores[7, 1] = 1.0 - scores[7, 0]
    res = matrix_results(scores)
    rc = rank_confidence_studentized(res, n_boot=2000, seed=0)
    assert math.isfinite(rc.critical_value) and 0 < rc.critical_value < 5
    assert all(r.best_rank == 1 and r.worst_rank == 2 for r in rc.intervals)


def test_identical_models_and_a_constant_gap_keep_c_finite() -> None:
    rng = np.random.default_rng(8)
    base = rng.integers(1, 9, size=40) / 10.0
    other = rng.integers(0, 11, size=40) / 10.0
    # m0 and m1 are identical (se 0); m2 scores exactly 0.1 below m0 on every task, so its
    # differences with m0 are constant up to rounding.
    scores = np.column_stack([base, base, base - 0.1, other])
    rc = rank_confidence_studentized(matrix_results(scores), n_boot=1000, seed=1)
    assert math.isfinite(rc.critical_value) and rc.critical_value < 5
    by = {r.model: r for r in rc.intervals}
    assert by["m0"].best_rank == by["m1"].best_rank
    assert by["m0"].worst_rank == by["m1"].worst_rank
    assert by["m2"].best_rank >= 3  # m0 and m1 are surely better than m2
    t = studentized_t(scores, np.vstack(list(resample_counts(40, 50, np.random.default_rng(2)))))
    assert np.all(t[:, 0, 1] == 0) and np.all(t[:, 0, 2] == 0) and np.all(t[:, 1, 2] == 0)


def skewed(seed: int) -> FloatArray:
    """Four models on 40 tasks; m3's scores have rare one-sided jumps (synthetic)."""
    rng = np.random.default_rng(seed)
    n_tasks = 40
    base = rng.normal(0.5, 0.05, size=n_tasks)
    cols = [base + rng.normal(shift, 0.03, size=n_tasks) for shift in (0.04, 0.02, 0.0)]
    jumps = rng.random(n_tasks) < 0.05
    cols.append(base + np.where(jumps, 0.45, 0.0) - 0.02)
    return np.clip(np.column_stack(cols), 0.0, 1.0)


def own_rule(mean: FloatArray, se: FloatArray, crit: FloatArray) -> list[tuple[int, int]]:
    """Each model's (best, worst) with its own critical value for both counts (a loop)."""
    n_models = len(crit)
    out = []
    for i in range(n_models):
        better = sum(1 for j in range(n_models) if j != i and mean[j, i] - crit[i] * se[j, i] > 0)
        worse = sum(1 for k in range(n_models) if k != i and mean[i, k] - crit[i] * se[i, k] > 0)
        out.append((1 + better, n_models - worse))
    return out


def competitor_rule(mean: FloatArray, se: FloatArray, crit: FloatArray) -> list[tuple[int, int]]:
    """rank.py's marginal counting: surely-better entries counted with their own c_j."""
    better = mean - crit[:, None] * se > 0
    np.fill_diagonal(better, False)
    n_models = len(crit)
    return [
        (1 + int(better[:, i].sum()), n_models - int(better[i, :].sum())) for i in range(n_models)
    ]


def test_marginal_counts_match_a_brute_force_reference() -> None:
    res = matrix_results(skewed(25))
    rc = rank_confidence_studentized(res, simultaneous=False, n_boot=2000, seed=3)
    models, matrix, _ = complete_score_matrix(res)
    mean, se = _pairwise(matrix)
    crit = np.quantile(studentized_draws(matrix, 2000, np.random.default_rng(3)), 0.95, axis=0)
    assert crit.max() - crit.min() > 1.0  # unequal per-model critical values
    assert rc.critical_value == pytest.approx(float(crit.max()), abs=1e-12)
    own = own_rule(mean, se, crit)
    expected = dict(zip(models, own, strict=True))
    for r in rc.intervals:
        assert (r.best_rank, r.worst_rank) == expected[r.model]
        assert r.best_rank <= r.rank <= r.worst_rank
    # rank.py's marginal counting, given the same critical values, gives other intervals here.
    assert own != competitor_rule(mean, se, crit)


def test_own_critical_value_rule_differs_from_rank_py_counting() -> None:
    # A deterministic case: m1 beats m0 by 2.5 standard errors. m0's own c (2.0) orders the pair;
    # m1's c (3.0) does not. rank.py counts m1 among m0's surely-better entries with m1's c.
    mean = np.array([[0.0, -0.25, -0.5], [0.25, 0.0, -0.1], [0.5, 0.1, 0.0]])
    se = np.full((3, 3), 0.1)
    np.fill_diagonal(se, 0.0)
    crit = np.array([2.0, 3.0, 2.0])
    better, worse = rs.marginal_claims(mean, se, crit)
    own = [(1 + int(better[:, i].sum()), 3 - int(worse[i, :].sum())) for i in range(3)]
    assert own == own_rule(mean, se, crit)
    assert own != competitor_rule(mean, se, crit)
    assert own[0] == (3, 3) and competitor_rule(mean, se, crit)[0] == (2, 3)


def small_design(rng: np.random.Generator) -> tuple[FloatArray, FloatArray]:
    """R-small-shaped synthetic data: 5 models, 40 tasks, 1 run; scores and true differences."""
    effects = np.array([0.6, 0.3, 0.0, -0.3, -0.6])
    task = rng.normal(0.0, 1.0, 40)
    inter = rng.normal(0.0, 0.5, (5, 40))
    prob = 1.0 / (1.0 + np.exp(-(effects[:, None] + task[None, :] + inter)))
    scores = (rng.random((5, 40)) < prob).astype(np.float64).T
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    weights = weights / weights.sum()
    sd = math.sqrt(1.0 + 0.25)
    truth = np.array([np.sum(weights / (1 + np.exp(-(e + sd * nodes)))) for e in effects])
    return scores, truth[:, None] - truth[None, :]


def test_seeded_joint_coverage_regression_small_design() -> None:
    rng = np.random.default_rng(20261223)
    off = ~np.eye(5, dtype=bool)
    hits, n_data = 0, 250
    for _ in range(n_data):
        scores, delta = small_design(rng)
        mean, se = _pairwise(scores)
        draws = studentized_draws(scores, 1000, rng)
        c = float(np.quantile(draws.max(axis=1), 0.95))
        hits += bool(np.all(np.abs(mean - delta)[off] <= c * se[off]))
    assert hits / n_data >= 0.92


def test_well_separated_and_identical_models() -> None:
    sep = rank_confidence_studentized(leaderboard((3.0, 0.0, -3.0), n_tasks=150), seed=1)
    assert [r.model for r in sep.intervals] == ["m0", "m1", "m2"]
    assert all(r.best_rank == r.worst_rank == r.rank for r in sep.intervals)
    assert sep.top_set == ("m0",) and all(p.supported_simultaneous for p in sep.adjacent)
    same = rank_confidence_studentized(leaderboard((0.0, 0.0, 0.0, 0.0), n_tasks=40), seed=2)
    assert all(r.best_rank == 1 and r.worst_rank == 4 for r in same.intervals)


def test_shares_rank_py_fields_that_do_not_depend_on_c() -> None:
    res = leaderboard((0.5, 0.2, 0.0, -0.2), n_tasks=50, seed=5)
    stud = rank_confidence_studentized(res, n_boot=500, seed=0)
    ref = rank_confidence(res, n_boot=500, seed=0)
    assert (stud.level, stud.simultaneous, stud.n_tasks, stud.dropped_tasks, stud.n_boot) == (
        ref.level,
        ref.simultaneous,
        ref.n_tasks,
        ref.dropped_tasks,
        ref.n_boot,
    )
    assert [(r.model, r.score, r.rank) for r in stud.intervals] == [
        (r.model, r.score, r.rank) for r in ref.intervals
    ]
    for a, b in zip(stud.adjacent, ref.adjacent, strict=True):
        assert (a.higher, a.lower, a.difference, a.lo, a.hi, a.p_value, a.supported) == (
            b.higher,
            b.lower,
            b.difference,
            b.lo,
            b.hi,
            b.p_value,
            b.supported,
        )


def test_simultaneous_wider_than_marginal_seeded_and_level_monotone() -> None:
    res = leaderboard((0.6, 0.3, 0.0, -0.3, -0.6), n_tasks=80, seed=3)
    sim = rank_confidence_studentized(res, seed=4)
    marg = rank_confidence_studentized(res, simultaneous=False, seed=4)
    assert sim.critical_value >= marg.critical_value
    for s, m in zip(sim.intervals, marg.intervals, strict=True):
        assert s.best_rank <= m.best_rank and s.worst_rank >= m.worst_rank
        assert s.best_rank <= s.rank <= s.worst_rank
    assert rank_confidence_studentized(res, seed=9) == rank_confidence_studentized(res, seed=9)
    narrow = rank_confidence_studentized(res, level=0.5, seed=9)
    wide = rank_confidence_studentized(res, level=0.99, seed=9)
    assert wide.critical_value > narrow.critical_value


@pytest.mark.parametrize("simultaneous", [True, False])
def test_stepdown_only_adds_orderings(simultaneous: bool) -> None:
    res = leaderboard((1.2, 0.9, 0.6, 0.3, 0.0, -0.3, -0.6), n_tasks=70, seed=7)
    one = rank_confidence_studentized(res, simultaneous=simultaneous, n_boot=800, seed=5)
    step = rank_confidence_studentized(
        res, simultaneous=simultaneous, n_boot=800, seed=5, stepdown=True
    )
    assert step.critical_value == one.critical_value
    for a, b in zip(one.intervals, step.intervals, strict=True):
        assert a.model == b.model
        assert a.best_rank <= b.best_rank <= b.rank <= b.worst_rank <= a.worst_rank
    claims_one = sum(p.supported_simultaneous for p in one.adjacent)
    assert sum(p.supported_simultaneous for p in step.adjacent) >= claims_one


GRADED = (3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0)


def test_stepdown_orders_more_pairs_on_a_graded_board() -> None:
    res = leaderboard(GRADED, n_tasks=60, runs=3, seed=0)
    one = rank_confidence_studentized(res, n_boot=1000, seed=6)
    step = rank_confidence_studentized(res, n_boot=1000, seed=6, stepdown=True)
    width_one = sum(r.worst_rank - r.best_rank for r in one.intervals)
    width_step = sum(r.worst_rank - r.best_rank for r in step.intervals)
    assert width_step < width_one


def reference_stepdown(
    res: EvalResults, n_boot: int, seed: int, simultaneous: bool
) -> dict[str, tuple[int, int]]:
    """Step-down over one-sided hypotheses "j is not better than k", by explicit loops.

    A family is a list of open (j, k); each step takes the 0.95 quantile of the largest open
    signed deviation (at least 0) and rejects open (j, k) with d_jk - c se_jk > 0.
    """
    models, scores, _ = complete_score_matrix(res)
    n_tasks, n_models = scores.shape
    mean, se = _pairwise(scores)
    counts = np.vstack(list(resample_counts(n_tasks, n_boot, np.random.default_rng(seed))))
    boot = (counts / n_tasks) @ scores
    signed = np.sign(boot[:, :, None] - boot[:, None, :] - mean[None]) * studentized_t(
        scores, counts
    )
    pairs = [(j, k) for j in range(n_models) for k in range(n_models) if j != k]
    families = [pairs] if simultaneous else [[p for p in pairs if i in p] for i in range(n_models)]
    rejected_in = []
    for family in families:
        open_, rejected = list(family), set()
        while open_:
            top = np.max(np.stack([signed[:, j, k] for j, k in open_]), axis=0)
            c = np.quantile(np.maximum(top, 0.0), 0.95)
            new = {(j, k) for j, k in open_ if mean[j, k] - c * se[j, k] > 0}
            if not new:
                break
            rejected |= new
            open_ = [p for p in open_ if p not in new]
        rejected_in.append(rejected)
    out = {}
    for i, name in enumerate(models):
        rejected = rejected_in[0 if simultaneous else i]
        best = 1 + sum((j, i) in rejected for j in range(n_models))
        worst = n_models - sum((i, k) in rejected for k in range(n_models))
        out[name] = (best, worst)
    return out


@pytest.mark.parametrize("simultaneous", [True, False])
def test_stepdown_matches_a_reference_loop(simultaneous: bool) -> None:
    res = leaderboard(GRADED, n_tasks=60, runs=3, seed=0)
    step = rank_confidence_studentized(
        res, simultaneous=simultaneous, n_boot=1000, seed=6, stepdown=True
    )
    expected = reference_stepdown(res, 1000, 6, simultaneous)
    assert {r.model: (r.best_rank, r.worst_rank) for r in step.intervals} == expected


def test_block_size_does_not_change_the_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(13)
    scores = rng.beta(2.0, 2.0, size=(25, 6))
    wide = studentized_draws(scores, 700, np.random.default_rng(1))
    monkeypatch.setattr(rs, "MAX_BLOCK_ELEMENTS", 1)
    narrow = studentized_draws(scores, 700, np.random.default_rng(1))
    assert narrow.shape == (700, 6)
    assert np.allclose(wide, narrow, rtol=1e-12, atol=1e-12)


def test_family_draws_take_the_one_sided_maximum() -> None:
    rng = np.random.default_rng(14)
    scores = rng.beta(2.0, 2.0, size=(25, 4))
    counts = np.vstack(list(resample_counts(25, 300, np.random.default_rng(9))))
    signed = np.concatenate(list(rs._pieces(rs._setup(scores), counts)))
    assert np.array_equal(signed, -signed.transpose(0, 2, 1))
    assert np.allclose(np.abs(signed), studentized_t(scores, counts), rtol=0, atol=1e-12)
    above = np.zeros((4, 4), dtype=bool)
    below = np.zeros((4, 4), dtype=bool)
    above[0, 2] = True  # "0 is not better than 2", open in 0's family
    below[1, 3] = True  # "3 is not better than 1", open in 1's family
    draws = rs._family_draws(scores, 300, np.random.default_rng(9), above, below)
    assert np.allclose(draws[:, 0], np.maximum(signed[:, 0, 2], 0.0), rtol=0, atol=1e-12)
    assert np.allclose(draws[:, 1], np.maximum(signed[:, 3, 1], 0.0), rtol=0, atol=1e-12)
    assert np.all(draws[:, 2:] == 0) and np.any(draws[:, 0] == 0) and np.any(draws[:, 0] > 0)


def test_errors_and_the_public_name_is_not_rebound() -> None:
    res = leaderboard((0.0, 0.0), n_tasks=10)
    with pytest.raises(ValueError, match="level"):
        rank_confidence_studentized(res, level=1.0)
    with pytest.raises(ValueError, match="n_boot"):
        rank_confidence_studentized(res, n_boot=0)
    one = EvalResults.from_frame(
        pd.DataFrame({"model": ["a", "a"], "task": ["x", "y"], "run": [0, 0], "outcome": [1, 0]})
    )
    with pytest.raises(SchemaError, match="2 models"):
        rank_confidence_studentized(one)
    # e0.py and e2.py import rank_confidence from the top-level package: it stays rank.py's.
    assert evalstats.rank_confidence is fixed.rank_confidence
    assert rs.METHOD == "bootstrap_studentized_max_t"
