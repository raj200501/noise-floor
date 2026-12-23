"""evalstats.plan: exact paired-t power and MDE, tasks needed, budget allocation, simulation."""

import itertools
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import optimize, special, stats
from statsmodels.stats.power import TTestPower

from evalstats import (
    EvalResults,
    PairedDesign,
    design_from_logit,
    design_from_results,
    mde,
    paired_difference,
    plan,
    power_at,
    read_csv,
    tasks_needed,
)
from evalstats.plan import allocate, mde_t, power_t, simulate_power, tasks_needed_t

ROOT = Path(__file__).resolve().parents[1]
DESIGN = PairedDesign(between_task_var=0.05, within_task_var=0.4)
# The synthetic demo fixture (planted effects, not model results).
FIXTURE = ROOT / "fixtures" / "demo" / "synthetic_results.csv"


def fixture_design() -> PairedDesign:
    results = read_csv(FIXTURE)
    return design_from_results(results, "synth-alpha", "synth-beta")


# --- power_t ---------------------------------------------------------------------------------


@pytest.mark.parametrize("two_sided", [True, False])
@pytest.mark.parametrize(("n_tasks", "runs"), [(3, 1), (12, 3), (40, 1), (89, 5)])
def test_power_t_matches_statsmodels_one_sample_t_power(
    n_tasks: int, runs: int, two_sided: bool
) -> None:
    # The paired t test is a one-sample t test on the per-task differences, whose standard
    # deviation is sqrt(between + within / runs).
    sd = math.sqrt(DESIGN.between_task_var + DESIGN.within_task_var / runs)
    alternative = "two-sided" if two_sided else "larger"
    for effect in (0.0, 0.03, 0.1, 0.25):
        expected = TTestPower().power(
            effect_size=effect / sd, nobs=n_tasks, alpha=0.05, alternative=alternative
        )
        got = power_t(effect, DESIGN, n_tasks, runs, two_sided=two_sided)
        assert got == pytest.approx(float(expected), rel=1e-9, abs=1e-12)


def test_power_t_at_zero_effect_is_alpha_and_is_symmetric() -> None:
    for alpha in (0.01, 0.05, 0.2):
        assert power_t(0.0, DESIGN, 15, alpha=alpha) == pytest.approx(alpha, abs=1e-12)
        assert power_t(0.0, DESIGN, 15, alpha=alpha, two_sided=False) == pytest.approx(alpha)
    assert power_t(-0.1, DESIGN, 15) == pytest.approx(power_t(0.1, DESIGN, 15), abs=1e-15)


def test_power_t_never_exceeds_and_approaches_the_normal_power() -> None:
    gaps = []
    for n_tasks in (2, 5, 10, 20, 100, 1000, 10_000, 1_000_000):
        effect = mde(DESIGN, n_tasks)  # the normal approximation's MDE: normal power 0.8
        normal = power_at(effect, DESIGN, n_tasks)
        exact = power_t(effect, DESIGN, n_tasks)
        assert exact <= normal
        gaps.append(normal - exact)
        for two_sided in (True, False):
            for scale in (0.25, 0.5, 1.5, 3.0):
                e = scale * effect
                t_power = power_t(e, DESIGN, n_tasks, two_sided=two_sided)
                assert t_power <= power_at(e, DESIGN, n_tasks, two_sided=two_sided) + 1e-12
    assert gaps == sorted(gaps, reverse=True)  # the gap shrinks as the task count grows
    assert gaps[-1] < 1e-5


def test_power_t_at_the_normal_mde_reproduces_the_audit_values() -> None:
    # STATS-7: power of the paired t test at the effect mde() says has power 0.8. It depends
    # only on the task count, so any design gives the same values.
    expected = {10: 0.704, 20: 0.757, 30: 0.773, 40: 0.780, 89: 0.791}
    for design in (DESIGN, fixture_design(), PairedDesign(0.0, 1.0)):
        for n_tasks, value in expected.items():
            got = power_t(mde(design, n_tasks), design, n_tasks)
            assert got == pytest.approx(value, abs=0.002)


def test_power_t_zero_variance_design_and_validation() -> None:
    zero = PairedDesign(0.0, 0.0)
    assert power_t(0.1, zero, 10) == 1.0
    assert power_t(0.0, zero, 10) == 0.05
    with pytest.raises(ValueError, match="at least 2 tasks"):
        power_t(0.1, DESIGN, 1)
    with pytest.raises(ValueError, match="alpha"):
        power_t(0.1, DESIGN, 10, alpha=1.0)
    with pytest.raises(ValueError, match="finite"):
        power_t(math.nan, DESIGN, 10)
    with pytest.raises(ValueError, match="positive"):
        power_t(0.1, DESIGN, 10, 0)


def test_power_t_far_tail_has_no_nan() -> None:
    # scipy's nct.cdf returns NaN in parts of the far lower tail; the two-sided power must
    # stay finite and increase with the effect.
    values = [power_t(e, DESIGN, 20) for e in np.linspace(0.0, 2.0, 201)]
    assert all(math.isfinite(v) for v in values)
    assert values == sorted(values)
    assert values[-1] == pytest.approx(1.0)


def test_power_t_at_very_large_noncentrality() -> None:
    # A near-zero but positive variance (a cancellation residue) gives a noncentrality far
    # beyond where scipy's nct returns NaN; the power is 1 and one more task is never needed.
    tiny = PairedDesign(1e-30, 0.0)
    for two_sided in (True, False):
        assert power_t(0.5, tiny, 20, two_sided=two_sided) == 1.0
        assert tasks_needed_t(0.5, tiny, two_sided=two_sided) == 2
    # With one degree of freedom and a small alpha the critical value is huge, and the power
    # stays finite and increasing through the switch to the large-noncentrality limit.
    for alpha in (1e-8, 1e-4, 0.05):
        for two_sided in (True, False):
            grid = np.geomspace(1e2, 1e14, 121)
            values = [plan._power_ncp(x, 1, alpha, two_sided) for x in grid]
            assert all(math.isfinite(v) for v in values)
            assert all(b >= a - 1e-8 for a, b in itertools.pairwise(values))
    # A one-sided alpha of 0.5 or more has a critical value at or below zero.
    assert plan._power_ncp(1e5, 10, 0.7, False) == 1.0
    assert plan._power_ncp(1e3, 10, 0.7, False) == pytest.approx(1.0)
    # The limit agrees with the noncentral t at the switch.
    for df in (1, 2, 5, 19, 1000):
        for alpha in (1e-8, 1e-4, 0.05):
            for two_sided in (True, False):
                below = plan._power_ncp(plan._LARGE_NCP * (1 - 1e-12), df, alpha, two_sided)
                above = plan._power_ncp(plan._LARGE_NCP * (1 + 1e-12), df, alpha, two_sided)
                assert above == pytest.approx(below, abs=1e-7)
    # With one degree of freedom S = |Z|, so the limit gives the MDE in closed form.
    unit = PairedDesign(0.0, 1.0)
    crit = float(stats.t.isf(0.5e-8, 1))
    expected = crit * float(stats.norm.isf(0.1))  # P(|Z| < ncp / crit) = 0.8
    assert mde_t(unit, 2, alpha=1e-8) * math.sqrt(2) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("two_sided", [True, False])
def test_monte_carlo_paired_t_tests_agree_with_power_t(two_sided: bool) -> None:
    # Per-task true differences ~ N(effect, between); each of 3 runs per model adds noise with
    # variance within / 2, so a task's difference of means has variance between + within / 3.
    rng = np.random.default_rng(20261223)
    n_tasks, runs, reps = 12, 3, 20_000
    effect = mde_t(DESIGN, n_tasks, runs, two_sided=two_sided)  # exact power 0.8
    noise_sd = math.sqrt(DESIGN.within_task_var / 2)
    for true_effect, target in ((effect, 0.8), (0.0, 0.05)):
        delta = rng.normal(true_effect, math.sqrt(DESIGN.between_task_var), (reps, n_tasks))
        run_a = rng.normal(0.0, noise_sd, (reps, n_tasks, runs)).mean(axis=2)
        run_b = rng.normal(0.0, noise_sd, (reps, n_tasks, runs)).mean(axis=2)
        diffs = delta + run_a - run_b
        t_stat = diffs.mean(axis=1) / (diffs.std(axis=1, ddof=1) / math.sqrt(n_tasks))
        if two_sided:
            p_value = 2 * stats.t.sf(np.abs(t_stat), df=n_tasks - 1)
        else:
            p_value = stats.t.sf(t_stat, df=n_tasks - 1)
        share = float(np.mean(p_value < 0.05))
        exact = power_t(true_effect, DESIGN, n_tasks, runs, two_sided=two_sided)
        assert exact == pytest.approx(target, abs=1e-9)
        mcse = math.sqrt(exact * (1 - exact) / reps)
        assert abs(share - exact) < 3 * mcse
    # The normal approximation is visibly off at this task count: its power at the same
    # effect is more than 10 Monte Carlo standard errors above the simulated share.
    normal = power_at(effect, DESIGN, n_tasks, runs, two_sided=two_sided)
    assert normal - 0.8 > 10 * math.sqrt(0.8 * 0.2 / reps)


# --- mde_t and tasks_needed_t ----------------------------------------------------------------


@pytest.mark.parametrize("two_sided", [True, False])
@pytest.mark.parametrize(("alpha", "power"), [(0.05, 0.8), (0.01, 0.9), (0.1, 0.5), (0.05, 0.06)])
def test_mde_t_inverts_power_t(alpha: float, power: float, two_sided: bool) -> None:
    for n_tasks, runs in ((2, 1), (7, 2), (40, 3), (500, 1)):
        effect = mde_t(DESIGN, n_tasks, runs, alpha=alpha, power=power, two_sided=two_sided)
        got = power_t(effect, DESIGN, n_tasks, runs, alpha=alpha, two_sided=two_sided)
        assert got == pytest.approx(power, abs=1e-9)


def test_mde_t_versus_the_normal_mde() -> None:
    ratios = []
    for n_tasks in (2, 5, 10, 20, 40, 89, 200, 1000):
        exact, normal = mde_t(DESIGN, n_tasks, 3), mde(DESIGN, n_tasks, 3)
        assert exact > normal  # at least the normal MDE at small task counts
        ratios.append(exact / normal)
    assert ratios == sorted(ratios, reverse=True)
    # STATS-7: the exact MDE is about 5.4% larger at 20 tasks and 1.1% larger at 89.
    assert ratios[3] == pytest.approx(1.054, abs=0.002)
    assert ratios[5] == pytest.approx(1.011, abs=0.002)
    # At large task counts the two agree within a tolerance (mde() drops the far tail, so
    # the exact value can sit a hair below it there).
    for two_sided in (True, False):
        big = 10**7
        exact = mde_t(DESIGN, big, two_sided=two_sided)
        assert exact == pytest.approx(mde(DESIGN, big, two_sided=two_sided), rel=1e-5)


def test_mde_t_zero_variance_design() -> None:
    assert mde_t(PairedDesign(0.0, 0.0), 10) == 0.0


def test_tasks_needed_t_inverts_power_t_and_mde_t() -> None:
    for effect, runs in ((0.05, 3), (0.2, 1), (0.5, 1), (0.02, 5)):
        n = tasks_needed_t(effect, DESIGN, runs)
        assert power_t(effect, DESIGN, n, runs) >= 0.8
        assert n == 2 or power_t(effect, DESIGN, n - 1, runs) < 0.8
        assert mde_t(DESIGN, n, runs) <= effect
        assert n == 2 or effect < mde_t(DESIGN, n - 1, runs)
        assert n >= tasks_needed(effect, DESIGN, runs) - 1
    # At a small task count the normal approximation asks for too few tasks.
    assert tasks_needed_t(0.5, DESIGN) > tasks_needed(0.5, DESIGN)
    assert tasks_needed_t(0.1, PairedDesign(0.0, 0.0)) == 2
    with pytest.raises(ValueError, match="positive"):
        tasks_needed_t(0.0, DESIGN)
    with pytest.raises(ValueError, match="power"):
        tasks_needed_t(0.1, DESIGN, power=0.01)


# --- brentq bracket --------------------------------------------------------------------------


def test_bracket_edge_cases_raise_clear_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    # No positive effect has power at or below alpha: the test rejects with probability alpha
    # at zero effect, so the bracket's lower end would not be below the target.
    for bad_power in (0.05, 0.01, 0.0, 1.0):
        with pytest.raises(ValueError, match=r"power must be in \(alpha, 1\)"):
            mde_t(DESIGN, 20, power=bad_power)
    with pytest.raises(ValueError, match="alpha must be in"):
        mde_t(DESIGN, 20, alpha=0.0)
    with pytest.raises(ValueError, match="at least 2 tasks"):
        mde_t(DESIGN, 1)

    # A power curve that never reaches the target: no upper end for the bracket.
    monkeypatch.setattr(plan, "_power_ncp", lambda ncp, df, alpha, two_sided: 0.5)
    with pytest.raises(ValueError, match=r"no bracket for brentq: power 0\.8 not reached"):
        mde_t(DESIGN, 20)
    # Power at zero effect at or above the target: no lower end.
    monkeypatch.setattr(plan, "_power_ncp", lambda ncp, df, alpha, two_sided: 0.9)
    with pytest.raises(ValueError, match="no bracket for brentq: power at zero effect"):
        mde_t(DESIGN, 20)
    # A non-finite power from the distribution functions stops the search with its location.
    monkeypatch.setattr(plan, "_power_ncp", lambda ncp, df, alpha, two_sided: math.nan)
    with pytest.raises(ValueError, match="not finite"):
        mde_t(DESIGN, 20)
    with pytest.raises(ValueError, match="not finite"):
        tasks_needed_t(0.1, DESIGN)


def test_ncp_lower_bound_is_below_every_t_test() -> None:
    # allocate() skips plans whose MDE at this bound already exceeds the best exact MDE.
    for alpha, power in ((0.05, 0.8), (0.01, 0.95), (0.2, 0.3), (0.05, 0.051)):
        for two_sided in (True, False):
            bound = plan._ncp_lower_bound(alpha, power, two_sided)
            for df in (1, 2, 5, 19, 100, 10**4, 10**8):
                assert plan._ncp_for_power(df, alpha, power, two_sided) >= bound


# --- allocate --------------------------------------------------------------------------------


def brute_force_mde(
    design: PairedDesign,
    budget: float,
    cost_per_run: float,
    cost_per_task: float,
    models: int,
    min_tasks: int,
    max_tasks: int | None,
    max_runs: int,
    ncp: np.ndarray,
) -> float:
    """Smallest exact MDE over every whole (tasks, runs) pair within the budget and caps."""
    tasks = np.arange(len(ncp), dtype=np.float64)[:, None]
    runs = np.arange(1, max_runs + 1, dtype=np.float64)[None, :]
    unit = cost_per_task + models * runs * cost_per_run
    ok = (tasks >= min_tasks) & (tasks * unit <= budget)
    if max_tasks is not None:
        ok &= tasks <= max_tasks
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.sqrt((design.between_task_var + design.within_task_var / runs) / tasks)
    mdes = np.where(ok, ncp[:, None] * se, np.inf)
    return float(mdes.min())


@pytest.fixture(scope="module")
def ncp_table() -> np.ndarray:
    """Noncentrality for power 0.8 at two-sided 0.05 by task count (index), up to 400."""
    unit = PairedDesign(0.0, 1.0)
    table = np.full(401, np.nan)
    for n_tasks in range(2, 401):
        table[n_tasks] = mde_t(unit, n_tasks) * math.sqrt(n_tasks)
    return table


@pytest.mark.property
@settings(max_examples=60, deadline=None)
@given(
    between=st.one_of(st.just(0.0), st.floats(1e-4, 0.1)),
    within=st.one_of(st.just(0.0), st.floats(1e-3, 0.5)),
    budget=st.floats(100.0, 2000.0),
    cost_per_run=st.floats(2.5, 10.0),
    cost_per_task=st.one_of(st.just(0.0), st.floats(0.0, 100.0)),
    models=st.integers(2, 3),
    min_tasks=st.sampled_from([2, 5, 20]),
    max_tasks=st.one_of(st.none(), st.integers(20, 120)),
    max_runs=st.integers(1, 30),
)
def test_allocate_equals_a_brute_force_search(
    ncp_table: np.ndarray,
    between: float,
    within: float,
    budget: float,
    cost_per_run: float,
    cost_per_task: float,
    models: int,
    min_tasks: int,
    max_tasks: int | None,
    max_runs: int,
) -> None:
    design = PairedDesign(between, within)
    # Every task count fits the table: a task costs at least 5, so 2000 buys at most 400.
    best = brute_force_mde(
        design,
        budget,
        cost_per_run,
        cost_per_task,
        models,
        min_tasks,
        max_tasks,
        max_runs,
        ncp_table,
    )

    def run() -> plan.Allocation:
        return allocate(
            design,
            budget,
            cost_per_run=cost_per_run,
            cost_per_task=cost_per_task,
            models=models,
            min_tasks=min_tasks,
            max_tasks=max_tasks,
            max_runs=max_runs,
        )

    if not math.isfinite(best):
        with pytest.raises(ValueError, match="min_tasks"):
            run()
        return
    got = run()
    assert got.mde_t == pytest.approx(best, rel=1e-12, abs=1e-15)
    assert got.cost <= budget
    assert got.cost == got.tasks * (cost_per_task + models * got.runs * cost_per_run)
    assert min_tasks <= got.tasks and (max_tasks is None or got.tasks <= max_tasks)
    assert 1 <= got.runs <= max_runs


def test_allocate_reproduces_the_audit_plans_on_the_synthetic_fixture() -> None:
    design = fixture_design()
    # No per-task cost: one run per task on as many tasks as the budget buys.
    free = allocate(design, 6000.0)
    assert (free.tasks, free.runs, free.cost) == (3000, 1, 6000.0)
    assert free.k_star is None
    assert free.mde_normal == pytest.approx(0.03045, abs=2e-5)  # the audit's 0.030 (0.0305)
    # Per-task cost 5: 400 tasks x 5 runs, near the continuous optimum k* = 5.55.
    five = allocate(design, 6000.0, cost_per_task=5.0)
    assert (five.tasks, five.runs, five.cost) == (400, 5, 6000.0)
    assert five.k_star == pytest.approx(5.55, abs=0.005)
    assert five.mde_normal == pytest.approx(0.0425, abs=5e-5)
    # Per-task cost 50 (k* = 17.6): the normal-approximation objective picks 68 x 19, as the
    # audit found; allocate minimizes the exact MDE, which is at least as small at its plan.
    fifty = allocate(design, 6000.0, cost_per_task=50.0)
    assert fifty.k_star == pytest.approx(17.56, abs=0.005)
    candidates = [(mde(design, 6000 // (50 + 2 * k), k), k) for k in range(1, 51)]
    normal_best, normal_runs = min(candidates)
    assert (6000 // (50 + 2 * normal_runs), normal_runs) == (68, 19)
    assert normal_best == pytest.approx(0.0711, abs=5e-5)
    assert fifty.mde_t <= mde_t(design, 68, 19)
    assert fifty.cost <= 6000.0


def test_allocate_normal_path_equals_the_power_module() -> None:
    design = fixture_design()
    for cost_per_task, alpha in ((0.0, 0.05), (5.0, 0.05), (50.0, 0.01)):
        got = allocate(design, 6000.0, cost_per_task=cost_per_task, alpha=alpha)
        assert got.mde_normal == mde(design, got.tasks, got.runs, alpha=alpha)
        assert got.mde_t == mde_t(design, got.tasks, got.runs, alpha=alpha)
        assert got.power_t == power_t(got.mde_normal, design, got.tasks, got.runs, alpha=alpha)
        assert power_at(got.mde_normal, design, got.tasks, got.runs, alpha=alpha) >= 0.8
        assert got.power_t < 0.8  # the normal approximation is optimistic


def variance_times_cost(
    k: float, between: float, within: float, cost_per_task: float, cost_per_run: float, models: int
) -> float:
    """Budget times the variance at k runs: (between + within / k) * (cost of one task)."""
    return (between + within / k) * (cost_per_task + models * k * cost_per_run)


def test_allocate_k_star_matches_a_numerical_minimum() -> None:
    for between, within, cost_per_task, cost_per_run, models in (
        (0.0266, 0.3278, 5.0, 1.0, 2),
        (0.01, 0.5, 50.0, 2.0, 3),
        (0.2, 0.05, 1.0, 1.0, 2),
    ):
        design = PairedDesign(between, within)
        res = optimize.minimize_scalar(
            variance_times_cost,
            bounds=(1e-6, 1e6),
            args=(between, within, cost_per_task, cost_per_run, models),
            method="bounded",
            options={"xatol": 1e-10},
        )
        got = allocate(
            design,
            1e5,
            cost_per_run=cost_per_run,
            cost_per_task=cost_per_task,
            models=models,
            max_runs=5,
        )
        assert got.k_star == pytest.approx(float(res.x), rel=1e-5)


def test_allocate_respects_the_budget_and_the_caps() -> None:
    design = fixture_design()
    # A task cap that binds: more runs are free in tasks until the budget binds.
    capped = allocate(design, 6000.0, max_tasks=500)
    assert (capped.tasks, capped.runs, capped.cost) == (500, 6, 6000.0)
    # No between-task variance: k* is infinite; max_runs and min_tasks bound the plan.
    flat = PairedDesign(0.0, 0.33)
    got = allocate(flat, 6000.0, cost_per_task=50.0, max_runs=50)
    assert got.k_star is None
    assert got.runs == 50 and got.tasks == 40 and got.cost == 6000.0
    deep = allocate(flat, 6000.0, cost_per_task=50.0, max_runs=10_000)
    assert deep.tasks >= 20 and deep.cost <= 6000.0 and deep.runs > 50
    assert deep.mde_t <= got.mde_t
    # With min_tasks at its floor, the t test's need for degrees of freedom still keeps tasks.
    at_floor = allocate(flat, 6000.0, cost_per_task=50.0, max_runs=10_000, min_tasks=2)
    assert at_floor.tasks > 2 and at_floor.mde_t <= deep.mde_t
    # No within-task variance: extra runs add no precision, so one run on the most tasks.
    no_within = allocate(PairedDesign(0.03, 0.0), 6000.0, cost_per_task=5.0)
    assert (no_within.tasks, no_within.runs) == (857, 1)
    # Costs that are not exact in binary floating point still stay within the budget, and the
    # plan still buys the most tasks it can.
    for budget, run_cost, task_cost in ((0.3, 0.005, 0.0), (3.0, 0.01, 0.07), (99.9, 0.1, 1.3)):
        got = allocate(design, budget, cost_per_run=run_cost, cost_per_task=task_cost)
        assert got.cost <= budget
        unit = task_cost + 2 * got.runs * run_cost
        assert got.cost == got.tasks * unit
        assert (got.tasks + 1) * unit > budget  # the most tasks the budget buys at these runs
    # 1.38 / 0.01 rounds to 138, but 138 tasks at 0.01 cost 1.3800000000000001; 1.16 / 0.01
    # rounds below 116, though 116 tasks cost exactly 1.16.
    assert allocate(design, 1.38, cost_per_run=0.005).tasks == 137
    assert allocate(design, 1.16, cost_per_run=0.005).tasks == 116


def test_allocate_handles_costs_that_overflow() -> None:
    # A budget that buys more tasks than a float can count: a clear error, or the task cap.
    with pytest.raises(ValueError, match="set max_tasks"):
        allocate(DESIGN, 1e300, cost_per_run=1e-300)
    got = allocate(DESIGN, 1e300, cost_per_run=1e-300, max_tasks=100)
    assert (got.tasks, got.runs) == (100, 50)
    assert got.cost <= 1e300


def test_allocate_validates_its_inputs() -> None:
    with pytest.raises(ValueError, match="min_tasks 20"):
        allocate(DESIGN, 39.0)  # 19 tasks at one run per model
    assert allocate(DESIGN, 40.0).tasks == 20
    with pytest.raises(ValueError, match="max_tasks 10 is below min_tasks 20"):
        allocate(DESIGN, 6000.0, max_tasks=10)
    with pytest.raises(ValueError, match="budget"):
        allocate(DESIGN, 0.0)
    with pytest.raises(ValueError, match="cost_per_run"):
        allocate(DESIGN, 100.0, cost_per_run=0.0)
    with pytest.raises(ValueError, match="cost_per_task"):
        allocate(DESIGN, 100.0, cost_per_task=-1.0)
    with pytest.raises(ValueError, match="models"):
        allocate(DESIGN, 100.0, models=1)
    with pytest.raises(ValueError, match="min_tasks"):
        allocate(DESIGN, 100.0, min_tasks=1)
    with pytest.raises(ValueError, match="max_runs"):
        allocate(DESIGN, 100.0, max_runs=0)
    with pytest.raises(ValueError, match="lower max_runs"):
        allocate(DESIGN, 1e9, max_runs=10**7)
    # A large cap is fine when the budget cannot use it.
    assert allocate(DESIGN, 100.0, max_runs=10**7).runs <= 2
    with pytest.raises(ValueError, match="power"):
        allocate(DESIGN, 100.0, power=0.04)


# --- simulate_power --------------------------------------------------------------------------


def test_simulate_power_is_reproducible_and_reports_its_error() -> None:
    args = (0.4, 0.0, 1.0, 0.3, 30)
    first = simulate_power(*args, runs_per_task=3, reps=400, seed=5)
    assert first == simulate_power(*args, runs_per_task=3, reps=400, seed=5)
    assert first != simulate_power(*args, runs_per_task=3, reps=400, seed=6)
    assert first.reps == 400
    assert first.mcse == pytest.approx(math.sqrt(first.power * (1 - first.power) / 400))
    # The default seed is fixed, so repeated calls agree.
    assert simulate_power(*args, reps=200) == simulate_power(*args, reps=200)


def test_simulate_power_effect_is_the_expected_score_difference() -> None:
    rng = np.random.default_rng(1)
    n = 400_000
    u = rng.normal(0.0, math.sqrt(1.5), n)
    pa = special.expit(0.3 + u + rng.normal(0.0, math.sqrt(0.4), n))
    pb = special.expit(-0.2 + u + rng.normal(0.0, math.sqrt(0.4), n))
    got = simulate_power(0.3, -0.2, 1.5, 0.4, 10, reps=10)
    assert got.effect == pytest.approx(float(np.mean(pa - pb)), abs=0.002)
    assert simulate_power(0.0, 0.0, 1.0, 0.5, 10, reps=10).effect == pytest.approx(0.0, abs=1e-12)


def test_simulate_power_applies_the_paired_difference_decision() -> None:
    rng = np.random.default_rng(11)
    n_tasks, runs, alpha = 8, 2, 0.1
    counts_a, counts_b = plan._draw_counts(rng, 0.3, 0.0, 1.0, 0.4, shape=(60, n_tasks), runs=runs)
    crit = float(stats.t.ppf(0.5 + (1 - alpha) / 2, df=n_tasks - 1))
    decisions = plan._rejects(counts_a / runs - counts_b / runs, crit)
    assert 0 < decisions.sum() < len(decisions)  # both outcomes occur in this sample
    for rep in range(len(decisions)):
        rows = []
        for model, counts in (("a", counts_a[rep]), ("b", counts_b[rep])):
            for task in range(n_tasks):
                for run in range(runs):
                    rows.append((model, f"t{task}", run, float(run < counts[task])))
        frame = pd.DataFrame(rows, columns=["model", "task", "run", "outcome"])
        cmp = paired_difference(EvalResults.from_frame(frame), "a", "b", level=1 - alpha)
        assert cmp.supported == bool(decisions[rep])


def test_simulate_power_agrees_with_power_t_for_near_normal_differences() -> None:
    # Five runs per model on 40 tasks with success rates away from 0 and 1: the per-task
    # differences are close to normal, so the noncentral t is a close approximation.
    eta_a, eta_b, task_var, model_task_var = 0.35, 0.0, 0.5, 0.2
    design = design_from_logit(eta_a, eta_b, task_var, model_task_var)
    sim = simulate_power(
        eta_a, eta_b, task_var, model_task_var, 40, runs_per_task=5, reps=4000, seed=2
    )
    exact = power_t(sim.effect, design, 40, 5)
    assert 0.3 < exact < 0.9
    assert abs(sim.power - exact) < 3 * sim.mcse + 0.01
    # Size: with equal models the test rejects about alpha of the time.
    null = simulate_power(
        0.0, 0.0, task_var, model_task_var, 40, runs_per_task=5, reps=4000, seed=3
    )
    assert abs(null.power - 0.05) < 3 * math.sqrt(0.05 * 0.95 / 4000) + 0.01


def test_simulate_power_validates_its_inputs() -> None:
    with pytest.raises(ValueError, match="at least 2 tasks"):
        simulate_power(0.0, 0.0, 1.0, 0.1, 1)
    with pytest.raises(ValueError, match="runs_per_task"):
        simulate_power(0.0, 0.0, 1.0, 0.1, 10, runs_per_task=0)
    with pytest.raises(ValueError, match="reps"):
        simulate_power(0.0, 0.0, 1.0, 0.1, 10, reps=0)
    with pytest.raises(ValueError, match="non-negative"):
        simulate_power(0.0, 0.0, -1.0, 0.1, 10)
    with pytest.raises(ValueError, match="non-negative"):
        simulate_power(0.0, 0.0, 1.0, math.inf, 10)
    with pytest.raises(ValueError, match="finite"):
        simulate_power(math.nan, 0.0, 1.0, 0.1, 10)
    with pytest.raises(ValueError, match="alpha"):
        simulate_power(0.0, 0.0, 1.0, 0.1, 10, alpha=1.5)


def test_simulate_power_chunks_large_designs() -> None:
    # More cells than one chunk holds: the reps are drawn in several chunks.
    got = simulate_power(0.2, 0.0, 0.5, 0.1, 30_000, reps=40, seed=0)
    assert got.reps == 40 and 0.0 <= got.power <= 1.0


# --- the example -----------------------------------------------------------------------------


def test_the_plan_example_runs() -> None:
    example = ROOT / "docs" / "examples" / "08_plan_budget.py"
    res = subprocess.run(
        [sys.executable, str(example)],
        cwd=example.parent,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "Synthetic data" in res.stdout
    assert "tasks x" in res.stdout and "paired t" in res.stdout
