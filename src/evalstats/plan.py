"""Run budgets and exact paired-t power for comparing two models on the same tasks.

:func:`evalstats.compare.paired_difference` decides with a paired t test on the per-task
differences, on ``T - 1`` degrees of freedom for ``T`` shared tasks. The functions here give
the power and the minimum detectable effect (MDE) of that test from the noncentral t
distribution with ``T - 1`` degrees of freedom and noncentrality ``effect / se``, where ``se``
is :meth:`evalstats.power.PairedDesign.se` (the variance model of :mod:`evalstats.power`).

Which functions use which distribution:

- :func:`power_t`, :func:`mde_t`, :func:`tasks_needed_t`, and :func:`allocate` use the
  noncentral t. It is exact when the per-task differences are normal and an approximation for
  binary outcomes; :func:`simulate_power` estimates the power for binary runs by simulation.
- :func:`evalstats.power.mde`, :func:`evalstats.power.power_at`, and
  :func:`evalstats.power.tasks_needed` use the normal approximation, and their defaults stay as
  they are: the MDE rows of prereg 0004 (E1's RQ2) are defined with them. The normal
  approximation is optimistic at small task counts (at its MDE the paired t test has less than
  the target power), and the two agree as the number of tasks grows.

:func:`allocate` splits a budget between tasks and runs per task and reports both MDEs. These
functions are exploratory additions to the library; no preregistered analysis uses them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import optimize, special, stats

from evalstats.power import PairedDesign, mde, tasks_needed

__all__ = [
    "Allocation",
    "SimulatedPower",
    "allocate",
    "mde_t",
    "power_t",
    "simulate_power",
    "tasks_needed_t",
]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

MAX_RUNS_SEARCHED = 1_000_000  # run counts allocate() examines at most
_DOUBLINGS = 64  # doublings of the bracket's upper end before giving up
_LARGE_NCP = 1e4  # noncentrality above which power uses the t distribution's limit
_SIM_CELLS = 1_000_000  # simulated (comparison, task) cells held in memory at once
_NODES = 48  # Gauss-Hermite nodes for the expected score difference of the logit model


@dataclass(frozen=True)
class Allocation:
    """A split of a budget into tasks and runs per task, and what the comparison can detect.

    Each compared model runs ``runs`` times on each of ``tasks`` tasks, for a total cost of
    ``cost``. ``mde_t`` is the paired t test's MDE (:func:`mde_t`), which :func:`allocate`
    minimizes. ``mde_normal`` is the normal approximation's MDE (:func:`evalstats.power.mde`),
    and ``power_t`` is the paired t test's power at ``mde_normal`` (:func:`power_t`), which is
    below the target power where the normal approximation is optimistic. ``k_star`` is the
    continuous optimum of runs per task for the normal approximation,
    ``sqrt(within * cost_per_task / (models * between * cost_per_run))``, ignoring whole numbers
    and caps; it is ``None`` unless the between-task variance, the within-task variance, and
    the per-task cost are all positive.
    """

    tasks: int
    runs: int
    cost: float
    mde_normal: float
    mde_t: float
    power_t: float
    k_star: float | None


@dataclass(frozen=True)
class SimulatedPower:
    """Power of the paired comparison estimated by simulation, with its Monte Carlo error.

    ``power`` is the share of ``reps`` simulated comparisons in which the test rejected no
    difference, ``mcse`` its Monte Carlo standard error ``sqrt(power * (1 - power) / reps)``,
    and ``effect`` the true score difference of the simulated model (the expected difference in
    success rate over the population of tasks).
    """

    power: float
    mcse: float
    reps: int
    effect: float


def _check_alpha(alpha: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")


def _check_power(power: float, alpha: float) -> None:
    _check_alpha(alpha)
    if not alpha < power < 1:
        raise ValueError(
            f"power must be in (alpha, 1), got {power} with alpha {alpha}: at zero effect the "
            "test already rejects with probability alpha"
        )


def _check_tasks(n_tasks: int) -> None:
    if n_tasks < 2:
        raise ValueError(f"the paired t test needs at least 2 tasks, got {n_tasks}")


def _power_ncp(ncp: float, df: float, alpha: float, two_sided: bool) -> float:
    """Power of the t test on ``df`` degrees of freedom at noncentrality ``ncp``.

    The t statistic is ``(Z + ncp) / S`` with ``S = sqrt(chi2_df / df)``. Above a noncentrality
    of ``_LARGE_NCP`` the power is its limit ``P(S < ncp / crit)``, a chi-square probability:
    at the switch it agrees with scipy's noncentral t to 1e-8, and beyond it scipy's
    noncentral t loses accuracy (with one degree of freedom and a small alpha) and, from
    about 1e9, returns NaN.
    """
    lam = abs(ncp)
    crit = float(stats.t.isf(alpha / 2 if two_sided else alpha, df))
    if lam > _LARGE_NCP:
        if crit <= 0:  # one-sided alpha of 0.5 or more
            return 1.0
        ratio = lam / crit
        return float(stats.chi2.cdf(df * ratio * ratio, df))
    upper = float(stats.nct.sf(crit, df, lam))
    if not two_sided:
        return upper
    # The lower tail P(t < -crit) at noncentrality lam equals P(t > crit) at -lam. scipy's
    # nct.cdf returns NaN in parts of that far tail; nct.sf does not.
    return upper + float(stats.nct.sf(crit, df, -lam))


def _ncp_lower_bound(alpha: float, power: float, two_sided: bool) -> float:
    """A lower bound on the noncentrality any t test needs for this level and power.

    At equal noncentrality the t test is never more powerful than the z test, and the z test's
    two-sided power is at most ``Phi(ncp - z) + alpha / 2``.
    """
    if two_sided:
        return float(stats.norm.isf(alpha / 2) + stats.norm.ppf(power - alpha / 2))
    return float(stats.norm.isf(alpha) + stats.norm.ppf(power))


def _ncp_for_power(df: float, alpha: float, power: float, two_sided: bool) -> float:
    """Noncentrality at which the t test on ``df`` degrees of freedom has power ``power``.

    Brent's method on a bracket that is checked first: the power at the lower end (zero) must
    be below the target, and the upper end doubles from the normal approximation's value until
    the power reaches the target. Either failure raises a ValueError that says which end.
    """
    _check_power(power, alpha)

    def gap(ncp: float) -> float:
        value = _power_ncp(ncp, df, alpha, two_sided) - power
        if not math.isfinite(value):
            raise ValueError(f"t power is not finite at noncentrality {ncp} on {df} df")
        return value

    at_zero = gap(0.0)
    if at_zero >= 0:
        raise ValueError(
            f"no bracket for brentq: power at zero effect is {at_zero + power:.6g}, not below "
            f"the target {power}"
        )
    lo = 0.0
    hi = max(1.0, float(stats.norm.isf(alpha / 2 if two_sided else alpha) + stats.norm.ppf(power)))
    for _ in range(_DOUBLINGS):
        if gap(hi) >= 0:
            return float(optimize.brentq(gap, lo, hi, xtol=1e-12))
        lo, hi = hi, 2 * hi
    raise ValueError(
        f"no bracket for brentq: power {power} not reached at noncentrality {lo:g} on {df} df"
    )


def power_t(
    effect: float,
    design: PairedDesign,
    n_tasks: int,
    runs_per_task: int = 1,
    *,
    alpha: float = 0.05,
    two_sided: bool = True,
) -> float:
    """Power of the paired t test when the true score difference is ``effect``.

    The t statistic on ``n_tasks`` per-task differences has a noncentral t distribution with
    ``n_tasks - 1`` degrees of freedom and noncentrality ``effect / se``, where ``se`` is
    ``design.se(n_tasks, runs_per_task)``. This is exact when the per-task differences are
    normal and an approximation for binary outcomes. One-sided power is in the direction of
    ``effect``. The normal approximation :func:`evalstats.power.power_at` is never below this
    value and approaches it as ``n_tasks`` grows.
    """
    _check_alpha(alpha)
    _check_tasks(n_tasks)
    if not math.isfinite(effect):
        raise ValueError(f"effect must be finite, got {effect}")
    se = design.se(n_tasks, runs_per_task)
    if se == 0.0:
        return 1.0 if effect != 0 else alpha
    return _power_ncp(effect / se, n_tasks - 1, alpha, two_sided)


def mde_t(
    design: PairedDesign,
    n_tasks: int,
    runs_per_task: int = 1,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
) -> float:
    """Smallest true score difference the paired t test detects with the given power.

    Solves ``power_t(effect) = power`` by Brent's method on a checked bracket and raises a
    ValueError when no bracket exists (for example, ``power`` at or below ``alpha``). At small
    task counts the result is larger than the normal approximation
    :func:`evalstats.power.mde`; the two agree as ``n_tasks`` grows.
    """
    _check_tasks(n_tasks)
    se = design.se(n_tasks, runs_per_task)
    return _ncp_for_power(n_tasks - 1, alpha, power, two_sided) * se


def tasks_needed_t(
    effect: float,
    design: PairedDesign,
    runs_per_task: int = 1,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
) -> int:
    """Smallest number of tasks at which the paired t test detects ``effect`` with ``power``.

    An integer search on :func:`power_t`, which increases with the number of tasks; the
    result is at least 2. The normal approximation :func:`evalstats.power.tasks_needed` can
    ask for fewer tasks, most visibly when few are needed.
    """
    if effect <= 0 or not math.isfinite(effect):
        raise ValueError("effect must be positive and finite")
    _check_power(power, alpha)

    def enough(n_tasks: int) -> bool:
        value = power_t(effect, design, n_tasks, runs_per_task, alpha=alpha, two_sided=two_sided)
        if not math.isfinite(value):
            raise ValueError(f"t power is not finite at {n_tasks} tasks")
        return value >= power

    start = tasks_needed(
        effect, design, runs_per_task, alpha=alpha, power=power, two_sided=two_sided
    )
    lo, hi = 1, max(2, start)  # enough(hi) once the loop ends; lo is below the answer
    while not enough(hi):
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if enough(mid):
            hi = mid
        else:
            lo = mid
    return hi


def _check_budget(
    budget: float,
    cost_per_run: float,
    cost_per_task: float,
    *,
    models: int,
    min_tasks: int,
    max_tasks: int | None,
    max_runs: int,
) -> None:
    for name, value in (("budget", budget), ("cost_per_run", cost_per_run)):
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be positive and finite, got {value}")
    if not (math.isfinite(cost_per_task) and cost_per_task >= 0):
        raise ValueError(f"cost_per_task must be non-negative and finite, got {cost_per_task}")
    if models < 2:
        raise ValueError(f"a paired comparison needs models >= 2, got {models}")
    if min_tasks < 2:
        raise ValueError(f"the paired t test needs min_tasks >= 2, got {min_tasks}")
    if max_tasks is not None and max_tasks < min_tasks:
        raise ValueError(f"max_tasks {max_tasks} is below min_tasks {min_tasks}")
    if max_runs < 1:
        raise ValueError(f"max_runs must be at least 1, got {max_runs}")


def allocate(
    design: PairedDesign,
    budget: float,
    *,
    cost_per_run: float = 1.0,
    cost_per_task: float = 0.0,
    models: int = 2,
    min_tasks: int = 20,
    max_tasks: int | None = None,
    max_runs: int = 50,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
) -> Allocation:
    """Split ``budget`` between tasks and runs per task to minimize the paired t test's MDE.

    Cost model: each of ``models`` models runs ``runs`` times on each of ``tasks`` tasks. A run
    costs ``cost_per_run``. A task costs ``cost_per_task`` once, however many models run on it
    (for example, preparing its environment); for a cost paid once per model and task, pass
    ``models`` times that cost. The total ``tasks * (cost_per_task + models * runs *
    cost_per_run)`` stays within ``budget``. ``design`` holds the variances of a comparison of
    two of the models (:func:`evalstats.power.design_from_results` estimates them from a pilot).

    For each number of runs from 1 to ``max_runs``, the plan takes the most tasks the budget
    buys, at most ``max_tasks`` (the size of the task pool, if it is limited), and drops the
    run count if that is fewer than ``min_tasks``. It returns the plan with the smallest
    :func:`mde_t`, and among equal MDEs the cheaper plan, then the one with fewer runs. With no
    per-task cost and no task cap, that is one run per task on as many tasks as the budget
    buys. With no between-task variance and a per-task cost, the normal approximation would
    always add runs (``k_star`` is infinite, reported as ``None``); then ``max_runs``,
    ``min_tasks``, and the t test's need for degrees of freedom bound the plan.
    Raises ValueError if the budget buys fewer than ``min_tasks`` tasks at one run, if it buys
    too many to count (a floating-point overflow) with no ``max_tasks``, or if the search would
    examine more than ``MAX_RUNS_SEARCHED`` run counts.
    """
    _check_power(power, alpha)
    _check_budget(
        budget,
        cost_per_run,
        cost_per_task,
        models=models,
        min_tasks=min_tasks,
        max_tasks=max_tasks,
        max_runs=max_runs,
    )
    # Run counts above `top` cannot buy min_tasks tasks; one more absorbs rounding.
    top = (budget / min_tasks - cost_per_task) / (models * cost_per_run)
    count = min(max_runs, max(1, math.floor(top) + 1)) if math.isfinite(top) else max_runs
    if count > MAX_RUNS_SEARCHED:
        raise ValueError(
            f"allocate examines at most {MAX_RUNS_SEARCHED} run counts and this budget "
            f"affords {count}; lower max_runs"
        )
    runs: IntArray = np.arange(1, count + 1, dtype=np.int64)
    unit = cost_per_task + models * runs * cost_per_run  # cost of one task at each run count
    with np.errstate(over="ignore"):  # an overflow to inf is caught below
        tasks = np.floor(budget / unit)
        # Undo rounding in the quotient so that tasks * unit <= budget < (tasks + 1) * unit.
        tasks = np.where(tasks * unit > budget, tasks - 1, tasks)
        tasks = np.where((tasks + 1) * unit <= budget, tasks + 1, tasks)
    if max_tasks is not None:
        tasks = np.minimum(tasks, float(max_tasks))
    if not math.isfinite(tasks[0]):
        raise ValueError(f"budget {budget:g} buys too many tasks to count; set max_tasks")
    feasible = np.flatnonzero(tasks >= min_tasks)
    if feasible.size == 0:
        raise ValueError(
            f"budget {budget:g} buys {tasks[0]:.0f} tasks at one run per model and task, "
            f"fewer than min_tasks {min_tasks}"
        )
    run_counts, task_counts = runs[feasible], tasks[feasible]
    between, within = design.between_task_var, design.within_task_var
    se = np.sqrt((between + within / run_counts) / task_counts)
    ncps: dict[int, float] = {}

    def plan_at(i: int) -> tuple[float, float, int, int]:
        n_tasks, n_runs = int(task_counts[i]), int(run_counts[i])
        exact = 0.0
        s = design.se(n_tasks, n_runs)
        if s > 0:
            if n_tasks not in ncps:
                ncps[n_tasks] = _ncp_for_power(n_tasks - 1, alpha, power, two_sided)
            exact = ncps[n_tasks] * s
        return exact, n_tasks * (cost_per_task + models * n_runs * cost_per_run), n_runs, n_tasks

    # In order of standard error: a plan whose MDE at the lower-bound noncentrality already
    # exceeds the best exact MDE cannot win, and neither can any plan after it.
    bound = _ncp_lower_bound(alpha, power, two_sided)
    order = np.argsort(se, kind="stable")
    best = plan_at(int(order[0]))
    for i in order[1:]:
        if bound * se[i] > best[0]:
            break
        best = min(best, plan_at(int(i)))
    exact, cost, n_runs, n_tasks = best
    normal = mde(design, n_tasks, n_runs, alpha=alpha, power=power, two_sided=two_sided)
    k_star = None
    if between > 0 and within > 0 and cost_per_task > 0:
        k_star = math.sqrt(within * cost_per_task / (models * between * cost_per_run))
    return Allocation(
        tasks=n_tasks,
        runs=n_runs,
        cost=cost,
        mde_normal=normal,
        mde_t=exact,
        power_t=power_t(normal, design, n_tasks, n_runs, alpha=alpha, two_sided=two_sided),
        k_star=k_star,
    )


def _draw_counts(
    rng: np.random.Generator,
    eta_a: float,
    eta_b: float,
    task_var: float,
    model_task_var: float,
    *,
    shape: tuple[int, int],
    runs: int,
) -> tuple[IntArray, IntArray]:
    """Successes of models a and b in ``runs`` runs on each task, under the logit model."""
    u = rng.normal(0.0, math.sqrt(task_var), size=shape)
    scale = math.sqrt(model_task_var)
    p_a: FloatArray = np.asarray(special.expit(eta_a + u + rng.normal(0.0, scale, size=shape)))
    p_b: FloatArray = np.asarray(special.expit(eta_b + u + rng.normal(0.0, scale, size=shape)))
    count_a: IntArray = rng.binomial(runs, p_a, size=shape).astype(np.int64)
    count_b: IntArray = rng.binomial(runs, p_b, size=shape).astype(np.int64)
    return count_a, count_b


def _rejects(diffs: FloatArray, crit: float) -> BoolArray:
    """Rows of per-task differences whose task-clustered t interval excludes zero.

    This is the decision of :func:`evalstats.compare.paired_difference` with its default
    method: the interval ``mean +- crit * sd / sqrt(T)`` (:func:`evalstats.intervals.t_interval`).
    """
    est = diffs.mean(axis=1)
    se = diffs.std(axis=1, ddof=1) / math.sqrt(diffs.shape[1])
    rejected: BoolArray = (est - crit * se > 0) | (est + crit * se < 0)
    return rejected


def _logit_effect(eta_a: float, eta_b: float, task_var: float, model_task_var: float) -> float:
    """Expected score difference ``E[p_a - p_b]`` of the logit model, by quadrature."""
    x, w = np.polynomial.hermite_e.hermegauss(_NODES)
    scale = math.sqrt(task_var + model_task_var)  # u + v_m is N(0, task_var + model_task_var)
    diff = special.expit(eta_a + scale * x) - special.expit(eta_b + scale * x)
    return float(np.sum(w * diff) / np.sum(w))


def simulate_power(
    eta_a: float,
    eta_b: float,
    task_var: float,
    model_task_var: float,
    n_tasks: int,
    *,
    runs_per_task: int = 1,
    alpha: float = 0.05,
    reps: int = 2000,
    seed: int | None = 0,
) -> SimulatedPower:
    """Power of the paired comparison, by simulating binary runs from a logit model.

    The model is that of :func:`evalstats.power.design_from_logit`: on each task,
    ``p_m = sigmoid(eta_m + u + v_m)`` for models ``a`` and ``b``, with ``u ~ N(0, task_var)``
    and independent ``v_m ~ N(0, model_task_var)``. Each of ``reps`` simulated comparisons
    draws ``n_tasks`` tasks with ``runs_per_task`` binary runs per model and task and applies
    the decision of :func:`evalstats.compare.paired_difference` at level ``1 - alpha``: the
    task-clustered t interval excludes zero (two-sided). :func:`power_t` on
    ``design_from_logit(eta_a, eta_b, task_var, model_task_var)`` at the returned ``effect`` is
    the noncentral-t value for the same design. The default ``seed`` makes calls repeatable.
    """
    _check_alpha(alpha)
    _check_tasks(n_tasks)
    if runs_per_task < 1:
        raise ValueError(f"runs_per_task must be at least 1, got {runs_per_task}")
    if reps < 1:
        raise ValueError(f"reps must be at least 1, got {reps}")
    if not (task_var >= 0 and model_task_var >= 0 and math.isfinite(task_var + model_task_var)):
        raise ValueError("task_var and model_task_var must be non-negative and finite")
    if not (math.isfinite(eta_a) and math.isfinite(eta_b)):
        raise ValueError("eta_a and eta_b must be finite")
    rng = np.random.default_rng(seed)
    crit = float(stats.t.ppf(0.5 + (1 - alpha) / 2, df=n_tasks - 1))  # as t_interval has it
    chunk = max(1, _SIM_CELLS // n_tasks)
    rejected = 0
    for start in range(0, reps, chunk):
        shape = (min(chunk, reps - start), n_tasks)
        a, b = _draw_counts(
            rng, eta_a, eta_b, task_var, model_task_var, shape=shape, runs=runs_per_task
        )
        rejected += int(_rejects(a / runs_per_task - b / runs_per_task, crit).sum())
    share = rejected / reps
    return SimulatedPower(
        power=share,
        mcse=math.sqrt(share * (1 - share) / reps),
        reps=reps,
        effect=_logit_effect(eta_a, eta_b, task_var, model_task_var),
    )
