"""pass@k and pass^k with task-clustered intervals and paired comparisons (exploratory).

For a task with ``n`` runs, ``c`` of them successes, and ``1 <= k <= n``:

- pass@k, the chance that at least one of ``k`` runs succeeds (best-of-k success), is
  estimated by ``1 - C(n - c, k) / C(n, k)``;
- pass^k, the chance that all ``k`` runs succeed (a reliability measure), is estimated by
  ``C(c, k) / C(n, k)``,

where ``C(a, b)`` is the binomial coefficient, 0 when ``b > a``. Each estimate is the
average, over all ``C(n, k)`` ways to choose ``k`` of the task's ``n`` runs, of whether at
least one chosen run (pass@k) or every chosen run (pass^k) succeeded. If the runs are
independent with success probability ``p``, the estimates are therefore unbiased for
``1 - (1 - p)**k`` and ``p**k``. The plug-in values ``1 - (1 - c / n)**k`` and
``(c / n)**k`` are not: for ``k > 1`` and ``0 < p < 1``, Jensen's inequality makes the first
too low and the second too high on average. Both estimates are ratios of integers rounded
once to a float, so at ``k = 1`` they equal ``c / n``, the task's success rate, to the last
bit.

A model's pass@k or pass^k is the mean of its per-task estimates over the tasks with at
least ``k`` runs, every task weighing the same, as in evalstats' benchmark score; tasks with
fewer runs are left out and counted (``n_dropped``). If runs went missing for reasons tied
to success (crashes on hard tasks, say), leaving those tasks out can bias the estimate.
Every run in the results counts, whatever its status: a run recorded as 0 after an
infrastructure error lowers its task's estimates like any failure, so remove such runs
first if they should not count (tasks then left with fewer than ``k`` runs are dropped).

Intervals and comparisons reuse :func:`evalstats.compare.score_interval` and
:func:`evalstats.compare.paired_difference` on a table of the per-task estimates, so no new
interval method is introduced: the default is the task-clustered t interval, and the task
bootstraps and the Wilson-type methods (``cluster_wilson`` for a score, ``mover_wilson``
for a difference) work as documented there. At ``k = 1`` the table is the model's own runs,
so every result equals score_interval's or paired_difference's exactly. For ``k > 1`` it
holds one row per task, because a task's estimate is not a mean of its runs.
``cluster_wilson`` then counts each task once, so the variance it uses is at least
``p (1 - p) / T`` for ``T`` tasks, the largest variance a mean of ``T`` independent values
in [0, 1] with mean ``p`` can have: it is wide by design. ``mover_wilson`` combines two
such intervals.

Status: exploratory (DECISIONS.md D-055); no preregistered analysis uses this module. No E0
coverage cell covers these transforms, so for ``k > 1`` no interval here has a coverage
check (``exploratory`` on the results). Near 0 or 1 the per-task estimates pile up at the
boundary, where the t and bootstrap intervals can be too narrow or have zero width
(``degenerate``), and the t interval can reach past 0 or 1; for ``k > 1`` a
:class:`NearBoundaryWarning` then names the Wilson-type method.
"""

from __future__ import annotations

import math
import operator
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from evalstats.compare import paired_difference, score_interval
from evalstats.intervals import Interval
from evalstats.schema import OUTCOME, EvalResults, SchemaError

__all__ = [
    "BOUNDARY_MARGIN",
    "METRICS",
    "KComparison",
    "KScore",
    "NearBoundaryWarning",
    "TaskEstimates",
    "paired_k",
    "pass_at_k",
    "pass_hat_k",
    "task_estimates",
    "task_pass_at_k",
    "task_pass_hat_k",
]

METRICS = ("pass@k", "pass^k")
BOUNDARY_MARGIN = 0.1  # a k > 1 estimate this close to 0 or 1 gets a NearBoundaryWarning
_ZERO_WIDTH = 1e-12  # an interval this narrow is degenerate (equal values leave float noise)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


class NearBoundaryWarning(UserWarning):
    """A ``k > 1`` estimate lies within ``BOUNDARY_MARGIN`` of 0 or 1.

    There the per-task estimates pile up at the boundary: the t and bootstrap intervals on
    them can be too narrow or have zero width, and the t interval can reach past 0 or 1. The
    warning names the Wilson-type method, which keeps a width floor; no E0 cell checks either
    interval for ``k > 1``.
    """


def task_pass_at_k(n: int, c: int, k: int) -> float:
    """pass@k of one task from ``c`` successes in ``n`` runs: ``1 - C(n - c, k) / C(n, k)``.

    The share of the ``C(n, k)`` sets of ``k`` runs that hold at least one success, from
    integer binomial coefficients rounded once to a float; needs ``1 <= k <= n``.
    """
    _check_counts(n, c, k)
    total = math.comb(n, k)
    return (total - math.comb(n - c, k)) / total


def task_pass_hat_k(n: int, c: int, k: int) -> float:
    """pass^k of one task from ``c`` successes in ``n`` runs: ``C(c, k) / C(n, k)``.

    The share of the ``C(n, k)`` sets of ``k`` runs in which every run succeeded, from
    integer binomial coefficients rounded once to a float; needs ``1 <= k <= n``.
    """
    _check_counts(n, c, k)
    return math.comb(c, k) / math.comb(n, k)


_ESTIMATORS: dict[str, Callable[[int, int, int], float]] = {
    "pass@k": task_pass_at_k,
    "pass^k": task_pass_hat_k,
}


@dataclass(frozen=True, eq=False)
class TaskEstimates:
    """One model's per-task pass@k or pass^k estimates (``metric``).

    ``tasks`` (sorted) are the tasks with at least ``k`` runs; ``values``, ``runs`` and
    ``successes`` hold each one's estimate, run count and success count in the same order.
    ``dropped`` lists the tasks with fewer than ``k`` runs, which get no estimate.
    """

    model: str
    metric: str
    k: int
    tasks: tuple[str, ...]
    values: FloatArray
    runs: IntArray
    successes: IntArray
    dropped: tuple[str, ...]

    @property
    def n_dropped(self) -> int:
        """Number of tasks left out for having fewer than ``k`` runs."""
        return len(self.dropped)


def task_estimates(results: EvalResults, model: str, k: int, *, metric: str) -> TaskEstimates:
    """Per-task pass@k or pass^k estimates of one model (``metric`` is ``pass@k`` or ``pass^k``).

    Outcomes must be 0 or 1 (:class:`evalstats.schema.SchemaError` otherwise). Tasks with
    fewer than ``k`` runs get no estimate and are listed in ``dropped``.
    """
    k = _check_k(k)
    estimator = _estimator(metric)
    rows = _binary_rows(results, model)
    grouped = rows.groupby("task", sort=True)[OUTCOME]
    runs = grouped.size()
    keep = (runs >= k).to_numpy(dtype=bool)
    n = np.asarray(runs.to_numpy(), dtype=np.int64)
    # Sums of 0.0 and 1.0 are exact integers; rint only guards the conversion.
    c = np.rint(grouped.sum().to_numpy(dtype=np.float64)).astype(np.int64)
    names = [str(task) for task in runs.index]
    values = [estimator(int(ni), int(ci), k) for ni, ci in zip(n[keep], c[keep], strict=True)]
    return TaskEstimates(
        model=model,
        metric=metric,
        k=k,
        tasks=tuple(name for name, kept in zip(names, keep, strict=True) if kept),
        values=np.asarray(values, dtype=np.float64),
        runs=n[keep],
        successes=c[keep],
        dropped=tuple(name for name, kept in zip(names, keep, strict=True) if not kept),
    )


@dataclass(frozen=True)
class KScore:
    """A model's pass@k or pass^k (``metric``) with its interval; exploratory for ``k > 1``.

    ``n_tasks`` counts the tasks averaged, those with at least ``k`` runs, and ``n_dropped``
    the tasks left out for having fewer. ``runs_per_task`` is the mean run count of the tasks
    averaged, and ``se`` the standard error of the mean of their per-task estimates.
    """

    model: str
    metric: str
    k: int
    n_tasks: int
    n_dropped: int
    runs_per_task: float
    interval: Interval
    se: float

    @property
    def estimate(self) -> float:
        """The point estimate: the mean of the per-task estimates."""
        return self.interval.estimate

    @property
    def label(self) -> str:
        """The metric with ``k`` filled in, for example ``pass^3``."""
        return f"{self.metric[:-1]}{self.k}"

    @property
    def exploratory(self) -> bool:
        """True for ``k > 1``, where no E0 coverage cell covers the interval.

        At ``k = 1`` the interval is score_interval's on the same runs, so the E0 cells of
        score_interval and their validity warnings apply.
        """
        return self.k > 1

    @property
    def degenerate(self) -> bool:
        """True if the interval has zero width (at most 1e-12): it then shows no uncertainty.

        This happens when every per-task estimate is the same, for example all 1 near the
        ceiling. Do not read such an interval as certainty.
        """
        return self.interval.width <= _ZERO_WIDTH


@dataclass(frozen=True)
class KComparison:
    """Difference in pass@k or pass^k (``metric``), ``model_a - model_b``, paired by task.

    The fields shared with :class:`evalstats.compare.PairedComparison` hold
    paired_difference's result on the per-task estimates of the tasks where both models
    have at least ``k`` runs (``n_tasks``). ``unpaired_tasks_a`` counts the tasks with at
    least ``k`` runs of ``model_a`` but not of ``model_b`` (and ``unpaired_tasks_b`` the
    reverse); ``n_dropped_a`` and ``n_dropped_b`` count each model's tasks with fewer than
    ``k`` runs.
    """

    model_a: str
    model_b: str
    metric: str
    k: int
    n_tasks: int
    score_a: float
    score_b: float
    difference: Interval
    se: float
    t_stat: float
    p_value: float
    unpaired_tasks_a: int
    unpaired_tasks_b: int
    n_dropped_a: int
    n_dropped_b: int

    @property
    def supported(self) -> bool:
        """True if the interval excludes zero (see ``degenerate`` before reading it)."""
        return self.difference.lo > 0 or self.difference.hi < 0

    @property
    def label(self) -> str:
        """The metric with ``k`` filled in, for example ``pass@5``."""
        return f"{self.metric[:-1]}{self.k}"

    @property
    def exploratory(self) -> bool:
        """True for ``k > 1``, where no E0 coverage cell covers the interval.

        At ``k = 1`` the result is paired_difference's on the same runs, so the E0 cells of
        paired_difference and their validity warnings apply.
        """
        return self.k > 1

    @property
    def degenerate(self) -> bool:
        """True if the interval has zero width (at most 1e-12): it then shows no uncertainty.

        This happens when every per-task difference is the same. Do not read such an
        interval, or ``supported`` based on it, as certainty.
        """
        return self.difference.width <= _ZERO_WIDTH


def pass_at_k(
    results: EvalResults,
    model: str,
    k: int,
    *,
    method: str = "cluster_t",
    level: float = 0.95,
    n_boot: int = 10_000,
    seed: int | None = None,
) -> KScore:
    """pass@k of one model: the mean over tasks of ``1 - C(n - c, k) / C(n, k)``.

    The chance that at least one of ``k`` runs succeeds, estimated per task (module notes)
    and averaged over the tasks with at least ``k`` runs, every task weighing the same.
    ``method`` is a :func:`evalstats.compare.score_interval` method (``cluster_t``,
    ``bootstrap``, ``bca`` or ``cluster_wilson``) applied to the per-task estimates;
    ``n_boot`` and ``seed`` go to the bootstraps. Outcomes must be 0 or 1. Exploratory for
    ``k > 1``: no E0 cell covers the interval.
    """
    return _score(results, model, k, "pass@k", method=method, level=level, n_boot=n_boot, seed=seed)


def pass_hat_k(
    results: EvalResults,
    model: str,
    k: int,
    *,
    method: str = "cluster_t",
    level: float = 0.95,
    n_boot: int = 10_000,
    seed: int | None = None,
) -> KScore:
    """pass^k of one model: the mean over tasks of ``C(c, k) / C(n, k)``.

    The chance that all ``k`` runs succeed, estimated per task (module notes) and averaged
    over the tasks with at least ``k`` runs, every task weighing the same. ``method`` is a
    :func:`evalstats.compare.score_interval` method (``cluster_t``, ``bootstrap``, ``bca``
    or ``cluster_wilson``) applied to the per-task estimates; ``n_boot`` and ``seed`` go to
    the bootstraps. Outcomes must be 0 or 1. Exploratory for ``k > 1``: no E0 cell covers
    the interval.
    """
    return _score(results, model, k, "pass^k", method=method, level=level, n_boot=n_boot, seed=seed)


def paired_k(
    results: EvalResults,
    model_a: str,
    model_b: str,
    k: int,
    *,
    metric: str,
    method: str = "cluster_t",
    level: float = 0.95,
    n_boot: int = 10_000,
    seed: int | None = None,
) -> KComparison:
    """Paired difference in pass@k or pass^k (``metric``), ``model_a - model_b``, by task.

    On the tasks where both models have at least ``k`` runs, the per-task value is the
    difference of the two per-task estimates, and :func:`evalstats.compare.paired_difference`
    gives the interval (``cluster_t`` by default, ``bootstrap``, ``bca`` or ``mover_wilson``)
    and the paired t-test; ``n_boot`` and ``seed`` go to the bootstraps. Outcomes must be 0
    or 1. Exploratory for ``k > 1``: no E0 cell covers the interval.
    """
    if model_a == model_b:
        raise ValueError("compare two different models")
    k = _check_k(k)
    est_a = task_estimates(results, model_a, k, metric=metric)
    est_b = task_estimates(results, model_b, k, metric=metric)
    if not set(est_a.tasks) & set(est_b.tasks):
        raise SchemaError(f"{model_a!r} and {model_b!r} share no task with at least {k} runs each")
    table = results if k == 1 else _table([est_a, est_b])
    cmp = paired_difference(
        table, model_a, model_b, method=method, level=level, n_boot=n_boot, seed=seed
    )
    out = KComparison(
        model_a=cmp.model_a,
        model_b=cmp.model_b,
        metric=metric,
        k=k,
        n_tasks=cmp.n_tasks,
        score_a=cmp.score_a,
        score_b=cmp.score_b,
        difference=cmp.difference,
        se=cmp.se,
        t_stat=cmp.t_stat,
        p_value=cmp.p_value,
        unpaired_tasks_a=cmp.unpaired_tasks_a,
        unpaired_tasks_b=cmp.unpaired_tasks_b,
        n_dropped_a=est_a.n_dropped,
        n_dropped_b=est_b.n_dropped,
    )
    if k > 1 and method != "mover_wilson":
        scores = {model_a: out.score_a, model_b: out.score_b}
        _warn_near_boundary(out.label, scores, method, "mover_wilson", stacklevel=3)
    return out


def _score(
    results: EvalResults,
    model: str,
    k: int,
    metric: str,
    *,
    method: str,
    level: float,
    n_boot: int,
    seed: int | None,
) -> KScore:
    k = _check_k(k)
    est = task_estimates(results, model, k, metric=metric)
    if not est.tasks:
        raise SchemaError(
            f"no task of {model!r} has at least {k} runs ({est.n_dropped} tasks have fewer)"
        )
    # At k = 1 a task's estimate is its success rate, so the model's own runs are the table.
    table = results if k == 1 else _table([est])
    res = score_interval(table, model, method=method, level=level, n_boot=n_boot, seed=seed)
    score = KScore(
        model=model,
        metric=metric,
        k=k,
        n_tasks=res.n_tasks,
        n_dropped=est.n_dropped,
        runs_per_task=float(np.mean(est.runs)),
        interval=res.interval,
        se=res.se,
    )
    if k > 1 and method != "cluster_wilson":
        # stacklevel 4: the caller of pass_at_k or pass_hat_k.
        _warn_near_boundary(score.label, {model: score.estimate}, method, "cluster_wilson", 4)
    return score


def _table(estimates: Sequence[TaskEstimates]) -> EvalResults:
    """One row per (model, task) holding the task's estimate, for ``k > 1``."""
    parts = [
        pd.DataFrame({"model": e.model, "task": list(e.tasks), "run": "0", OUTCOME: e.values})
        for e in estimates
    ]
    return EvalResults.from_frame(pd.concat(parts, ignore_index=True))


def _warn_near_boundary(
    label: str, estimates: Mapping[str, float], method: str, alternative: str, stacklevel: int
) -> None:
    near = {m: v for m, v in estimates.items() if min(v, 1.0 - v) <= BOUNDARY_MARGIN}
    if not near:
        return
    values = " and ".join(f"{v:.3f} for {m!r}" for m, v in near.items())
    sides = " or ".join(sorted({"0" if v < 0.5 else "1" for v in near.values()}))
    warnings.warn(
        f"{label} is {values}, within {BOUNDARY_MARGIN} of {sides}: there the per-task "
        f"estimates pile up at the boundary, and the {method} interval can be too narrow, "
        f"reach past 0 or 1, or have zero width; method={alternative!r} keeps a width floor. "
        "No E0 cell checks either interval for k > 1.",
        NearBoundaryWarning,
        stacklevel=stacklevel,
    )


def _check_counts(n: int, c: int, k: int) -> None:
    if not 0 <= c <= n:
        raise ValueError(f"successes must be between 0 and the run count, got c={c}, n={n}")
    if not 1 <= k <= n:
        raise ValueError(f"k must be between 1 and the run count, got k={k}, n={n}")


def _check_k(k: int) -> int:
    message = f"k must be a positive integer, got {k!r}"
    if isinstance(k, bool):
        raise ValueError(message)
    try:
        value = operator.index(k)
    except TypeError:
        raise ValueError(message) from None
    if value < 1:
        raise ValueError(message)
    return value


def _estimator(metric: str) -> Callable[[int, int, int], float]:
    try:
        return _ESTIMATORS[metric]
    except KeyError:
        raise ValueError(f"unknown metric {metric!r}; choose from {', '.join(METRICS)}") from None


def _binary_rows(results: EvalResults, model: str) -> pd.DataFrame:
    frame = results.frame
    rows = frame.loc[frame["model"] == model]
    if rows.empty:
        raise SchemaError(f"unknown model: {model!r} (models: {', '.join(results.models)})")
    outcomes = rows[OUTCOME]
    other = ~outcomes.isin([0.0, 1.0])
    if other.any():
        first = float(outcomes[other].iloc[0])
        raise SchemaError(
            f"pass@k and pass^k need binary outcomes (0 or 1); {int(other.sum())} of the "
            f"{len(rows)} runs of {model!r} have other values (first: {first:g})"
        )
    return rows
