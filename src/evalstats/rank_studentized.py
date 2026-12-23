"""Rank-confidence sets with a studentized bootstrap critical value (exploratory).

The construction is the one in :mod:`evalstats.rank`: for M models on the same T tasks,
each pairwise difference ``d_jk`` has a task-clustered (paired) standard error ``se_jk``,
model j is surely better than k when ``d_jk - c * se_jk > 0``, and j's rank interval runs
from ``1 + #{k surely better than j}`` to ``M - #{k surely worse than j}``. Only the
critical value ``c`` differs.

:func:`evalstats.rank.rank_confidence` divides every bootstrap deviation by the original
sample's ``se_jk``, so its ``c`` ignores the sampling error of the standard errors
themselves. Here each task-bootstrap resample recomputes every pairwise standard error from
its own resampled per-task differences. For one block of multinomial resample counts ``w``
(B x T) and the T x M score matrix ``S``::

    m      = (w / T) @ S
    Q      = einsum('bt,tj,tk->bjk', w / T, S, S)
    popvar = Q_jj + Q_kk - 2 Q_jk - (m_j - m_k)^2
    se*    = sqrt(max(popvar, 0) / (T - 1))
    t*     = |(m_j - m_k) - d_jk| / se*

and ``c`` is the ``level`` quantile, over resamples, of the largest ``t*`` over all pairs
(``simultaneous=True``). The arithmetic runs on column-centered scores, which gives the same
quantities in exact arithmetic with less rounding. With two models this is the bootstrap-t
critical value for a paired mean difference.

Zero standard errors (the rule that keeps ``c`` finite). Let ``s_jk = max|S_j| + max|S_k|``
over tasks and ``tol_jk = ROUNDING_FACTOR * T * eps * s_jk^2``, with ``eps`` the float64
machine epsilon; ``tol_jk`` bounds the rounding error of ``popvar``, and a variance at or
below it counts as zero.

* When a resample's differences for a pair are constant (``popvar <= tol_jk``, so se* is 0),
  ``t*`` is 0 if the deviation is 0; otherwise that resample uses the original ``se_jk``,
  ``t* = |deviation| / se_jk``.
* A pair whose original standard error is zero (``se_jk^2 (T - 1) <= tol_jk``: its per-task
  differences are constant) contributes ``t* = 0`` in every resample, as a zero ``se_jk``
  does in :mod:`evalstats.rank`.

Marginal mode (``simultaneous=False``): model i's critical value ``c_i`` is the ``level``
quantile of ``max_k t*_ik`` over its own M - 1 comparisons, and ``c_i`` is used for both of
its counts::

    best_i  = 1 + #{j: d_ji - c_i se_ji > 0}
    worst_i = M - #{k: d_ik - c_i se_ik > 0}

(:mod:`evalstats.rank` counts the entries surely better than i with each competitor's own
``c_j``; that departs from its documented rule, audit finding STATS-3.)

Step-down (``stepdown=True``) works on one-sided hypotheses, "j is not better than k", one
for each ordered pair (j, k); the family is all of them (in marginal mode, model i's family is
the hypotheses that involve i). The first step is the single-step rule above. Each later step
recomputes the critical value as the ``level`` quantile of the largest one-sided studentized
deviation ``((m_j - m_k) - d_jk) / se*`` over the hypotheses not yet rejected (at least 0),
and rejects those with ``d_jk - c * se_jk > 0``; the steps stop when one rejects nothing.
Ordering j above k rejects only "j is not better than k": the opposite hypothesis stays in
the family and in the maximum, so a later critical value is not computed over a family from
which hypotheses that may still be true were dropped. Orderings can only be added;
``critical_value`` reports the first step's value, the single-step critical value.

Resamples are drawn exactly as :mod:`evalstats.rank` draws them, so for the same ``seed``
and ``n_boot`` the two methods use the same task resamples. Each block of resamples is
processed in pieces of at most ``MAX_BLOCK_ELEMENTS`` array elements per intermediate, so
memory stays bounded for large M or T.

This module is exploratory (DECISIONS.md D-051): it is not preregistered and has no E0
coverage cell yet. E2's preregistered Q2 uses :func:`evalstats.rank_confidence`, which this
module does not change or rebind.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator

import numpy as np
import numpy.typing as npt
from scipy import stats

from evalstats import validity
from evalstats.rank import (
    BOOT_CHUNK,
    AdjacentPair,
    RankConfidence,
    RankInterval,
    _pairwise,
    complete_score_matrix,
)
from evalstats.schema import EvalResults, SchemaError

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]

METHOD = "bootstrap_studentized_max_t"
MAX_BLOCK_ELEMENTS = 1 << 20
ROUNDING_FACTOR = 64.0
_EPS = float(np.finfo(np.float64).eps)


def resample_counts(n_tasks: int, n_boot: int, rng: np.random.Generator) -> Iterator[IntArray]:
    """Multinomial task-resample counts, in the blocks :mod:`evalstats.rank` draws them in."""
    probs = np.full(n_tasks, 1.0 / n_tasks)
    for start in range(0, n_boot, BOOT_CHUNK):
        stop = min(start + BOOT_CHUNK, n_boot)
        yield rng.multinomial(n_tasks, probs, size=stop - start)


class _Prepared:
    """Per-matrix quantities shared by every resample block."""

    def __init__(self, scores: FloatArray, se: FloatArray) -> None:
        n_tasks = scores.shape[0]
        self.centered: FloatArray = scores - scores.mean(axis=0)
        top = np.abs(scores).max(axis=0)
        scale = top[:, None] + top[None, :]
        self.var_tol: FloatArray = ROUNDING_FACTOR * n_tasks * _EPS * scale * scale
        self.constant: BoolArray = se * se * (n_tasks - 1) <= self.var_tol
        self.safe_se: FloatArray = np.where(self.constant, np.inf, se)
        n_models = scores.shape[1]
        self.rows = max(1, MAX_BLOCK_ELEMENTS // (n_models * max(n_models, n_tasks)))


def _signed_block(prep: _Prepared, counts: IntArray) -> FloatArray:
    """Signed studentized deviations ``((m_j - m_k) - d_jk) / se*`` for one piece of counts.

    The result is antisymmetric in (j, k) (the second moments are symmetrized), so its
    absolute value is ``t*`` and both orientations of a pair carry the same magnitude.
    """
    centered = prep.centered
    n_tasks, n_models = centered.shape
    weights = counts / n_tasks
    boot_mean = weights @ centered
    weighted = weights[:, :, None] * centered[None, :, :]
    second = weighted.transpose(0, 2, 1).reshape(-1, n_tasks) @ centered
    second = second.reshape(len(counts), n_models, n_models)
    second = 0.5 * (second + second.transpose(0, 2, 1))
    diag = np.einsum("bjj->bj", second)
    dev = boot_mean[:, :, None] - boot_mean[:, None, :]
    popvar = diag[:, :, None] + diag[:, None, :] - 2.0 * second - dev * dev
    flat = popvar <= prep.var_tol
    se_star = np.sqrt(np.where(flat, 1.0, popvar) / (n_tasks - 1))
    signed: FloatArray = dev / np.where(flat, prep.safe_se[None], se_star)
    signed[:, prep.constant] = 0.0
    return signed


def _pieces(prep: _Prepared, counts: IntArray) -> Iterator[FloatArray]:
    for start in range(0, len(counts), prep.rows):
        yield _signed_block(prep, counts[start : start + prep.rows])


def _setup(scores: FloatArray) -> _Prepared:
    _, se = _pairwise(scores)
    return _Prepared(scores, se)


def studentized_t(scores: FloatArray, counts: IntArray) -> FloatArray:
    """Studentized deviations ``t*[b, j, k]`` for each row of resample ``counts`` (B x T)."""
    prep = _setup(scores)
    counts = np.asarray(counts, dtype=np.int64)
    # Annotated: NumPy 2.4's stubs (the version locked for Python 3.11) type this as Any.
    t_star: FloatArray = np.abs(np.concatenate(list(_pieces(prep, counts)), axis=0))
    return t_star


def studentized_draws(scores: FloatArray, n_boot: int, rng: np.random.Generator) -> FloatArray:
    """Bootstrap draws of ``max_k t*_ik`` per row model i (shape n_boot x M)."""
    n_tasks, n_models = scores.shape
    prep = _setup(scores)
    out = np.empty((n_boot, n_models), dtype=np.float64)
    row = 0
    for counts in resample_counts(n_tasks, n_boot, rng):
        for piece in _pieces(prep, counts):
            out[row : row + len(piece)] = np.abs(piece).max(axis=2)
            row += len(piece)
    return out


def _family_draws(
    scores: FloatArray,
    n_boot: int,
    rng: np.random.Generator,
    above: BoolArray,
    below: BoolArray,
) -> FloatArray:
    """Each model's largest one-sided deviation over its family's open hypotheses (n_boot x M).

    Row i is the maximum, floored at 0, of ``u*_ik`` where ``above[i, k]`` ("i is not better
    than k" is open in i's family) and of ``u*_ki`` where ``below[i, k]`` ("k is not better
    than i" is open in i's family), with ``u*`` the signed studentized deviations.
    """
    n_tasks, n_models = scores.shape
    prep = _setup(scores)
    out = np.empty((n_boot, n_models), dtype=np.float64)
    row = 0
    for counts in resample_counts(n_tasks, n_boot, rng):
        for u in _pieces(prep, counts):
            first = np.where(above[None], u, 0.0).max(axis=2)
            second = np.where(below[None], u.transpose(0, 2, 1), 0.0).max(axis=2)
            out[row : row + len(u)] = np.maximum(first, second)
            row += len(u)
    return out


def _critical(draws: FloatArray, level: float, simultaneous: bool) -> FloatArray:
    """One critical value per model: shared (simultaneous) or each row's own (marginal)."""
    if simultaneous:
        return np.full(draws.shape[1], float(np.quantile(draws.max(axis=1), level)))
    return np.asarray(np.quantile(draws, level, axis=0), dtype=np.float64)


def marginal_claims(
    mean: FloatArray, se: FloatArray, crit: FloatArray
) -> tuple[BoolArray, BoolArray]:
    """Orderings with each model's own critical value (``crit[i]`` for both of i's counts).

    Returns ``better`` and ``worse``: ``better[j, i]`` when ``d_ji - c_i se_ji > 0`` (j is
    surely better than i in i's comparisons) and ``worse[i, k]`` when ``d_ik - c_i se_ik > 0``
    (i is surely better than k in i's comparisons). Model i's interval is then
    ``[1 + better[:, i].sum(), M - worse[i, :].sum()]``. With one critical value for every
    model, ``better`` equals ``worse``.
    """
    off = ~np.eye(len(crit), dtype=bool)
    better = (mean - crit[None, :] * se > 0) & off
    worse = (mean - crit[:, None] * se > 0) & off
    return better, worse


def _claims(
    scores: FloatArray,
    mean: FloatArray,
    se: FloatArray,
    *,
    level: float,
    simultaneous: bool,
    n_boot: int,
    rng: np.random.Generator,
    stepdown: bool,
) -> tuple[BoolArray, BoolArray, float]:
    """``better``, ``worse`` (see :func:`marginal_claims`), and the first step's critical value."""
    state = rng.bit_generator.state
    crit = _critical(studentized_draws(scores, n_boot, rng), level, simultaneous)
    better, worse = marginal_claims(mean, se, crit)
    if not stepdown:
        return better, worse, float(np.max(crit))
    off = ~np.eye(scores.shape[1], dtype=bool)
    above = off & ~worse  # "i is not better than k", still open in i's family
    below = off & ~better.T  # "k is not better than i", still open in i's family
    while above.any() or below.any():
        rng.bit_generator.state = state  # every step uses the same resamples
        step = _critical(_family_draws(scores, n_boot, rng, above, below), level, simultaneous)
        new_worse = above & (mean - step[:, None] * se > 0)
        new_better = below & (mean.T - step[:, None] * se > 0)
        if not (new_worse.any() or new_better.any()):
            break
        worse |= new_worse
        better |= new_better.T
        above &= ~new_worse
        below &= ~new_better
    return better, worse, float(np.max(crit))


def rank_confidence_studentized(
    results: EvalResults,
    *,
    level: float = 0.95,
    simultaneous: bool = True,
    n_boot: int = 2000,
    seed: int | None = None,
    stepdown: bool = False,
) -> RankConfidence:
    """Rank intervals and adjacent-pair support with a studentized bootstrap critical value.

    Same output type and fields as :func:`evalstats.rank.rank_confidence`; only the critical
    value (and, in marginal mode, the counting rule) differs. See the module docstring.
    """
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    models, scores, dropped = complete_score_matrix(results)
    n_tasks, n_models = scores.shape
    if n_models < 2:
        raise SchemaError("need at least 2 models")
    validity.check("rank_confidence_studentized", METHOD, int(n_tasks))
    mean, se = _pairwise(scores)
    rng = np.random.default_rng(seed)
    better, worse, crit = _claims(
        scores,
        mean,
        se,
        level=level,
        simultaneous=simultaneous,
        n_boot=n_boot,
        rng=rng,
        stepdown=stepdown,
    )
    point = scores.mean(axis=0)
    order = np.argsort(-point, kind="stable")
    rank_of = np.empty(n_models, dtype=np.int64)
    rank_of[order] = np.arange(1, n_models + 1)
    intervals = [
        RankInterval(
            model=models[i],
            score=float(point[i]),
            rank=int(rank_of[i]),
            best_rank=1 + int(better[:, i].sum()),
            worst_rank=n_models - int(worse[i, :].sum()),
        )
        for i in order
    ]
    t_crit = float(stats.t.ppf(0.5 + level / 2, df=n_tasks - 1))
    adjacent = []
    for hi_idx, lo_idx in itertools.pairwise(order):
        d, s = float(mean[hi_idx, lo_idx]), float(se[hi_idx, lo_idx])
        if s > 0:
            p_value = float(2 * stats.t.sf(abs(d / s), df=n_tasks - 1))
        else:
            p_value = 0.0 if d != 0 else 1.0
        lo, hi = d - t_crit * s, d + t_crit * s
        adjacent.append(
            AdjacentPair(
                higher=models[hi_idx],
                lower=models[lo_idx],
                difference=d,
                lo=lo,
                hi=hi,
                p_value=p_value,
                supported=lo > 0,
                supported_simultaneous=bool(worse[hi_idx, lo_idx]),
            )
        )
    return RankConfidence(
        level=level,
        simultaneous=simultaneous,
        critical_value=crit,
        n_tasks=n_tasks,
        dropped_tasks=dropped,
        n_boot=n_boot,
        intervals=tuple(intervals),
        adjacent=tuple(adjacent),
    )
