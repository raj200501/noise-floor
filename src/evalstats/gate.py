"""A regression gate for pull-request checks (exploratory).

:func:`gate` compares one or more candidates with a baseline on the baseline's tasks and
returns a pass or a fail with an exit code for a CI job.

Regression mode (the default, ``margin=None``). A candidate fails when the data support that
it is worse than the baseline. Each candidate's one-sided p-value for "worse" comes from its
paired comparison with the baseline (:func:`evalstats.paired_difference`, candidate minus
baseline): the cdf of the paired t statistic with ``n - 1`` degrees of freedom, or with
``mover_wilson`` the one-sided form of the p-value that inverts its interval. The p-values are
Holm-adjusted across candidates, and a candidate fails when its adjusted p-value is below
``(1 - level) / 2``. With one candidate and ``cluster_t`` or ``mover_wilson``, that is exactly
"the two-sided interval at ``level`` lies below zero".

Margin mode (``margin=m``). A candidate passes only if the data show it is non-inferior within
``m``: the lower end of its two-sided interval at ``level`` is above ``-m``. The gate passes
only if every candidate does (an intersection-union test), so no adjustment is applied. With no
true difference, a candidate shows non-inferiority with probability about ``power`` when ``m``
equals the paired t test's MDE for the design (:func:`evalstats.mde_t`, or `evalstats power
--exact`), and with less when ``m`` is smaller. The ``mde`` below uses the normal
approximation, so at ``m`` equal to it the probability is lower than ``power`` when the tasks
are few.

Missing tasks and runs. The reference task set is the baseline's. With ``missing="fail"`` (the
default), a baseline task the candidate has no rows for counts as a failure: the gate adds one
row for it with outcome 0, status ``infra_error``, and status_reason ``missing``, as the
Inspect and Harbor readers do for missing samples and trials. ``"drop"`` leaves such tasks out
with a :class:`MissingTasksWarning` that gives their number, and ``"error"`` raises
:class:`~evalstats.schema.SchemaError` naming them. Tasks only the candidate has are left out
and counted. Runs follow the same rule: on a task both have, each run the candidate is short of
the baseline's run count is a missing run. ``"fail"`` adds such a row for each, ``"drop"``
keeps the candidate's rows as they are and warns, and ``"error"`` raises. So give both arms
the same runs per task, and use ``"drop"`` when their run counts differ by design.

What a pass says about size. A pass is not evidence that there is no regression. On a pass,
:func:`render_gate` states the largest regression the candidate's interval allows (minus its
lower end, or none if that end is at or above zero): a larger one is ruled out at the one-sided
level ``(1 - level) / 2``, not adjusted for the number of candidates. In regression mode it
also states each row's ``mde``, ``(z_(1 - a) + z_power) * se`` from the paired standard error
by the normal approximation: the true regression that the gate detects with probability
``power``, where ``a`` is the one-sided level ``(1 - level) / 2``, divided by the number of
candidates in regression mode (the level of Holm's first step; Holm rejects whenever that level
does, so under the approximation its power at that effect is at least ``power``). A smaller
regression can pass, and paired-t power at that effect is lower when there are few tasks. The
two statements differ: a pass whose estimate is below zero can have an interval that allows a
regression larger than its ``mde``. A candidate that passes only after the Holm adjustment
(gated alone, it would fail) says so.

Ambiguous runs. When the rows have a status column, or the gate added rows for missing tasks,
each row says whether its decision stands when every ambiguous run counts as a success (the
``success`` policy of :func:`evalstats.policy_bounds`): the whole gate runs again on those
outcomes, so in regression mode another candidate's ambiguous runs can change a decision
through the Holm adjustment.

Limits. The decision reads a two-sided interval at one end, which is a one-sided test at
``(1 - level) / 2``; that one-sided use has no coverage check of its own. ``bootstrap`` is
refused at designs where its paired interval failed its coverage check in E0
(``evalstats/data/validity.json``; at present 20 or fewer paired tasks, cell P-small-boot), and
its regression decision uses the paired t-test's p-value, so near zero it can disagree with the
bootstrap interval shown beside it. Any other method at a design that a failing cell covers
runs, as it does elsewhere in evalstats, with the
:class:`~evalstats.validity.UnsupportedDesignWarning` of :func:`evalstats.paired_difference`,
and the result's ``notes`` name the cell. ``mover_wilson`` carries the note "coverage check
pending (E0 part 2)" while the validity table lists no failing ``mover_wilson`` cell (E0 part 1
has none, so a listed one means E0 part 2 has checked it). ``bca`` has no paired coverage cell
and is not offered. The gate is exploratory: no preregistered analysis uses it.

Exit codes: :data:`EXIT_PASS` (0) and :data:`EXIT_FAIL` (3) from the decision, and from
:func:`exit_code_for`, :data:`EXIT_DATA_ERROR` (1) for unreadable or invalid data and
:data:`EXIT_USAGE_ERROR` (2) for arguments the gate cannot run with.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import pandas as pd
from scipy import stats

from evalstats import validity
from evalstats.bounds import AMBIGUOUS
from evalstats.compare import PairedComparison, paired_difference
from evalstats.multiplicity import holm
from evalstats.report import SYNTHETIC_NOTE, is_synthetic
from evalstats.schema import OUTCOME, EvalResults, SchemaError

EXIT_PASS = 0
EXIT_DATA_ERROR = 1
EXIT_USAGE_ERROR = 2
EXIT_FAIL = 3

METHODS = ("cluster_t", "bootstrap", "mover_wilson")
MISSING_POLICIES = ("fail", "drop", "error")
PENDING_NOTE = "coverage check pending (E0 part 2)"
MISSING_STATUS = "infra_error"
MISSING_REASON = "missing"


class GateUsageError(ValueError):
    """Arguments the gate cannot run with (exit code 2)."""


class MissingTasksWarning(UserWarning):
    """A candidate has no rows for some of the baseline's tasks, and they are left out."""


@dataclass(frozen=True)
class GateRow:
    """One candidate's comparison with the baseline, and its decision.

    ``comparison`` is candidate minus baseline on the baseline's tasks after the missing-task
    policy. ``p_one_sided`` is the one-sided p-value for "the candidate is worse" (in both
    modes); ``p_holm`` is its Holm-adjusted value in regression mode and ``None`` in margin
    mode. ``mde`` is the regression the gate detects with the requested power (normal
    approximation; see the module docstring). ``n_missing`` counts the baseline's tasks the
    candidate has no rows for and ``n_candidate_only`` the tasks only the candidate has.
    ``n_missing_runs`` counts the runs the candidate is short of the baseline's run count on
    the tasks both have.
    ``ambiguous_runs`` counts the pair's ambiguous runs on the paired tasks, and
    ``holds_if_ambiguous_succeed`` says whether the decision stands when every ambiguous run
    counts as a success; both are ``None`` when neither the input nor the rows the gate added
    for missing tasks carry a status.
    """

    candidate: str
    comparison: PairedComparison
    n_missing: int
    p_one_sided: float
    p_holm: float | None
    mde: float
    reason: str
    decision: str
    n_candidate_only: int
    ambiguous_runs: int | None
    holds_if_ambiguous_succeed: bool | None
    n_missing_runs: int = 0

    @property
    def failed(self) -> bool:
        """True if this candidate fails the gate."""
        return self.decision == "fail"


@dataclass(frozen=True)
class GateResult:
    """The gate's decision over every candidate, with one row per candidate.

    ``decision`` is ``"fail"`` if any candidate fails and ``"pass"`` otherwise, and
    ``exit_code`` is :data:`EXIT_FAIL` or :data:`EXIT_PASS` to match. ``mode`` is
    ``"regression"`` or ``"margin"``; ``alpha_one_sided`` is ``(1 - level) / 2``; ``synthetic``
    is true when the input rows are marked synthetic.
    """

    decision: str
    exit_code: int
    rows: tuple[GateRow, ...]
    baseline: str
    n_baseline_tasks: int
    mode: str
    margin: float | None
    missing: str
    method: str
    level: float
    power: float
    alpha_one_sided: float
    synthetic: bool
    notes: tuple[str, ...]

    @property
    def passed(self) -> bool:
        """True if every candidate passes."""
        return self.decision == "pass"


@dataclass(frozen=True)
class _Options:
    baseline: str
    names: tuple[str, ...]
    margin: float | None
    method: str
    level: float
    n_boot: int
    seed: int | None

    @property
    def alpha(self) -> float:
        return (1 - self.level) / 2


class _Decision(NamedTuple):
    comparisons: list[PairedComparison]
    p_one: list[float]
    p_holm: list[float] | None
    failed: list[bool]


def exit_code_for(error: Exception) -> int:
    """The exit code for an error raised by :func:`gate` or by reading its input.

    :data:`EXIT_USAGE_ERROR` (2) for a :class:`GateUsageError`, and :data:`EXIT_DATA_ERROR` (1)
    for anything else, such as a :class:`~evalstats.schema.SchemaError` or an ``OSError`` from
    a file that cannot be read.
    """
    return EXIT_USAGE_ERROR if isinstance(error, GateUsageError) else EXIT_DATA_ERROR


def gate(
    results: EvalResults,
    baseline: str,
    candidates: str | Sequence[str],
    *,
    margin: float | None = None,
    missing: str = "fail",
    method: str = "cluster_t",
    level: float = 0.95,
    power: float = 0.8,
    n_boot: int = 10_000,
    seed: int | None = 0,
    status_col: str = "status",
    ambiguous: Sequence[str] = AMBIGUOUS,
) -> GateResult:
    """Pass or fail each candidate against ``baseline`` for a CI job (see the module docstring).

    ``candidates`` is one model name or a sequence of them. ``margin`` (on the outcome scale,
    in (0, 1)) switches to margin mode. ``missing`` is ``"fail"``, ``"drop"``, or ``"error"``.
    ``method`` is ``cluster_t``, ``bootstrap`` (with ``n_boot`` task resamples from ``seed``,
    fixed by default so that reruns agree), or ``mover_wilson``. ``level`` sets the two-sided
    intervals, and so the one-sided level ``(1 - level) / 2``; ``power``, in [0.5, 1), sets the
    MDE. Runs whose ``status_col`` value is in ``ambiguous`` are the ones counted as successes in
    the check of each decision.

    Raises :class:`GateUsageError` for arguments the gate cannot run with, and
    :class:`~evalstats.schema.SchemaError` for data it cannot gate (an unknown model, fewer than
    2 paired tasks, or missing tasks with ``missing="error"``); :func:`exit_code_for` maps them
    to exit codes.
    """
    names = _names(baseline, candidates)
    _check_options(
        margin=margin, missing=missing, method=method, level=level, power=power, n_boot=n_boot
    )
    _check_models(results, baseline, names)
    frame = results.frame
    base_tasks = set(frame.loc[frame["model"] == baseline, "task"])
    runs = frame.groupby(["model", "task"]).size()
    lacking: dict[str, list[str]] = {}
    short: dict[str, dict[str, int]] = {}  # task -> runs the candidate is short of the baseline
    extra: dict[str, int] = {}
    for name in names:
        own = set(frame.loc[frame["model"] == name, "task"])
        lacking[name] = sorted(base_tasks - own)
        extra[name] = len(own - base_tasks)
        short[name] = {
            task: int(runs[(baseline, task)] - runs[(name, task)])
            for task in sorted(base_tasks & own)
            if runs[(name, task)] < runs[(baseline, task)]
        }
    paired_tasks = {
        name: base_tasks if missing == "fail" else base_tasks - set(lacking[name]) for name in names
    }
    _apply_missing_policy(missing, lacking, len(base_tasks))
    _apply_missing_run_policy(missing, short)
    # (candidate, paired tasks, cell, rule) for a failing cell of a method that is not refused
    flagged: list[tuple[str, int, str, dict[str, Any]]] = []
    for name in names:
        n_paired = len(paired_tasks[name])
        if n_paired < 2:
            raise SchemaError(
                f"{name!r} and {baseline!r} have {n_paired} paired tasks; the gate needs at least 2"
            )
        for cell, rule in _failing_cells(method, n_paired):
            if method == "bootstrap":
                raise GateUsageError(
                    f"method {method!r} is refused on {n_paired} paired tasks: its paired "
                    f"interval under-covered in simulation with {rule['max_tasks']} tasks (E0 "
                    f"cell {cell}); prefer {rule['alternative']}"
                )
            flagged.append((name, n_paired, cell, rule))
    work = results.subset(models=[baseline, *names])
    if missing == "fail" and (any(lacking.values()) or any(short.values())):
        missing_row = {OUTCOME: 0.0, status_col: MISSING_STATUS, "status_reason": MISSING_REASON}
        added = pd.DataFrame(
            [
                {"model": name, "task": task, "run": "0", **missing_row}
                for name in names
                for task in lacking[name]
            ]
            + [
                {"model": name, "task": task, "run": run, **missing_row}
                for name in names
                for task, n in short[name].items()
                for run in _new_run_ids(frame, name, task, n)
            ]
        )
        work = EvalResults.from_frame(pd.concat([work.frame, added], ignore_index=True))
    options = _Options(baseline, names, margin, method, level, n_boot, seed)
    decision = _decide(work, options)
    counts, holds = _ambiguous_check(
        work,
        options,
        decision,
        paired_tasks=paired_tasks,
        status_col=status_col,
        ambiguous=tuple(ambiguous),
    )
    k = len(names) if margin is None else 1
    z = float(stats.norm.ppf(1 - options.alpha / k) + stats.norm.ppf(power))
    rows = []
    for i, name in enumerate(names):
        comparison = decision.comparisons[i]
        failed = decision.failed[i]
        p_holm = None if decision.p_holm is None else decision.p_holm[i]
        rows.append(
            GateRow(
                candidate=name,
                comparison=comparison,
                n_missing=len(lacking[name]),
                p_one_sided=decision.p_one[i],
                p_holm=p_holm,
                mde=z * comparison.se,
                reason=_reason(options, comparison, p_holm, failed),
                decision="fail" if failed else "pass",
                n_candidate_only=extra[name],
                ambiguous_runs=None if counts is None else counts[i],
                holds_if_ambiguous_succeed=None if holds is None else holds[i],
                n_missing_runs=sum(short[name].values()),
            )
        )
    failed_any = any(decision.failed)
    return GateResult(
        decision="fail" if failed_any else "pass",
        exit_code=EXIT_FAIL if failed_any else EXIT_PASS,
        rows=tuple(rows),
        baseline=baseline,
        n_baseline_tasks=len(base_tasks),
        mode="regression" if margin is None else "margin",
        margin=margin,
        missing=missing,
        method=method,
        level=level,
        power=power,
        alpha_one_sided=options.alpha,
        synthetic=is_synthetic(results),
        notes=_notes(options, power, k, rows, flagged),
    )


def _names(baseline: str, candidates: str | Sequence[str]) -> tuple[str, ...]:
    names = (candidates,) if isinstance(candidates, str) else tuple(candidates)
    if not names:
        raise GateUsageError("give at least one candidate")
    if baseline in names:
        raise GateUsageError(f"the baseline {baseline!r} is also listed as a candidate")
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise GateUsageError(f"candidate listed twice: {', '.join(map(repr, repeated))}")
    return names


def _check_options(
    *, margin: float | None, missing: str, method: str, level: float, power: float, n_boot: int
) -> None:
    if method not in METHODS:
        hint = " (bca has no paired coverage check in E0)" if method == "bca" else ""
        raise GateUsageError(f"unknown method {method!r}{hint}; choose from {', '.join(METHODS)}")
    if missing not in MISSING_POLICIES:
        raise GateUsageError(
            f"unknown missing-task policy {missing!r}; choose from {', '.join(MISSING_POLICIES)}"
        )
    if not 0 < level < 1:
        raise GateUsageError(f"level must be in (0, 1), got {level}")
    if not 0.5 <= power < 1:
        raise GateUsageError(
            f"power must be in [0.5, 1): the MDE is a regression detected at least half the "
            f"time, got {power}"
        )
    if margin is not None and not 0 < margin < 1:
        raise GateUsageError(
            f"margin must be in (0, 1) on the outcome scale (two points is 0.02), got {margin}"
        )
    if n_boot < 1:
        raise GateUsageError(f"n_boot must be at least 1, got {n_boot}")


def _check_models(results: EvalResults, baseline: str, names: Sequence[str]) -> None:
    models = results.models
    known = set(models)
    unknown = [m for m in (baseline, *names) if m not in known]
    if unknown:
        shown = ", ".join(map(repr, models[:10])) + (", ..." if len(models) > 10 else "")
        raise SchemaError(
            f"unknown model {', '.join(map(repr, unknown))}; the results have {shown}"
        )


def _apply_missing_policy(missing: str, lacking: dict[str, list[str]], n_base: int) -> None:
    gaps = {name: tasks for name, tasks in lacking.items() if tasks}
    if missing == "error" and gaps:
        parts = []
        for name, tasks in gaps.items():
            shown = ", ".join(tasks[:10]) + (", ..." if len(tasks) > 10 else "")
            parts.append(
                f"{name!r} has no rows on {len(tasks)} of the baseline's {n_base} tasks: {shown}"
            )
        raise SchemaError("; ".join(parts) + " (missing='error')")
    if missing == "drop":
        for name, tasks in gaps.items():
            warnings.warn(
                f"{name!r} has no rows on {len(tasks)} of the baseline's {n_base} tasks; "
                "missing='drop' leaves them out, so a crashed or skipped task does not count "
                "against it",
                MissingTasksWarning,
                stacklevel=3,
            )


def _apply_missing_run_policy(missing: str, short: dict[str, dict[str, int]]) -> None:
    gaps = {name: tasks for name, tasks in short.items() if tasks}
    if missing == "error" and gaps:
        parts = []
        for name, tasks in gaps.items():
            shown = ", ".join(list(tasks)[:10]) + (", ..." if len(tasks) > 10 else "")
            parts.append(
                f"{name!r} is short of the baseline's run count by {sum(tasks.values())} runs on "
                f"{len(tasks)} tasks: {shown}"
            )
        raise SchemaError("; ".join(parts) + " (missing='error')")
    if missing == "drop":
        for name, tasks in gaps.items():
            warnings.warn(
                f"{name!r} is short of the baseline's run count by {sum(tasks.values())} runs on "
                f"{len(tasks)} tasks; missing='drop' keeps its rows as they are, so a crashed "
                "run that left no row does not count against it",
                MissingTasksWarning,
                stacklevel=3,
            )


def _new_run_ids(frame: pd.DataFrame, model: str, task: str, n: int) -> list[str]:
    """``n`` run ids that ``model`` does not already use on ``task``, for added missing runs."""
    used = set(frame.loc[(frame["model"] == model) & (frame["task"] == task), "run"].astype(str))
    ids: list[str] = []
    i = 0
    while len(ids) < n:
        if (run := f"missing-{i}") not in used:
            ids.append(run)
        i += 1
    return ids


def _failing_cells(method: str, n_tasks: int) -> list[tuple[str, dict[str, Any]]]:
    """The E0 failing cells of paired ``method`` that cover a design with ``n_tasks`` tasks.

    The same match as :func:`evalstats.validity.check`, without its warning. The gate refuses
    ``bootstrap`` on a match; any other method runs with paired_difference's warning.
    """
    return [
        (cell, rule)
        for cell, rule in validity.unsupported_rules().items()
        if rule["function"] == "paired_difference"
        and rule["method"] == method
        and n_tasks <= int(rule["max_tasks"])
    ]


def _has_failing_cell(method: str) -> bool:
    """True if the validity table lists a failing paired cell of ``method`` at any size."""
    return any(
        rule["function"] == "paired_difference" and rule["method"] == method
        for rule in validity.unsupported_rules().values()
    )


def _one_sided_p(comparison: PairedComparison, method: str) -> float:
    """One-sided p-value for "candidate worse than baseline" that matches the method."""
    if method == "mover_wilson":
        # paired_difference's mover_wilson p-value inverts the two-sided interval.
        half = comparison.p_value / 2
        return half if comparison.difference.estimate < 0 else 1.0 - half
    # The paired t statistic, with compare.py's conventions when the standard error is 0.
    return float(stats.t.cdf(comparison.t_stat, df=comparison.n_tasks - 1))


def _decide(data: EvalResults, options: _Options) -> _Decision:
    comparisons = [
        paired_difference(
            data,
            name,
            options.baseline,
            method=options.method,
            level=options.level,
            n_boot=options.n_boot,
            seed=options.seed,
        )
        for name in options.names
    ]
    p_one = [_one_sided_p(c, options.method) for c in comparisons]
    if options.margin is None:
        adjusted = holm(p_one)
        return _Decision(comparisons, p_one, adjusted, [p < options.alpha for p in adjusted])
    floor = -options.margin
    return _Decision(comparisons, p_one, None, [not c.difference.lo > floor for c in comparisons])


def _ambiguous_check(
    work: EvalResults,
    options: _Options,
    decision: _Decision,
    *,
    paired_tasks: dict[str, set[str]],
    status_col: str,
    ambiguous: tuple[str, ...],
) -> tuple[list[int] | None, list[bool] | None]:
    """Ambiguous runs per pair, and whether each decision stands when they all succeed."""
    frame = work.frame
    if status_col not in frame.columns:
        return None, None
    mask = frame[status_col].isin(list(ambiguous))
    counts = [
        int(
            (
                mask
                & frame["model"].isin([options.baseline, name])
                & frame["task"].isin(list(paired_tasks[name]))
            ).sum()
        )
        for name in options.names
    ]
    if not any(counts):
        return counts, [True] * len(counts)
    rescored = frame.copy()
    rescored.loc[mask, OUTCOME] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the first run already warned about this design
        again = _decide(EvalResults(rescored), options)
    return counts, [a == b for a, b in zip(decision.failed, again.failed, strict=True)]


def _reason(
    options: _Options, comparison: PairedComparison, p_holm: float | None, failed: bool
) -> str:
    if options.margin is None:
        label = "Holm-adjusted one-sided p" if len(options.names) > 1 else "one-sided p"
        p = float("nan") if p_holm is None else p_holm
        if failed:
            return f"regression supported ({label} {p:.3g} < {options.alpha:g})"
        return f"no regression supported ({label} {p:.3g} >= {options.alpha:g})"
    lo, floor = comparison.difference.lo, -options.margin
    within = f"non-inferiority within {options.margin:g}"
    if failed:
        return f"{within} not shown (lower end {lo:+.4f} <= {floor:+g})"
    return f"{within} shown (lower end {lo:+.4f} > {floor:+g})"


def _notes(
    options: _Options,
    power: float,
    k: int,
    rows: Sequence[GateRow],
    flagged: Sequence[tuple[str, int, str, dict[str, Any]]],
) -> tuple[str, ...]:
    pct = f"{100 * options.level:g}%"
    notes = [
        f"the decision reads the two-sided {pct} interval at one end, a one-sided test at "
        f"{options.alpha:g}; that one-sided use has no coverage check of its own",
        f"MDE: the true regression the gate detects with power {power:g}, from the paired "
        "standard error by the normal approximation; paired-t power at that effect is lower "
        "when there are few tasks"
        + (f"; with {k} candidates, at one-sided level {options.alpha / k:.3g}" if k > 1 else ""),
    ]
    if options.method == "mover_wilson" and not _has_failing_cell("mover_wilson"):
        notes.append(f"method mover_wilson: {PENDING_NOTE}")
    if options.method == "bootstrap" and options.margin is None:
        notes.append(
            "method bootstrap: the regression decision uses the paired t-test's one-sided "
            "p-value; near zero it can disagree with the bootstrap interval shown beside it"
        )
    for name, n_paired, cell, rule in flagged:
        notes.append(
            f"{name}: method {options.method} under-covered in simulation with "
            f"{rule['max_tasks']} paired tasks (E0 cell {cell}: coverage "
            f"{float(rule['coverage']):.3f} at nominal {float(rule['nominal']):g}) and this "
            f"pair has {n_paired}, so its decision rests on an interval that failed its coverage "
            f"check in a design like this one; prefer {rule['alternative']}"
        )
    notes.extend(
        f"{row.candidate}: every paired task has the same difference, so the standard error is 0 "
        "and the MDE says nothing about how small a regression the gate can detect"
        for row in rows
        if row.comparison.se == 0.0
    )
    return tuple(notes)


def render_gate(result: GateResult, *, markdown: bool = False) -> str:
    """The gate's decision as text for a CI log, or as Markdown for a job summary."""
    return _markdown(result) if markdown else _text(result)


def _rule(result: GateResult) -> str:
    pct = f"{100 * result.level:g}%"
    if result.margin is None:
        rule = (
            f"fail when a candidate is worse than the baseline at one-sided level "
            f"{result.alpha_one_sided:g}"
        )
        if len(result.rows) > 1:
            rule += f", Holm-adjusted across {len(result.rows)} candidates"
        return rule
    return (
        f"fail unless every candidate is shown non-inferior within {result.margin:g}: the "
        f"lower end of its {pct} interval is above {-result.margin:g}"
    )


def _details(result: GateResult, row: GateRow) -> list[str]:
    """The lines under a row: missing tasks, the ambiguous-run check, and what a pass says.

    On a pass: the regression the interval allows, and the regression the gate detects (MDE).
    """
    lines = []
    n_base = result.n_baseline_tasks
    if row.n_missing:
        fate = "count as failures" if result.missing == "fail" else "are left out"
        lines.append(
            f"{row.n_missing} of the baseline's {n_base} tasks have no rows for this candidate "
            f"and {fate} (missing={result.missing!r})"
        )
    if row.n_missing_runs:
        fate = "count as failures" if result.missing == "fail" else "are not counted"
        lines.append(
            f"{row.n_missing_runs} runs this candidate is short of the baseline's run count, on "
            f"tasks both have, {fate} (missing={result.missing!r})"
        )
    if row.n_candidate_only:
        lines.append(f"{row.n_candidate_only} tasks only this candidate has are left out")
    lines.extend(_ambiguous_lines(row))
    if not row.failed:
        lines.extend(_size_lines(result, row))
    elif result.margin is not None and result.margin < row.mde:
        lines.append(
            f"the margin is below this design's MDE of {row.mde:.4f}: with no true difference, "
            f"the chance of showing non-inferiority within it is below {result.power:g} (normal "
            "approximation)"
        )
    return lines


def _ambiguous_lines(row: GateRow) -> list[str]:
    """Whether the row's decision stands with every ambiguous run counted as a success."""
    if row.holds_if_ambiguous_succeed is False:
        other = "pass" if row.failed else "fail"
        head = f"with every ambiguous run counted as a success, this candidate would {other}"
        if row.ambiguous_runs:
            return [f"{head} ({row.ambiguous_runs} such runs in this pair)"]
        # Its own comparison is unchanged, so only the Holm adjustment can move it.
        return [
            f"{head}: its pair has no ambiguous runs, so the change comes from the Holm "
            "adjustment once the other candidates' ambiguous runs count as successes"
        ]
    if row.holds_if_ambiguous_succeed and row.ambiguous_runs:
        return [
            f"with the {row.ambiguous_runs} ambiguous runs in this pair counted as successes, "
            "the decision stands"
        ]
    return []


def _size_lines(result: GateResult, row: GateRow) -> list[str]:
    """What a pass says about the size of a regression.

    The regression its interval allows, and in regression mode the regression the gate detects
    with the requested power (a smaller one can pass).
    """
    lines = []
    alpha, k = result.alpha_one_sided, len(result.rows)
    regression = result.margin is None
    if regression and k > 1 and row.p_one_sided < alpha:
        lines.append(
            f"it passes only after the Holm adjustment across {k} candidates: gated alone, it "
            f"would fail (one-sided p {row.p_one_sided:.3g} < {alpha:g})"
        )
    lo = row.comparison.difference.lo
    if lo >= 0:
        lines.append(f"the interval allows no regression (lower end {lo:+.4f})")
    else:
        unadjusted = f", not adjusted for the {k} candidates" if regression and k > 1 else ""
        lines.append(
            f"the interval allows a regression up to {-lo:.4f} and rules out a larger one at "
            f"one-sided level {alpha:g}{unadjusted}"
        )
    if regression and row.comparison.se > 0:  # with se 0 a note says the MDE means nothing
        lines.append(
            f"the gate detects a regression of {row.mde:.4f} with power {result.power:g} (the "
            "MDE, by the normal approximation), and a smaller regression can pass"
        )
    return lines


def _text(result: GateResult) -> str:
    pct = f"{100 * result.level:g}%"
    lines = [
        f"evalstats gate: {result.decision.upper()} (exit code {result.exit_code}; exploratory)"
    ]
    if result.synthetic:
        lines.append(SYNTHETIC_NOTE.replace("**", ""))
    lines.append(
        f"baseline {result.baseline} on {result.n_baseline_tasks} tasks; method {result.method}; "
        f"{pct} intervals; missing tasks: {result.missing}"
    )
    lines.append(f"rule: {_rule(result)}")
    for row in result.rows:
        d = row.comparison.difference
        lines.append(f"{row.decision.upper()} {row.candidate}: {row.reason}")
        lines.append(
            f"  candidate - baseline {d.estimate:+.4f}, {pct} CI [{d.lo:+.4f}, {d.hi:+.4f}] "
            f"({d.method}) on {row.comparison.n_tasks} paired tasks"
        )
        lines.extend(f"  {line}" for line in _details(result, row))
    lines.extend(f"note: {note}" for note in result.notes)
    return "\n".join(lines)


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _markdown(result: GateResult) -> str:
    pct = f"{100 * result.level:g}%"
    lines = [f"### evalstats gate: {result.decision.upper()}", ""]
    if result.synthetic:
        lines += [SYNTHETIC_NOTE, ""]
    lines += [
        f"Baseline `{result.baseline}` on {result.n_baseline_tasks} tasks; method "
        f"`{result.method}`; {pct} intervals; missing tasks: `{result.missing}`. "
        f"Rule: {_rule(result)}. Exploratory.",
        "",
        f"| candidate | decision | candidate - baseline [{pct} CI] | paired tasks | missing "
        f"| one-sided p (vs 0) | Holm p | MDE |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in result.rows:
        d = row.comparison.difference
        holm_p = "-" if row.p_holm is None else f"{row.p_holm:.3g}"
        lines.append(
            f"| {_cell(row.candidate)} | {row.decision.upper()} | {d.estimate:+.4f} "
            f"[{d.lo:+.4f}, {d.hi:+.4f}] | {row.comparison.n_tasks} | {row.n_missing} "
            f"| {row.p_one_sided:.3g} | {holm_p} | {row.mde:.4f} |"
        )
    lines.append("")
    for row in result.rows:
        details = "".join(f"; {line}" for line in _details(result, row))
        lines.append(f"- {_cell(row.candidate)}: {row.reason}{details}")
    lines.extend(f"- note: {note}" for note in result.notes)
    return "\n".join(lines)
