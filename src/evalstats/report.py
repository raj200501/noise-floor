"""Confidence reports for a leaderboard: which of its orderings the data support.

:func:`confidence_report` turns one row per run into a Markdown report (``evalstats report`` on
the command line). It opens with a line describing the input (where the outcomes come from,
runs per task, run statuses, and the evalstats version), then gives each entry's score with a
simultaneous rank interval, each adjacent ordering with its paired interval and whether the
data support it, and a caution wherever two of these verdicts disagree. The rank intervals use
the preregistered fixed-standard-error critical value of :func:`evalstats.rank_confidence` by
default, or with ``rank_method="studentized"`` the exploratory critical value of
:func:`evalstats.rank_confidence_studentized` (DECISIONS.md D-051), and the report names the
method it used.
When the rows carry a ``status`` column (the harness adapters in :mod:`evalstats.adapters` add
one), a section bounds each score over every way of scoring runs that ended in timeouts,
infrastructure errors, or flags, and names, with their counts, the statuses that are neither
``ok`` nor ambiguous: such runs are scored as recorded and no bound covers them. Every section
uses the tasks every entry attempted, and the bounds follow the ranking's order, so a pair of
neighbours is the same pair in each section. With a single entry there is nothing to rank: the
report gives its score with a task-clustered interval, and its bounds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd
from scipy import stats

from evalstats.bounds import AMBIGUOUS, PolicyReport, policy_bounds
from evalstats.compare import ScoreInterval, score_interval
from evalstats.rank import RankConfidence, rank_confidence
from evalstats.rank_studentized import rank_confidence_studentized
from evalstats.schema import EvalResults

SYNTHETIC_NOTE = "**Synthetic data.** The rows are marked synthetic; these are not model results."
OK = "ok"
MISSING_STATUS = "no status"
"""How a run with no status value is named in status counts.

No status list can name such a run: :func:`evalstats.policy_bounds` never treats it as ambiguous.
"""
NO_STATUS_HINT = "Runs with no status cannot be named ambiguous; give them a status in the input."
SMALLEST_RANK_CELL_TASKS = 40
"""Tasks in E0's smallest simultaneous rank-interval design (cell ``R-small-sim``, ``prereg/0003``).

A design value, not a result: E0's simulations checked the coverage of simultaneous rank
intervals only in designs with at least this many tasks.
"""
SMALLEST_MARGINAL_RANK_CELL_TASKS = 89
"""Tasks in E0's smallest marginal rank-interval design (cell ``R-tb2-marg``, ``prereg/0003``).

A design value, not a result: E0's simulations checked the coverage of marginal rank intervals
only in designs with at least this many tasks.
"""
MARGINAL_NOTE = (
    "Note: marginal rank intervals have a known issue (N2): an entry's best rank is judged with "
    "other entries' critical values instead of its own. The fix waits until after the E1 "
    "analysis; simultaneous intervals are not affected."
)
SOURCE_NAMES = {
    "table": "a results table",
    "inspect": "Inspect AI logs",
    "harbor": "a Harbor job",
    "swebench": "SWE-bench reports",
}
RANK_METHODS = ("fixed-se", "studentized")
"""Rank critical values: ``fixed-se`` (:func:`evalstats.rank_confidence`, preregistered) or
``studentized`` (:func:`evalstats.rank_confidence_studentized`, exploratory; D-051)."""
STUDENTIZED_NOTE = (
    "the studentized critical value (rank method studentized) is exploratory: it is not "
    "preregistered, and no E0 cell checks its coverage at any number of tasks (DECISIONS.md "
    "D-051); fixed-se, the default, is the preregistered method."
)


def _statuses(ambiguous: Sequence[str]) -> tuple[str, ...]:
    """The ambiguous statuses as a tuple (a bare string is one status, not its letters)."""
    return (ambiguous,) if isinstance(ambiguous, str) else tuple(ambiguous)


def shared_results(results: EvalResults) -> EvalResults:
    """The rows on the tasks every entry attempted (the tasks the ranking uses)."""
    shared = results.score_matrix().dropna(axis=0, how="any").index
    return results.subset(tasks=list(shared))


def _check_rank_method(rank_method: str) -> None:
    if rank_method not in RANK_METHODS:
        raise ValueError(
            f"unknown rank method {rank_method!r}; choose from {', '.join(RANK_METHODS)}"
        )


def report_inputs(
    results: EvalResults,
    *,
    level: float = 0.95,
    n_boot: int = 2000,
    seed: int | None = 0,
    ambiguous: Sequence[str] = AMBIGUOUS,
    status_col: str = "status",
    rank_method: str = "fixed-se",
) -> tuple[RankConfidence, PolicyReport | None]:
    """The rank confidence and the policy bounds that :func:`confidence_report` renders.

    The bounds are ``None`` when ``results`` has no ``status_col`` column. Otherwise they treat
    the ``ambiguous`` statuses as ambiguous, use the tasks every entry attempted (the tasks the
    ranking uses), and follow the ranking's order. ``rank_method`` is one of
    :data:`RANK_METHODS`. Needs at least two entries.
    """
    _check_rank_method(rank_method)
    ranker = rank_confidence_studentized if rank_method == "studentized" else rank_confidence
    ranks = ranker(results, level=level, n_boot=n_boot, seed=seed)
    if status_col not in results.frame.columns:
        return ranks, None
    order = [r.model for r in sorted(ranks.intervals, key=lambda r: r.rank)]
    bounds = policy_bounds(
        shared_results(results),
        status_col=status_col,
        ambiguous=_statuses(ambiguous),
        level=level,
        reference_order=order,
    )
    return ranks, bounds


def entry_inputs(
    results: EvalResults,
    *,
    level: float = 0.95,
    ambiguous: Sequence[str] = AMBIGUOUS,
    status_col: str = "status",
) -> tuple[ScoreInterval, PolicyReport | None]:
    """A single entry's score interval (``cluster_t``) and its policy bounds (or ``None``).

    The report for one entry renders these instead of rank intervals; the bounds are ``None``
    when ``results`` has no ``status_col`` column.
    """
    models = results.models
    if len(models) != 1:
        raise ValueError(f"entry_inputs needs exactly one entry, got {len(models)}")
    score = score_interval(results, models[0], method="cluster_t", level=level)
    if status_col not in results.frame.columns:
        return score, None
    bounds = policy_bounds(
        results, status_col=status_col, ambiguous=_statuses(ambiguous), level=level
    )
    return score, bounds


def other_statuses(
    results: EvalResults,
    *,
    ambiguous: Sequence[str] = AMBIGUOUS,
    status_col: str = "status",
) -> dict[str, int]:
    """Counts of the run statuses that are neither ``ok`` nor ambiguous, most frequent first.

    Such runs are scored as recorded, and no policy bound covers them. A run with no status
    value counts as ``"no status"`` (:data:`MISSING_STATUS`), whatever ``ambiguous`` lists.
    Empty when ``results`` has no ``status_col`` column.
    """
    frame = results.frame
    if status_col not in frame.columns:
        return {}
    status = frame[status_col]
    rest = status[~status.isin([OK, *_statuses(ambiguous)])]
    return _counts(rest)


def _by_count(counts: Mapping[str, int]) -> list[tuple[str, int]]:
    """Counts as (name, count) pairs, most frequent first, ties by name."""
    return sorted(((str(k), int(v)) for k, v in counts.items()), key=lambda kv: (-kv[1], kv[0]))


def _counts(values: pd.Series) -> dict[str, int]:
    """Value counts as a plain dict, most frequent first, ties by name; NaN as no status."""
    labels = values.astype(object).where(values.notna(), MISSING_STATUS).astype(str)
    return dict(_by_count({str(k): int(v) for k, v in labels.value_counts().items()}))


def provenance(
    results: EvalResults,
    *,
    source: str | None = None,
    outcome: str | None = None,
    status_col: str = "status",
) -> dict[str, Any]:
    """What a report was computed from: the input's format, outcomes, design, and statuses.

    ``source`` names the input format (``table``, ``inspect``, ``harbor``, or ``swebench``) and
    ``outcome`` where the outcomes come from (a column, a scorer, a reward key, or resolved
    instances), when known. Runs per task count the runs of each entry on each task; status
    counts cover every row.
    """
    from evalstats import __version__  # noqa: PLC0415 - the package imports this module

    frame = results.frame
    runs = frame.groupby(["model", "task"], sort=False).size()
    status = _counts(frame[status_col]) if status_col in frame.columns else None
    return {
        "source": source,
        "outcome": outcome,
        "entries": len(results.models),
        "tasks": len(results.tasks),
        "runs": len(frame),
        "runs_per_task": {
            "min": int(runs.min()),
            "median": float(runs.median()),
            "max": int(runs.max()),
        },
        "status_counts": status,
        "evalstats_version": __version__,
    }


def provenance_line(info: Mapping[str, Any]) -> str:
    """One line of Markdown describing a report's input (see :func:`provenance`)."""
    source = SOURCE_NAMES.get(str(info.get("source")), "results")
    outcome = f" ({info['outcome']})" if info.get("outcome") else ""
    rpt = info["runs_per_task"]
    statuses = info.get("status_counts")
    status_text = (
        "statuses " + ", ".join(f"{k} {v}" for k, v in _by_count(statuses))
        if statuses
        else "no run statuses"
    )
    return (
        f"Input: {source}{outcome}; {_count(info['entries'], 'entry', 'entries')}, "
        f"{_count(info['tasks'], 'task')}, {_count(info['runs'], 'run')}; runs per entry and "
        f"task: min {rpt['min']}, median {rpt['median']:g}, max {rpt['max']}; {status_text}; "
        f"evalstats {info['evalstats_version']}."
    )


def is_synthetic(results: EvalResults) -> bool:
    """True if a ``synthetic`` column marks any row as synthetic."""
    if "synthetic" not in results.frame.columns:
        return False
    return any(_truthy(v) for v in results.frame["synthetic"])


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    return bool(pd.notna(value) and value)


def confidence_report(
    results: EvalResults,
    *,
    title: str = "leaderboard",
    level: float = 0.95,
    n_boot: int = 2000,
    seed: int | None = 0,
    ambiguous: Sequence[str] = AMBIGUOUS,
    status_col: str = "status",
    source: str | None = None,
    outcome: str | None = None,
    rank_method: str = "fixed-se",
) -> str:
    """A Markdown confidence report for every entry in ``results``.

    Ranks and adjacent orderings come from :func:`evalstats.rank_confidence` on the tasks every
    entry attempted (simultaneous rank intervals at ``level`` from ``n_boot`` task-bootstrap
    replicates, seeded by ``seed``), or with ``rank_method="studentized"`` from the exploratory
    :func:`evalstats.rank_confidence_studentized`; an ordering counts as supported when its
    paired interval excludes zero. When ``results`` has a ``status_col`` column, a section from
    :func:`evalstats.policy_bounds` bounds each score over every scoring of runs with an
    ``ambiguous`` status, on the same tasks and in the same order, and names the statuses that
    are neither ``ok`` nor ambiguous. With one entry the report gives its score with a
    task-clustered t interval instead of ranks. The first line describes the input (``source``
    and ``outcome`` name its format and outcome when given; see :func:`provenance`). Rows marked
    ``synthetic`` get a label saying so.
    """
    return report_parts(
        results,
        title=title,
        level=level,
        n_boot=n_boot,
        seed=seed,
        ambiguous=ambiguous,
        status_col=status_col,
        source=source,
        outcome=outcome,
        rank_method=rank_method,
    ).markdown


@dataclass(frozen=True)
class ReportParts:
    """A confidence report's Markdown and the results it shows (see :func:`report_parts`)."""

    markdown: str
    provenance: dict[str, Any]
    synthetic: bool
    ranks: RankConfidence | None
    """The rank confidence; ``None`` for a single entry, which has nothing to rank."""
    rank_method: str
    """The rank method asked for, one of :data:`RANK_METHODS`: the one behind ``ranks``."""
    score: ScoreInterval | None
    """A single entry's score interval; ``None`` with two or more entries."""
    bounds: PolicyReport | None
    other_statuses: dict[str, int]
    cautions: tuple[str, ...]
    """The cautions the Markdown shows (see :func:`rank_cautions`)."""
    notes: tuple[str, ...]
    """The notes the Markdown shows (see :func:`rank_notes`), without ``Note: ``."""


def report_parts(
    results: EvalResults,
    *,
    title: str = "leaderboard",
    level: float = 0.95,
    n_boot: int = 2000,
    seed: int | None = 0,
    ambiguous: Sequence[str] = AMBIGUOUS,
    status_col: str = "status",
    source: str | None = None,
    outcome: str | None = None,
    rank_method: str = "fixed-se",
) -> ReportParts:
    """The report :func:`confidence_report` returns, with the results behind its verdicts.

    The arguments are those of :func:`confidence_report`; ``evalstats report --json`` reads its
    verdicts from here, so the Markdown and the JSON cannot drift apart. An unknown
    ``rank_method`` raises :class:`ValueError`, with one entry too.
    """
    _check_rank_method(rank_method)
    info = provenance(results, source=source, outcome=outcome, status_col=status_col)
    synthetic = is_synthetic(results)
    if len(results.models) == 1:
        score, bounds = entry_inputs(
            results, level=level, ambiguous=ambiguous, status_col=status_col
        )
        others = other_statuses(results, ambiguous=ambiguous, status_col=status_col)
        text = render_entry_report(
            score,
            bounds,
            title=title,
            synthetic=synthetic,
            other_statuses=others,
            provenance=info,
        )
        return ReportParts(
            markdown=text,
            provenance=info,
            synthetic=synthetic,
            ranks=None,
            rank_method=rank_method,
            score=score,
            bounds=bounds,
            other_statuses=others,
            cautions=(),
            notes=(),
        )
    ranks, bounds = report_inputs(
        results,
        level=level,
        n_boot=n_boot,
        seed=seed,
        ambiguous=ambiguous,
        status_col=status_col,
        rank_method=rank_method,
    )
    others = (
        {}
        if bounds is None
        else other_statuses(shared_results(results), ambiguous=ambiguous, status_col=status_col)
    )
    text = render_report(
        ranks,
        bounds,
        title=title,
        synthetic=synthetic,
        other_statuses=others,
        provenance=info,
        rank_method=rank_method,
    )
    return ReportParts(
        markdown=text,
        provenance=info,
        synthetic=synthetic,
        ranks=ranks,
        rank_method=rank_method,
        score=None,
        bounds=bounds,
        other_statuses=others,
        cautions=tuple(rank_cautions(ranks, bounds)),
        notes=tuple(rank_notes(ranks, rank_method)),
    )


def _pct(level: float) -> str:
    return f"{100 * level:g}%"


def _count(n: int, noun: str, plural: str | None = None) -> str:
    return f"{n} {noun if n == 1 else plural or noun + 's'}"


def _cell(name: str) -> str:
    """An entry name as a Markdown table cell (a ``|`` would end the cell)."""
    return name.replace("|", "\\|")


def _header(title: str, synthetic: bool, info: Mapping[str, Any] | None) -> list[str]:
    lines = [f"# Confidence report: {title}", ""]
    if synthetic:
        lines += [SYNTHETIC_NOTE, ""]
    if info is not None:
        lines += [provenance_line(info), ""]
    return lines


def render_report(
    ranks: RankConfidence,
    bounds: PolicyReport | None = None,
    *,
    title: str = "leaderboard",
    synthetic: bool = False,
    other_statuses: Mapping[str, int] | None = None,
    provenance: Mapping[str, Any] | None = None,
    rank_method: str = "fixed-se",
) -> str:
    """Render a rank-confidence result, and optionally policy bounds, as Markdown.

    ``synthetic=True`` adds a line saying that the rows are synthetic, not model results.
    ``other_statuses`` (see :func:`other_statuses`) names the statuses the bounds do not cover,
    and ``provenance`` (see :func:`provenance`) adds the line describing the input.
    ``rank_method`` names the method that produced ``ranks`` (one of :data:`RANK_METHODS`); the
    report names it too, and with ``studentized`` says that the method is exploratory.
    """
    _check_rank_method(rank_method)
    pct = _pct(ranks.level)
    kind = "simultaneous" if ranks.simultaneous else "marginal"
    dropped = (
        f" ({_count(ranks.dropped_tasks, 'other task')} left out)" if ranks.dropped_tasks else ""
    )
    critical = (
        ", with a studentized critical value (rank method studentized, exploratory)"
        if rank_method == "studentized"
        else ", with the preregistered fixed-standard-error critical value (rank method fixed-se)"
    )
    lines = _header(title, synthetic, provenance)
    lines += [
        f"{len(ranks.intervals)} entries on the {ranks.n_tasks} tasks every entry attempted"
        f"{dropped}; {pct} {kind} rank intervals from {ranks.n_boot} task-bootstrap replicates"
        f"{critical}.",
        "",
        "| Rank | Entry | Score | Rank interval | Could rank first |",
        "|---:|---|---:|:---:|:---:|",
    ]
    for r in sorted(ranks.intervals, key=lambda x: x.rank):
        first = "yes" if r.could_be_best else "no"
        lines.append(
            f"| {r.rank} | {_cell(r.model)} | {r.score:.3f} | {r.best_rank} to {r.worst_rank} "
            f"| {first} |"
        )
    if not ranks.simultaneous and rank_method == "fixed-se":
        lines += ["", MARGINAL_NOTE]  # the studentized method counts with each entry's own value
    for note in rank_notes(ranks, rank_method):
        lines += ["", f"Note: {note}"]
    supported = sum(1 for p in ranks.adjacent if p.supported)
    lines += [
        "",
        "## Adjacent orderings",
        "",
        f"{supported} of {len(ranks.adjacent)} adjacent orderings are supported: their paired "
        f"{pct} interval excludes zero.",
        "",
        "| Higher | Lower | Gap | Interval | Supported |",
        "|---|---|---:|:---:|:---:|",
    ]
    for p in ranks.adjacent:
        mark = "yes" if p.supported else "no"
        lines.append(
            f"| {_cell(p.higher)} | {_cell(p.lower)} | {p.difference:+.3f} | "
            f"[{p.lo:+.3f}, {p.hi:+.3f}] | {mark} |"
        )
    for caution in _conflict_cautions(ranks):
        lines += ["", caution]
    if bounds is not None:
        lines += _bounds_lines(bounds, ranks, other_statuses or {})
    return "\n".join(lines) + "\n"


def render_entry_report(
    score: ScoreInterval,
    bounds: PolicyReport | None = None,
    *,
    title: str = "leaderboard",
    synthetic: bool = False,
    other_statuses: Mapping[str, int] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> str:
    """Render the report for a single entry: its score interval and, optionally, its bounds.

    One entry has nothing to rank, so the rank and adjacent-ordering sections are left out and
    the report says so. The score's interval is cut to [0, 1], the range a score can take
    (cutting to that range never lowers coverage), and the report says when it was cut.
    """
    interval = score.interval
    lo, hi = max(0.0, interval.lo), min(1.0, interval.hi)
    cut = lo != interval.lo or hi != interval.hi
    lines = _header(title, synthetic, provenance)
    lines += [
        f"One entry on {_count(score.n_tasks, 'task')}: there is nothing to rank, so the rank "
        "intervals and adjacent orderings are left out.",
        "",
        f"| Entry | Score | {_pct(interval.level)} interval | Tasks | Runs per task |",
        "|---|---:|:---:|---:|---:|",
        f"| {_cell(score.model)} | {interval.estimate:.3f} | [{lo:.3f}, {hi:.3f}] | "
        f"{score.n_tasks} | {score.runs_per_task:g} |",
        "",
        "The interval is the task-clustered t interval (cluster_t)"
        + (
            ", cut to [0, 1], the range a score can take; cutting never lowers its coverage."
            if cut
            else "."
        ),
    ]
    if bounds is not None:
        lines += _bounds_lines(bounds, None, other_statuses or {})
    return "\n".join(lines) + "\n"


def design_note(n_tasks: int, *, simultaneous: bool = True) -> str | None:
    """A note when ``n_tasks`` is below every design in which E0 checked such rank intervals.

    E0 checked simultaneous and marginal rank intervals in different designs, so
    ``simultaneous`` picks the smallest design of that kind.
    """
    if simultaneous:
        kind, cell, smallest = "", "R-small-sim", SMALLEST_RANK_CELL_TASKS
    else:
        kind, cell, smallest = "marginal ", "R-tb2-marg", SMALLEST_MARGINAL_RANK_CELL_TASKS
    if n_tasks >= smallest:
        return None
    return (
        f"no coverage check exists for {kind}rank intervals at {_count(n_tasks, 'task')}: the "
        f"smallest {kind}rank design in E0, the simulation study that checks evalstats' "
        f"intervals (prereg/0003, cell {cell}), has {smallest} tasks."
    )


def rank_notes(ranks: RankConfidence, rank_method: str = "fixed-se") -> list[str]:
    """Notes on what no coverage check covers for rank intervals from ``rank_method``.

    With ``studentized``, the method's exploratory status (:data:`STUDENTIZED_NOTE`): no E0 cell
    checks it at any number of tasks. With ``fixed-se``, :func:`design_note` when the number of
    tasks is below every E0 design of that kind of rank interval (simultaneous or marginal, as
    ``ranks`` says), and nothing otherwise.
    """
    _check_rank_method(rank_method)
    if rank_method == "studentized":
        return [STUDENTIZED_NOTE]
    note = design_note(ranks.n_tasks, simultaneous=ranks.simultaneous)
    return [] if note is None else [note]


def rank_cautions(ranks: RankConfidence, bounds: PolicyReport | None = None) -> list[str]:
    """Cautions, as plain sentences, where a report's verdicts could be read as too strong.

    - The rank intervals order an adjacent pair whose paired interval includes zero.
    - Otherwise, with three or more entries and some rank interval narrower than all ranks: the
      bootstrap critical value is below the paired t value, so the rank intervals (simultaneous
      or marginal, as ``ranks`` says) are narrower than a single paired t interval, and an
      ordering they show between entries that are not neighbours has no paired interval checked
      here.
    - With ``bounds`` (from :func:`report_inputs`) and some run with an ambiguous status: an
      adjacent ordering whose Imbens and Manski interval excludes zero while its paired interval
      does not. The first uses a normal critical value and the second a t value, so read that
      ordering as not supported.
    """
    return [*_conflict_cautions(ranks), *_robust_cautions(ranks, bounds)]


def _t_crit(ranks: RankConfidence) -> float:
    return float(stats.t.ppf(0.5 + ranks.level / 2, df=ranks.n_tasks - 1))


def _critical_value(ranks: RankConfidence) -> str:
    """The rank intervals' critical value, named: marginal intervals have one per entry."""
    name = "the bootstrap critical value"
    if not ranks.simultaneous:  # RankConfidence.critical_value is then the largest of them
        name = "the largest of the entries' bootstrap critical values"
    return f"{name} ({ranks.critical_value:.2f})"


def _conflict_cautions(ranks: RankConfidence) -> list[str]:
    """A caution when rank intervals order a pair that its paired interval does not.

    Rank intervals, simultaneous or marginal, should be the wider ones; with few tasks the task
    bootstrap's critical value can fall below the paired t value, and the rank intervals then
    separate entries that the paired interval does not.
    """
    t_crit = _t_crit(ranks)
    narrow = ranks.critical_value < t_crit
    conflicts = [p for p in ranks.adjacent if p.supported_simultaneous and not p.supported]
    if not conflicts:
        n_models = len(ranks.intervals)
        ordered = any(r.best_rank > 1 or r.worst_rank < n_models for r in ranks.intervals)
        if narrow and n_models >= 3 and ordered:
            kind = "simultaneous" if ranks.simultaneous else "marginal"
            return [
                f"Caution: with {ranks.n_tasks} tasks {_critical_value(ranks)} is below the "
                f"paired t value ({t_crit:.2f}), so the {kind} intervals behind these ranks are "
                "narrower than a single paired t interval; an ordering they show between "
                "entries that are not neighbours has no paired interval here."
            ]
        return []
    names = ", ".join(f"{p.higher} over {p.lower}" for p in conflicts)
    those = "that ordering" if len(conflicts) == 1 else "those orderings"
    why = ""
    if narrow:
        why = (
            f" With {ranks.n_tasks} tasks {_critical_value(ranks)} is below the paired t value "
            f"({t_crit:.2f})."
        )
    return [
        f"Caution: the rank intervals order {_count(len(conflicts), 'adjacent pair')} whose "
        f"paired interval includes zero ({names}); read {those} as not supported.{why}"
    ]


def pair_verdicts(
    bounds: PolicyReport, ranks: RankConfidence | None = None
) -> list[dict[str, bool | None]]:
    """The verdicts of each adjacent pair of ``bounds``, in order.

    ``identified``: every scoring of the ambiguous runs keeps the order. ``robust``: the Imbens
    and Manski interval of the difference excludes zero. ``supported``: the pair's paired
    interval in ``ranks`` excludes zero (``None`` without such a pair). ``robust_and_supported``:
    both intervals exclude zero, the only case a report counts as holding with sampling error.
    """
    supported = {} if ranks is None else {(p.higher, p.lower): p.supported for p in ranks.adjacent}
    out: list[dict[str, bool | None]] = []
    for p in bounds.adjacent:
        s = supported.get((p.higher, p.lower))
        out.append(
            {
                "identified": p.identified,
                "robust": p.robust,
                "supported": s,
                "robust_and_supported": p.robust and s is True,
            }
        )
    return out


def _robust_cautions(ranks: RankConfidence, bounds: PolicyReport | None) -> list[str]:
    """A caution for each robust ordering whose paired interval includes zero.

    With no ambiguous runs the Imbens and Manski interval reduces to the estimate plus or minus
    a normal quantile times its standard error, while the paired interval uses the t quantile
    with one fewer degree of freedom than tasks, so with few tasks the first can exclude zero
    when the second does not. Without ambiguous runs the report states no robustness verdict, so
    there is nothing to caution about.
    """
    if bounds is None or not any(m.ambiguous_runs for m in bounds.models):
        return []
    verdicts = pair_verdicts(bounds, ranks)
    pairs = [
        p
        for p, v in zip(bounds.adjacent, verdicts, strict=True)
        if v["robust"] and v["supported"] is False
    ]
    if not pairs:
        return []
    names = ", ".join(f"{p.higher} over {p.lower}" for p in pairs)
    those = "that ordering" if len(pairs) == 1 else "those orderings"
    z = float(stats.norm.ppf(0.5 + bounds.level / 2))
    return [
        f"Caution: the Imbens and Manski interval excludes zero for "
        f"{_count(len(pairs), 'adjacent ordering')} whose paired interval includes zero "
        f"({names}); read {those} as not supported. With {ranks.n_tasks} tasks the Imbens and "
        f"Manski interval uses a normal critical value (at most {z:.2f}) and the paired interval "
        f"a t value ({_t_crit(ranks):.2f})."
    ]


def _others_sentence(others: Mapping[str, int]) -> str:
    total = sum(others.values())
    listed = ", ".join(f"{k} {v}" for k, v in others.items())
    has = "has" if total == 1 else "have"
    return (
        f"{_count(total, 'run')} {has} a status that is neither ok nor ambiguous ({listed}): "
        "they are scored as recorded, and no bound here covers them. To bound them, name their "
        "statuses as ambiguous (--ambiguous on the command line)."
        + (f" {NO_STATUS_HINT}" if MISSING_STATUS in others else "")
    )


def _bounds_lines(
    bounds: PolicyReport, ranks: RankConfidence | None, others: Mapping[str, int]
) -> list[str]:
    statuses = ", ".join(bounds.ambiguous) or "none"
    lines = ["", "## Ambiguous runs", ""]
    if not any(m.ambiguous_runs for m in bounds.models):
        text = f"No run on these tasks has an ambiguous status ({statuses})"
        if not others:
            return [*lines, f"{text}, so no score here depends on how such runs are scored."]
        return [*lines, f"{text}. {_others_sentence(others)}"]
    pct = _pct(bounds.level)
    if ranks is None:
        text = (
            f"Runs with an ambiguous status ({statuses}) can be scored more than one way; the "
            "score's bounds cover every way."
        )
    else:
        verdicts = pair_verdicts(bounds, ranks)
        held = sum(1 for v in verdicts if v["identified"])
        robust = sum(1 for v in verdicts if v["robust_and_supported"])
        text = (
            f"Runs with an ambiguous status ({statuses}) can be scored more than one way; each "
            "score's bounds cover every way, on the same tasks as the ranking. "
            f"{held} of {len(bounds.adjacent)} adjacent orderings hold under every way before "
            f"sampling error, and {robust} also with it (their {pct} Imbens and Manski interval "
            "and their paired interval both exclude zero; the Imbens and Manski interval has no "
            "coverage check of its own)."
        )
    lines += [
        text,
        "",
        "| Entry | As scored | Bounds | Ambiguous runs |",
        "|---|---:|:---:|---:|",
    ]
    for m in bounds.models:
        lines.append(
            f"| {_cell(m.model)} | {m.scores['as_scored']:.3f} | [{m.lower:.3f}, {m.upper:.3f}] "
            f"| {m.ambiguous_runs} |"
        )
    if others:
        lines += ["", _others_sentence(others)]
    if ranks is not None:
        for caution in _robust_cautions(ranks, bounds):
            lines += ["", caution]
    return lines
