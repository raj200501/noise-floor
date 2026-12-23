"""Confidence reports for a leaderboard: which of its orderings the data support.

:func:`confidence_report` turns one row per run into a Markdown report (``evalstats report``
on the command line). It opens with a line describing the input (where the outcomes come from,
runs per task, run statuses, and the evalstats version), then gives each entry's score with a
simultaneous rank interval, each adjacent ordering with its paired interval and whether the
data support it, and a caution wherever two of these verdicts disagree. When the rows carry a
``status`` column (the harness adapters in :mod:`evalstats.adapters` add one), a section bounds
each score over every way of scoring runs that ended in timeouts, infrastructure errors, or
flags, and names, with their counts, the statuses that are neither ``ok`` nor ambiguous: such
runs are scored as recorded and no bound covers them. Every section uses the tasks every entry
attempted, and the bounds follow the ranking's order, so a pair of neighbours is the same pair
in each section. With a single entry there is nothing to rank: the report gives its score with
a task-clustered interval, and its bounds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
from scipy import stats

from evalstats.bounds import AMBIGUOUS, PolicyReport, policy_bounds
from evalstats.compare import ScoreInterval, score_interval
from evalstats.rank import RankConfidence, rank_confidence
from evalstats.schema import EvalResults

SYNTHETIC_NOTE = "**Synthetic data.** The rows are marked synthetic; these are not model results."
OK = "ok"
MISSING_STATUS = "(missing)"
"""How a run with no status value is named in status counts."""
SMALLEST_RANK_CELL_TASKS = 40
"""Tasks in the smallest rank-interval design of E0 (cell ``R-small-sim``, ``prereg/0003``).

A design value, not a result: E0's simulations checked the coverage of the rank intervals only
in designs with at least this many tasks.
"""
MARGINAL_NOTE = (
    "Note: marginal rank intervals have a known issue (N2): an entry's best rank is judged with "
    "other entries' critical values instead of its own. The fix waits until after the E1 "
    "analysis; simultaneous intervals are not affected."
)
SOURCE_NAMES = {"table": "a results table", "inspect": "Inspect AI logs", "harbor": "a Harbor job"}


def _statuses(ambiguous: Sequence[str]) -> tuple[str, ...]:
    """The ambiguous statuses as a tuple (a bare string is one status, not its letters)."""
    return (ambiguous,) if isinstance(ambiguous, str) else tuple(ambiguous)


def shared_results(results: EvalResults) -> EvalResults:
    """The rows on the tasks every entry attempted (the tasks the ranking uses)."""
    shared = results.score_matrix().dropna(axis=0, how="any").index
    return results.subset(tasks=list(shared))


def report_inputs(
    results: EvalResults,
    *,
    level: float = 0.95,
    n_boot: int = 2000,
    seed: int | None = 0,
    ambiguous: Sequence[str] = AMBIGUOUS,
    status_col: str = "status",
) -> tuple[RankConfidence, PolicyReport | None]:
    """The rank confidence and the policy bounds that :func:`confidence_report` renders.

    The bounds are ``None`` when ``results`` has no ``status_col`` column. Otherwise they treat
    the ``ambiguous`` statuses as ambiguous, use the tasks every entry attempted (the tasks the
    ranking uses), and follow the ranking's order. Needs at least two entries.
    """
    ranks = rank_confidence(results, level=level, n_boot=n_boot, seed=seed)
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
    value counts as ``"(missing)"``. Empty when ``results`` has no ``status_col`` column.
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
    """Value counts as a plain dict, most frequent first, ties by name; NaN as missing."""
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

    ``source`` names the input format (``table``, ``inspect``, or ``harbor``) and ``outcome``
    where the outcomes come from (a column, a scorer, or a reward key), when known. Runs per
    task count the runs of each entry on each task; status counts cover every row.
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
) -> str:
    """A Markdown confidence report for every entry in ``results``.

    Ranks and adjacent orderings come from :func:`evalstats.rank_confidence` on the tasks every
    entry attempted (simultaneous rank intervals at ``level`` from ``n_boot`` task-bootstrap
    replicates, seeded by ``seed``); an ordering counts as supported when its paired interval
    excludes zero. When ``results`` has a ``status_col`` column, a section from
    :func:`evalstats.policy_bounds` bounds each score over every scoring of runs with an
    ``ambiguous`` status, on the same tasks and in the same order, and names the statuses that
    are neither ``ok`` nor ambiguous. With one entry the report gives its score with a
    task-clustered t interval instead of ranks. The first line describes the input (``source``
    and ``outcome`` name its format and outcome when given; see :func:`provenance`). Rows marked
    ``synthetic`` get a label saying so.
    """
    info = provenance(results, source=source, outcome=outcome, status_col=status_col)
    synthetic = is_synthetic(results)
    if len(results.models) == 1:
        score, bounds = entry_inputs(
            results, level=level, ambiguous=ambiguous, status_col=status_col
        )
        others = other_statuses(results, ambiguous=ambiguous, status_col=status_col)
        return render_entry_report(
            score,
            bounds,
            title=title,
            synthetic=synthetic,
            other_statuses=others,
            provenance=info,
        )
    ranks, bounds = report_inputs(
        results,
        level=level,
        n_boot=n_boot,
        seed=seed,
        ambiguous=ambiguous,
        status_col=status_col,
    )
    others = (
        {}
        if bounds is None
        else other_statuses(shared_results(results), ambiguous=ambiguous, status_col=status_col)
    )
    return render_report(
        ranks, bounds, title=title, synthetic=synthetic, other_statuses=others, provenance=info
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
) -> str:
    """Render a rank-confidence result, and optionally policy bounds, as Markdown.

    ``synthetic=True`` adds a line saying that the rows are synthetic, not model results.
    ``other_statuses`` (see :func:`other_statuses`) names the statuses the bounds do not cover,
    and ``provenance`` (see :func:`provenance`) adds the line describing the input.
    """
    pct = _pct(ranks.level)
    kind = "simultaneous" if ranks.simultaneous else "marginal"
    dropped = (
        f" ({_count(ranks.dropped_tasks, 'other task')} left out)" if ranks.dropped_tasks else ""
    )
    lines = _header(title, synthetic, provenance)
    lines += [
        f"{len(ranks.intervals)} entries on the {ranks.n_tasks} tasks every entry attempted"
        f"{dropped}; {pct} {kind} rank intervals from {ranks.n_boot} task-bootstrap replicates.",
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
    if not ranks.simultaneous:
        lines += ["", MARGINAL_NOTE]
    note = design_note(ranks.n_tasks)
    if note is not None:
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


def design_note(n_tasks: int) -> str | None:
    """A note when ``n_tasks`` is below every design in which E0 checked rank intervals."""
    if n_tasks >= SMALLEST_RANK_CELL_TASKS:
        return None
    return (
        f"no coverage check exists for rank intervals at {_count(n_tasks, 'task')}: the "
        "smallest rank design in E0, the simulation study that checks evalstats' intervals "
        f"(prereg/0003, cell R-small-sim), has {SMALLEST_RANK_CELL_TASKS} tasks."
    )


def rank_cautions(ranks: RankConfidence, bounds: PolicyReport | None = None) -> list[str]:
    """Cautions, as plain sentences, where a report's verdicts could be read as too strong.

    - The rank intervals order an adjacent pair whose paired interval includes zero.
    - Otherwise, with three or more entries and some rank interval narrower than all ranks: the
      bootstrap critical value is below the paired t value, so the simultaneous intervals behind
      the ranks are narrower than a single paired t interval, and an ordering they show between
      entries that are not neighbours has no paired interval checked here.
    - With ``bounds`` (from :func:`report_inputs`) and some run with an ambiguous status: an
      adjacent ordering whose Imbens and Manski interval excludes zero while its paired interval
      does not. The first uses a normal critical value and the second a t value, so read that
      ordering as not supported.
    """
    return [*_conflict_cautions(ranks), *_robust_cautions(ranks, bounds)]


def _t_crit(ranks: RankConfidence) -> float:
    return float(stats.t.ppf(0.5 + ranks.level / 2, df=ranks.n_tasks - 1))


def _conflict_cautions(ranks: RankConfidence) -> list[str]:
    """A caution when rank intervals order a pair that its paired interval does not.

    Simultaneous intervals should be the wider ones; with few tasks the task bootstrap's
    critical value can fall below the paired t value, and the rank intervals then separate
    entries that the paired interval does not.
    """
    t_crit = _t_crit(ranks)
    narrow = ranks.critical_value < t_crit
    conflicts = [p for p in ranks.adjacent if p.supported_simultaneous and not p.supported]
    if not conflicts:
        n_models = len(ranks.intervals)
        ordered = any(r.best_rank > 1 or r.worst_rank < n_models for r in ranks.intervals)
        if narrow and n_models >= 3 and ordered:
            return [
                f"Caution: with {ranks.n_tasks} tasks the bootstrap critical value "
                f"({ranks.critical_value:.2f}) is below the paired t value ({t_crit:.2f}), so "
                "the simultaneous intervals behind these ranks are narrower than a single paired "
                "t interval; an ordering they show between entries that are not neighbours has "
                "no paired interval here."
            ]
        return []
    names = ", ".join(f"{p.higher} over {p.lower}" for p in conflicts)
    those = "that ordering" if len(conflicts) == 1 else "those orderings"
    why = ""
    if narrow:
        why = (
            f" With {ranks.n_tasks} tasks the bootstrap critical value "
            f"({ranks.critical_value:.2f}) is below the paired t value ({t_crit:.2f})."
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
