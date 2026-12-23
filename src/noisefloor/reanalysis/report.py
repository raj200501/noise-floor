"""Leaderboard confidence reports (``docs/leaderboards/<board>.md``), generated from artifacts.

Every number in a report is read from ``artifacts/e2/<board>/results.json`` and
``manifest.json``; nothing is typed by hand. Wording is neutral: the report states
which orderings are and are not statistically supported and never explains why an
entry scored as it did. A report opens with how to read it, including what its intervals
and bounds do not cover (the pairs' intervals are not adjusted for multiplicity, the rank
intervals can under-cover tied entries, and the policy bounds take the recorded runs at face
value), then its summary and the board's gap figure (drawn by ``python -m
noisefloor.report``). It defines its scores in plain words and ends with the entries and
source rows it leaves out, as the artifacts store them.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
TITLES = {
    "tb2": "Terminal-Bench 2.0 submissions",
    "epoch-swebench": "SWE-bench Verified (Epoch AI Benchmarking Hub)",
}
# Each reference scoring rule (results.json "reference_policy") in plain words.
POLICY_GLOSS = {
    "as_scored": "each trial is scored by its recorded reward, and a trial with no reward "
    "counts as a failure, as on the board",
    "drop infra_error samples (prereg/0002)": "samples that ended in an infrastructure error "
    "leave the denominator, as in Epoch's published rule, while samples that a limit ended or "
    "that were flagged keep their recorded score",
}
# Where a board's own scoring of the runs the bounds call ambiguous differs from the bounds,
# in plain words (the status mapping is documented in noisefloor.reanalysis.tb2).
AMBIGUOUS_NOTE = {
    "tb2": "On this board a trial counts as ambiguous when it ended in an exception or has no "
    "reward: every timeout, agent timeouts included, and every other exception, agent process "
    "errors included. The board scores each of these trials by its recorded reward, and one "
    "with no reward as a failure; the bounds let each count anywhere from a failure to a "
    "success.",
}


def _f(x: Any, digits: int = 3) -> str:
    return "n/a" if x is None else f"{float(x):.{digits}f}"


def _signed(x: Any) -> str:
    return "n/a" if x is None else f"{float(x):+.3f}"


def _ranks(x: Any) -> str:
    """A number of ranks: a whole number without decimals (35), otherwise to one decimal."""
    if x is None:
        return "n/a"
    value = float(x)
    return str(int(value)) if value.is_integer() else f"{value:.1f}"


def _end(text: str) -> str:
    """``text`` with a closing period, unless it already ends with one, a '?', or a '!'."""
    return text if text.endswith((".", "?", "!")) else text + "."


def _excluded(results: Mapping[str, Any], manifest: Mapping[str, Any]) -> tuple[list[str], int]:
    """Lines listing the entries left out and the source rows not fetched, and their count.

    Both lists are rendered as the artifacts store them: ``excluded_entries`` in results.json
    (name and reason) and ``fetch_failures`` in manifest.json (row id and the error recorded
    when the data were retrieved), each sorted by name or id.
    """
    excluded = results.get("excluded_entries") or {}
    failures = sorted(manifest.get("fetch_failures") or [], key=lambda f: str(f.get("id", "")))
    lines = [f"- {name}: {_end(str(why))}" for name, why in sorted(excluded.items())]
    if failures:
        lines += [
            *([""] if lines else []),
            "Rows of the source whose logs could not be fetched when the data were retrieved, "
            "by row id, with the error recorded then:",
            "",
        ]
        lines += [f"- {f.get('id', '')}: {_end(str(f.get('error', '')))}" for f in failures]
    return lines, len(excluded) + len(failures)


def _pooled_rule(board: str, results: Mapping[str, Any]) -> str:
    """What the board's pooled score counts, in plain words (a clause after "rate,")."""
    if board == "tb2":
        unlisted = results.get("n_unlisted_trials")
        extra = (
            "; its denominator also includes trials that job totals count but do not list by "
            f"task ({unlisted} across the submissions analyzed), which the task-level analysis "
            "cannot use"
            if unlisted
            else ""
        )
        return (
            f"successes over every trial the board counts, so every trial has equal weight{extra}"
        )
    if board == "epoch-swebench":
        return (
            "the mean over every scored sample, with samples that ended in an infrastructure "
            "error left out, so every sample has equal weight"
        )
    return "its pooled success rate over runs"


def _clean_identified(q3: Mapping[str, Any]) -> int:
    """Identified adjacent orderings whose two entries have no ambiguous run.

    For such a pair every way of scoring ambiguous runs gives the same per-task differences,
    so the bounds equal the observed gap and any positive gap counts as identified.
    """
    ambiguous = {b["entry"]: b.get("ambiguous_runs") for b in q3.get("entries", [])}
    return sum(
        1
        for p in q3.get("pairs", [])
        if p.get("identified")
        and ambiguous.get(p["higher"]) == 0
        and ambiguous.get(p["lower"]) == 0
    )


def render(board: str, results: Mapping[str, Any], manifest: Mapping[str, Any]) -> str:
    """The Markdown confidence report for one board."""
    primary = results["sets"]["primary"]
    q1, q2, q3 = primary["q1"], primary["q2"], primary["q3"]
    pct = round(100 * results["sets"]["primary"]["level"])
    source = manifest.get("source_url", "")
    pin = manifest.get("revision") or f"archive sha256 {manifest.get('archive_sha256', '')}"
    policy = str(results["reference_policy"])
    gloss = POLICY_GLOSS.get(policy)
    title = TITLES.get(board, board)
    excluded, n_excluded = _excluded(results, manifest)
    lines = [
        f"# Confidence report: {title}",
        "",
        "Generated by `python -m noisefloor.reanalysis report` from "
        f"`artifacts/e2/{board}/results.json`; analysis plan `{results['prereg']}`"
        + (f", amended by `{results['amendment']}`" if results.get("amendment") else "")
        + ".",
        "",
        f"- Source: {source} ({manifest.get('license', '')}), pinned at {pin}, "
        f"retrieved {manifest.get('retrieved', '')}.",
        f"- Snapshot: `{manifest.get('snapshot', '')}` (sha256 `{manifest.get('sha256', '')}`).",
        f"- Reference scoring rule: `{policy}`" + (f", that is, {gloss}" if gloss else "") + ".",
        f"- Entries analyzed: {primary['n_entries']}"
        + (f" ({n_excluded} excluded; listed at the end)" if n_excluded else "")
        + f"; tasks used for rank intervals: {q2['n_tasks']}.",
        "",
        "## Reading this report",
        "",
        "An ordering is supported when the paired interval for the score difference, over the "
        "tasks where both entries have a scored run, excludes zero. Each pair's interval is per "
        "comparison and "
        "not adjusted for the other comparisons, so a multiplicity-adjusted reading cannot "
        "support more orderings. A rank interval covers every rank the entry could hold given "
        "the simultaneous comparisons with all other entries; only the rank intervals hold for "
        "all entries at once. Their critical value treats each pairwise standard error as "
        "known, so when entries are truly tied their joint coverage can fall below the nominal "
        "level (DECISIONS.md, D-051).",
        "",
        "Policy sensitivity rescores ambiguous runs (infrastructure errors, timeouts, flagged "
        "runs) as recorded, as failures, as successes, or by dropping them: an ordering holds "
        "under every way of scoring them when it holds even in the worst case (its lower bound "
        "is above zero), and it also holds with sampling error when the confidence interval "
        "around its bounds stays above zero. The bounds assume nothing about how an ambiguous "
        "run would have scored; they do take the recorded outcome of every other run, and the "
        "source's record of which runs are ambiguous, at face value."
        + (f" {AMBIGUOUS_NOTE[board]}" if board in AMBIGUOUS_NOTE else "")
        + " The interval around a pair's bounds has no coverage check of its own.",
        "",
        "Intervals describe sampling uncertainty over tasks and runs; they say nothing about why "
        "an entry scored as it did.",
        "",
        "## Summary",
        "",
        f"- Adjacent pairs whose {pct}% paired interval excludes zero: {q1['n_supported']} of "
        f"{q1['n_pairs']} ({_f(q1['share_supported'])}); the board is "
        f"{q1['label']} by the preregistered threshold.",
        f"- Simultaneous {pct}% rank intervals: median width {_ranks(q2['median_width'])} "
        f"ranks; {q2['n_could_be_first']} entries could be first.",
    ]
    sensitivity = (
        f"- Policy sensitivity: {q3['n_identified']} of {q3['n_pairs']} adjacent orderings "
        f"{'holds' if q3['n_identified'] == 1 else 'hold'} under every way of scoring ambiguous "
        f"runs, {q3['n_robust']} also with sampling "
        f"error; {q3['ranking_changes']} of 4 scoring policies change the ranking."
    )
    clean = _clean_identified(q3)
    if clean:
        sensitivity += (
            f" {clean} of the {q3['n_identified']} compare two entries with no ambiguous run, "
            "so their bounds equal the observed gap and any positive gap holds."
        )
    lines.append(sensitivity)
    if q1["pairs"]:
        lines += [
            "",
            f"![{title}: each adjacent gap with its {pct}% paired interval; "
            f"{q1['n_supported']} of {q1['n_pairs']} exclude zero]"
            f"(../figures/e2-{board}-gaps.svg)",
            "",
            f"Each row of the figure is the gap between neighboring entries with its {pct}% "
            "paired interval; the ordering is supported where the interval excludes zero. Each "
            f"entry's score with its interval: [e2-{board}-scores.svg]"
            f"(../figures/e2-{board}-scores.svg).",
        ]
    lines += [
        "",
        "## Entries",
        "",
        f"| Rank | Entry | Score [{pct}% CI] | Rank interval | Board pooled score |",
        "|---:|---|---|---|---:|",
    ]
    intervals = {r["entry"]: r for r in q2["intervals"]}
    for i, e in enumerate(primary["entries"], 1):
        r = intervals.get(e["entry"], {})
        lines.append(
            f"| {i} | {e['entry']} | {_f(e['score'])} [{_f(e['lo'])}, {_f(e['hi'])}] | "
            f"[{r.get('best', 'n/a')}, {r.get('worst', 'n/a')}] | {_f(e.get('pooled_score'))} |"
        )
    pooled = [e for e in primary["entries"] if e.get("pooled_score") is not None]
    differ = sum(1 for e in pooled if _f(e["score"]) != _f(e["pooled_score"]))
    agreement = (
        f"The two differ at three decimals for {differ} of {len(pooled)} entries, so this order "
        "and these numbers can differ from the public board's."
        if differ
        else "The two agree at three decimals for every entry."
    )
    lines += [
        "",
        "Score is the mean over tasks of each task's success rate, so every task has equal "
        "weight; the analysis uses it, and entries are ordered by it. Board pooled score "
        f"is the board's own rate, {_pooled_rule(board, results)}."
        + (f" {agreement}" if pooled else ""),
    ]
    lines += [
        "",
        "## Adjacent pairs",
        "",
        f"| Higher | Lower | Difference [{pct}% CI] | Supported |",
        "|---|---|---|---|",
    ]
    for p in q1["pairs"]:
        lines.append(
            f"| {p['higher']} | {p['lower']} | {_signed(p['difference'])} "
            f"[{_signed(p['lo'])}, {_signed(p['hi'])}] | {'yes' if p['supported'] else 'no'} |"
        )
    lines += [
        "",
        "## Policy bounds",
        "",
        "Scores when ambiguous runs (infrastructure errors, timeouts, flagged runs) are kept as "
        "recorded, counted as failures, counted as successes, or dropped, and the worst-case "
        f"bounds with their {pct}% interval." + _as_recorded_note(primary, policy),
        "",
        "| Entry | As recorded | Fail | Success | Exclude | Bounds | Interval |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for b in q3["entries"]:
        lines.append(
            f"| {b['entry']} | {_f(b['score_as_scored'])} | {_f(b['score_fail'])} | "
            f"{_f(b['score_success'])} | {_f(b['score_exclude'])} | "
            f"[{_f(b['lower'])}, {_f(b['upper'])}] | [{_f(b['ci_lo'])}, {_f(b['ci_hi'])}] |"
        )
    if excluded:
        lines += ["", "## Excluded entries", "", *excluded]
    lines.append("")
    return "\n".join(lines)


def _as_recorded_note(primary: Mapping[str, Any], policy: str) -> str:
    """How the policy table's As recorded column relates to the Entries table's score.

    Under the ``as_scored`` reference rule they are the same scoring; under another rule
    (Epoch's drops samples that ended in an infrastructure error) they differ for entries with
    such runs. The count compares both at three decimals, as the tables print them.
    """
    scores = {e["entry"]: e["score"] for e in primary["entries"]}
    compared = [b for b in primary["q3"].get("entries", []) if b["entry"] in scores]
    if not compared:
        return ""
    differ = sum(1 for b in compared if _f(scores[b["entry"]]) != _f(b["score_as_scored"]))
    head = (
        "As recorded is the reference rule, the one the Entries table uses"
        if policy == "as_scored"
        else "As recorded keeps every ambiguous run's recorded outcome, while the Entries table "
        "uses the reference rule above"
    )
    tail = (
        f"the two differ at three decimals for {differ} of {len(compared)} entries"
        if differ
        else "the two agree at three decimals for every entry"
    )
    return f" {head}; {tail}."


def _root(repo: Path | None) -> Path:
    return REPO if repo is None else repo


def boards_with_artifacts(repo: Path | None = None) -> list[str]:
    """Boards whose ``results.json`` and ``manifest.json`` are both banked."""
    base = _root(repo) / "artifacts" / "e2"
    return sorted(
        p.parent.name for p in base.glob("*/results.json") if (p.parent / "manifest.json").exists()
    )


def render_banked(board: str, repo: Path | None = None) -> str:
    """The report ``render`` makes of a board's banked ``results.json`` and ``manifest.json``."""
    base = _root(repo) / "artifacts" / "e2" / board
    results = json.loads((base / "results.json").read_text())
    manifest = json.loads((base / "manifest.json").read_text())
    return render(board, results, manifest)


def stale_reports(boards: Sequence[str] | None = None, *, repo: Path | None = None) -> list[str]:
    """Each report that differs from what ``render`` makes of its artifacts, with the reason.

    Nothing is written. With ``boards`` left out, every board with banked artifacts is checked,
    and a report in ``docs/leaderboards/`` that no banked results make is listed too.
    """
    root = _root(repo)
    names = boards_with_artifacts(root) if boards is None else list(boards)
    found: list[str] = []
    for board in names:
        path = root / "docs" / "leaderboards" / f"{board}.md"
        if not path.exists():
            found.append(f"docs/leaderboards/{board}.md: missing")
        elif path.read_text() != render_banked(board, root):
            found.append(f"docs/leaderboards/{board}.md: differs from what the artifacts give now")
    folder = root / "docs" / "leaderboards"
    if boards is None and folder.exists():
        found += [
            f"docs/leaderboards/{p.name}: no banked results make it"
            for p in sorted(folder.glob("*.md"))
            if p.stem not in names
        ]
    return found


def write_reports(boards: tuple[str, ...], *, repo: Path | None = None) -> list[Path]:
    """Render and write the reports for the given boards."""
    root = _root(repo)
    paths = []
    for board in boards:
        path = root / "docs" / "leaderboards" / f"{board}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_banked(board, root))
        paths.append(path)
    return paths
