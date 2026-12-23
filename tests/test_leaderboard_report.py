"""Leaderboard confidence reports rendered from synthetic results (mock data, not model results)."""

import json
from pathlib import Path

from noisefloor.reanalysis import report

MANIFEST = {
    "source_url": "u",
    "revision": "r",
    "license": "L",
    "snapshot": "s",
    "sha256": "h",
    "retrieved": "d",
}
NAMES = ("a", "b", "c")
SCORES = (0.5, 0.4, 0.2)


def results(
    *,
    policy: str = "as_scored",
    ambiguous: tuple[int, int, int] = (0, 0, 3),
    identified: tuple[bool, bool] = (True, True),
    pooled: tuple[float | None, ...] = SCORES,
    pairs: bool = True,
    **extra: object,
) -> dict:
    """A synthetic results.json for three entries (mock data)."""
    entries = [
        {"entry": n, "score": s, "lo": s - 0.1, "hi": s + 0.1, "n_tasks": 10, "pooled_score": p}
        for n, s, p in zip(NAMES, SCORES, pooled, strict=True)
    ]
    q1_pairs = [
        {
            "higher": NAMES[i],
            "lower": NAMES[i + 1],
            "difference": SCORES[i] - SCORES[i + 1],
            "lo": 0.01,
            "hi": 0.2,
            "supported": True,
        }
        for i in range(2)
    ]
    keys = ("score_as_scored", "score_fail", "score_success", "score_exclude", "lower", "upper")
    q3_entries = [
        {"entry": n, "ambiguous_runs": a, **dict.fromkeys(keys, 0.3), "ci_lo": 0.2, "ci_hi": 0.4}
        for n, a in zip(NAMES, ambiguous, strict=True)
    ]
    q3_pairs = [
        {"higher": NAMES[i], "lower": NAMES[i + 1], "identified": identified[i], "robust": False}
        for i in range(2)
    ]
    return {
        "prereg": "prereg/0001-x.md",
        "reference_policy": policy,
        "excluded_entries": {},
        **extra,
        "sets": {
            "primary": {
                "level": 0.95,
                "n_entries": 3,
                "entries": entries,
                "q1": {
                    "n_pairs": 2,
                    "n_supported": 2,
                    "share_supported": 1.0,
                    "label": "mostly resolved",
                    "pairs": q1_pairs if pairs else [],
                },
                "q2": {
                    "n_tasks": 10,
                    "median_width": 1.0,
                    "n_could_be_first": 1,
                    "intervals": [{"entry": n, "best": 1, "worst": 2} for n in NAMES],
                },
                "q3": {
                    "n_pairs": 2,
                    "n_identified": sum(identified),
                    "n_robust": 0,
                    "ranking_changes": 0,
                    "entries": q3_entries,
                    "pairs": q3_pairs,
                },
            }
        },
    }


def test_report_opens_with_its_reading_guide_then_summary_and_figure() -> None:
    md = report.render("tb2", results(), MANIFEST)
    order = [
        md.index("## Reading this report"),
        md.index("## Summary"),
        md.index("](../figures/e2-tb2-gaps.svg)"),
        md.index("[e2-tb2-scores.svg](../figures/e2-tb2-scores.svg)"),
        md.index("## Entries"),
        md.index("## Adjacent pairs"),
    ]
    assert order == sorted(order)
    assert "2 of 2 exclude zero](../figures/e2-tb2-gaps.svg)" in md
    assert "\u2014" not in md and md.endswith("\n")
    no_pairs = report.render("tb2", results(pairs=False), MANIFEST)
    assert "../figures/" not in no_pairs  # no adjacent pairs, no gap figure


def test_reference_rule_reads_in_plain_words() -> None:
    md = report.render("tb2", results(), MANIFEST)
    assert (
        "- Reference scoring rule: `as_scored`, that is, each trial is scored by its recorded "
        "reward, and a trial with no reward counts as a failure, as on the board." in md
    )
    epoch = report.render(
        "epoch-swebench", results(policy="drop infra_error samples (prereg/0002)"), MANIFEST
    )
    assert "samples that ended in an infrastructure error leave the denominator" in epoch
    other = report.render("tb2", results(policy="custom"), MANIFEST)
    assert "- Reference scoring rule: `custom`.\n" in other


def test_summary_counts_identified_pairs_with_no_ambiguous_run() -> None:
    md = report.render("epoch-swebench", results(ambiguous=(0, 0, 3)), MANIFEST)
    assert (
        "1 of the 2 compare two entries with no ambiguous run, so their bounds equal the "
        "observed gap and any positive gap holds." in md
    )
    assert "2 of 2 adjacent orderings hold under" in md
    both = report.render("x", results(ambiguous=(0, 0, 0)), MANIFEST)
    assert "2 of the 2 compare two entries with no ambiguous run" in both
    one = report.render("x", results(ambiguous=(0, 0, 0), identified=(True, False)), MANIFEST)
    assert "1 of 2 adjacent orderings holds under" in one and "1 of the 1 compare" in one
    none = report.render("tb2", results(ambiguous=(1, 2, 3)), MANIFEST)
    assert "no ambiguous run" not in none  # the clause appears only where it applies
    unidentified = report.render(
        "x", results(ambiguous=(0, 0, 0), identified=(False, False)), MANIFEST
    )
    assert "no ambiguous run" not in unidentified


def test_entries_note_explains_score_and_pooled_score() -> None:
    md = report.render("tb2", results(pooled=(0.5, 0.45, 0.2), n_unlisted_trials=7), MANIFEST)
    assert "Score is the mean over tasks of each task's success rate" in md
    assert "successes over every trial the board counts, so every trial has equal weight" in md
    assert "(7 across the submissions analyzed)" in md
    assert "The two differ at three decimals for 1 of 3 entries" in md
    assert md.index("Score is the mean") > md.index("| 3 | c |")  # under the Entries table
    epoch = report.render("epoch-swebench", results(), MANIFEST)
    assert "the mean over every scored sample" in epoch and "(7 across" not in epoch
    assert "The two agree at three decimals for every entry." in epoch
    plain = report.render("tb2", results(), MANIFEST)
    assert "do not list by task" not in plain  # no unlisted trials, no clause about them
    other = report.render("x", results(pooled=(None, None, None)), MANIFEST)
    assert "its pooled success rate over runs." in other and "The two" not in other


def write_board(root: Path, board: str, *, manifest: bool = True) -> None:
    base = root / "artifacts" / "e2" / board
    base.mkdir(parents=True)
    (base / "results.json").write_text(json.dumps(results()))
    if manifest:
        (base / "manifest.json").write_text(json.dumps(MANIFEST))


def test_stale_reports_list_what_a_write_would_change(tmp_path: Path) -> None:
    write_board(tmp_path, "tb2")
    write_board(tmp_path, "epoch-swebench")
    write_board(tmp_path, "half", manifest=False)  # not banked without its manifest
    assert report.boards_with_artifacts(tmp_path) == ["epoch-swebench", "tb2"]
    assert report.stale_reports(repo=tmp_path) == [
        "docs/leaderboards/epoch-swebench.md: missing",
        "docs/leaderboards/tb2.md: missing",
    ]
    paths = report.write_reports(("tb2", "epoch-swebench"), repo=tmp_path)
    assert [p.name for p in paths] == ["tb2.md", "epoch-swebench.md"]
    assert report.stale_reports(repo=tmp_path) == []
    paths[0].write_text("# edited\n")
    (tmp_path / "docs" / "leaderboards" / "old.md").write_text("# left over\n")
    before = {p.name: p.read_text() for p in paths[0].parent.iterdir()}
    assert report.stale_reports(repo=tmp_path) == [
        "docs/leaderboards/tb2.md: differs from what the artifacts give now",
        "docs/leaderboards/old.md: no banked results make it",
    ]
    assert report.stale_reports(["epoch-swebench"], repo=tmp_path) == []
    assert {p.name: p.read_text() for p in paths[0].parent.iterdir()} == before  # unchanged


def test_rank_width_prints_a_whole_number_without_decimals() -> None:
    whole = results()
    whole["sets"]["primary"]["q2"]["median_width"] = 35.0
    assert "median width 35 ranks;" in report.render("tb2", whole, MANIFEST)
    half = results()
    half["sets"]["primary"]["q2"]["median_width"] = 20.5  # a median of an even count of widths
    assert "median width 20.5 ranks;" in report.render("tb2", half, MANIFEST)
    assert report._ranks(None) == "n/a" and report._ranks(3) == "3"


FAILURES = [
    {
        "id": "Zz9",
        "url": "https://example.org/Zz9.eval",
        "error": "https://example.org/Zz9.eval: HTTP 403",
    },
    {"id": "abc", "error": "no log link"},
]


def test_excluded_rows_include_the_rows_whose_logs_were_not_fetched() -> None:
    manifest = {**MANIFEST, "fetch_failures": FAILURES}
    md = report.render("epoch-swebench", results(), manifest)
    section = md[md.index("## Excluded entries") :]
    assert "logs could not be fetched when the data were retrieved" in section
    assert "- Zz9: https://example.org/Zz9.eval: HTTP 403.\n- abc: no log link.\n" in section
    assert "- Entries analyzed: 3 (2 excluded; listed at the end); tasks used" in md
    both = report.render(
        "tb2", results(excluded_entries={"x": "removed by the maintainers"}), manifest
    )
    section = both[both.index("## Excluded entries") :]
    assert section.index("- x: removed by the maintainers.") < section.index("- Zz9:")
    assert "(3 excluded; listed at the end)" in both
    plain = report.render("tb2", results(), {**MANIFEST, "fetch_failures": []})
    assert "## Excluded entries" not in plain and "excluded; listed" not in plain
    dotted = report.render("tb2", results(excluded_entries={"y": "ends with a period."}), MANIFEST)
    assert "- y: ends with a period.\n" in dotted  # no doubled period


def test_reading_guide_states_what_the_intervals_and_bounds_do_not_cover() -> None:
    md = report.render("epoch-swebench", results(), MANIFEST)
    guide = md[md.index("## Reading this report") : md.index("## Summary")]
    for text in (
        "Each pair's interval is per comparison and not adjusted for the other comparisons",
        "only the rank intervals hold for all entries at once",
        "treats each pairwise standard error as known",
        "when entries are truly tied their joint coverage can fall below the nominal level",
        "(DECISIONS.md, D-051)",
        "The bounds assume nothing about how an ambiguous run would have scored",
        "The interval around a pair's bounds has no coverage check of its own.",
    ):
        assert text in guide, text
    assert "agent timeouts included" not in md  # the timeout note is the TB2 board's
    tb2 = report.render("tb2", results(), MANIFEST)
    guide = tb2[tb2.index("## Reading this report") : tb2.index("## Summary")]
    assert "every timeout, agent timeouts included" in guide
    assert "The board scores each of these trials by its recorded reward" in guide
    assert "\u2014" not in tb2


def test_policy_table_says_how_as_recorded_relates_to_the_entries_score() -> None:
    same = results()
    for b, s in zip(same["sets"]["primary"]["q3"]["entries"], SCORES, strict=True):
        b["score_as_scored"] = s
    md = report.render("tb2", same, MANIFEST)
    assert (
        "As recorded is the reference rule, the one the Entries table uses; the two agree at "
        "three decimals for every entry." in md
    )
    epoch = results(policy="drop infra_error samples (prereg/0002)")
    for b, s in zip(epoch["sets"]["primary"]["q3"]["entries"], (0.5, 0.4, 0.19), strict=True):
        b["score_as_scored"] = s
    md = report.render("epoch-swebench", epoch, MANIFEST)
    assert (
        "As recorded keeps every ambiguous run's recorded outcome, while the Entries table uses "
        "the reference rule above; the two differ at three decimals for 1 of 3 entries." in md
    )
    assert md.index("As recorded keeps") < md.index("| Entry | As recorded |")


def test_reports_use_american_spelling() -> None:
    md = report.render("tb2", results(), MANIFEST)
    assert "gap between neighboring entries" in md and "neighbour" not in md
