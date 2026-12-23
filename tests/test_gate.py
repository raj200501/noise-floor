"""evalstats.gate and evalstats.multiplicity (exploratory CI gate; synthetic data only)."""

import itertools
import math
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from evalstats import EvalResults, SchemaError, paired_difference, validity
from evalstats.gate import (
    EXIT_DATA_ERROR,
    EXIT_FAIL,
    EXIT_PASS,
    EXIT_USAGE_ERROR,
    PENDING_NOTE,
    GateUsageError,
    MissingTasksWarning,
    exit_code_for,
    gate,
    render_gate,
)
from evalstats.multiplicity import holm
from synth import make_results

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "docs" / "examples"


def cell(method: str, max_tasks: int, alternative: str = "more tasks") -> dict[str, object]:
    """A hypothetical failing paired cell for the validity table (not an E0 result)."""
    return {
        "function": "paired_difference",
        "method": method,
        "max_tasks": max_tasks,
        "coverage": 0.9,
        "nominal": 0.95,
        "alternative": alternative,
    }


@pytest.fixture(autouse=True)
def pinned_validity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run these tests against a fixed validity table with one stand-in cell like P-small-boot.

    E0 part 2 can add failing cells when it banks (prereg 0005 has paired cluster_t cells at 85
    tasks and mover_wilson cells at 30), which would change these tests' warnings and notes;
    test_bootstrap_is_refused_at_20_tasks_in_the_live_table reads the live table.
    """
    table = {"unsupported": {"X-small-boot": cell("bootstrap", 20, "method='cluster_t'")}}
    monkeypatch.setattr(validity, "_DATA", table)


def frame_of(rows: list[tuple[str, str, int, float]]) -> EvalResults:
    return EvalResults.from_frame(pd.DataFrame(rows, columns=["model", "task", "run", "outcome"]))


def crash_results(n_tasks: int = 60, crashed: int = 20, seed: int = 0) -> EvalResults:
    """Synthetic: the candidate copies the baseline's rows but has none on the baseline's best
    tasks, as if it crashed there (the audit's crash scenario)."""
    base = make_results(n_tasks=n_tasks, runs=3, models=("base",), p=(0.6,), seed=seed).frame
    best = base.groupby("task")["outcome"].mean().sort_values(kind="stable").index[-crashed:]
    cand = base.loc[~base["task"].isin(best)].assign(model="cand")
    return EvalResults.from_frame(pd.concat([base, cand], ignore_index=True))


def brute_force_holm(p: list[float]) -> list[float]:
    """Closed testing with Bonferroni local tests, by enumerating every subset."""
    m = len(p)
    out = []
    for i in range(m):
        worst = 0.0
        others = [j for j in range(m) if j != i]
        for size in range(m):
            for rest in itertools.combinations(others, size):
                family = (i, *rest)
                worst = max(worst, min(1.0, len(family) * min(p[j] for j in family)))
        out.append(worst)
    return out


# --- multiplicity.holm -------------------------------------------------------------------


def test_holm_matches_brute_force_closed_testing_and_statsmodels() -> None:
    from statsmodels.stats.multitest import multipletests

    rng = np.random.default_rng(0)
    for trial in range(300):
        m = int(rng.integers(1, 7))
        p = rng.uniform(0, 0.2 if trial % 2 else 1.0, size=m)
        if m > 2 and trial % 3 == 0:
            p[1] = p[0]  # ties
        got = holm(list(p))
        assert got == pytest.approx(brute_force_holm(list(p)), abs=1e-12)
        if trial < 24:  # statsmodels is slow per call; a few vectors suffice beside the above
            assert got == pytest.approx(list(multipletests(p, method="holm")[1]), abs=1e-12)


def test_holm_small_cases() -> None:
    assert holm([]) == []
    assert holm([0.2]) == [0.2]
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.6, 0.6]) == [1.0, 1.0]
    for bad in ([math.nan], [1.5], [-0.1]):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            holm(bad)


# --- the decision rule -------------------------------------------------------------------


@pytest.mark.parametrize("method", ["cluster_t", "mover_wilson"])
def test_one_candidate_fails_exactly_when_the_interval_lies_below_zero(method: str) -> None:
    outcomes = set()
    for p_cand, seed in itertools.product((0.3, 0.42, 0.5, 0.6), range(8)):
        res = make_results(n_tasks=25, runs=2, models=("cand", "base"), p=(p_cand, 0.6), seed=seed)
        result = gate(res, "base", ["cand"], method=method)
        direct = paired_difference(res, "cand", "base", method=method)
        row = result.rows[0]
        assert row.comparison == direct
        assert (result.decision == "fail") == (direct.difference.hi < 0)
        assert row.p_holm == row.p_one_sided  # Holm over one p-value changes nothing
        outcomes.add(result.decision)
    assert outcomes == {"pass", "fail"}  # the grid exercises both branches


def test_one_sided_p_is_the_paired_t_cdf() -> None:
    res = make_results(n_tasks=40, models=("cand", "base"), p=(0.5, 0.6), seed=3)
    row = gate(res, "base", "cand").rows[0]
    cmp = paired_difference(res, "cand", "base")
    assert row.p_one_sided == pytest.approx(float(stats.t.cdf(cmp.t_stat, df=cmp.n_tasks - 1)))
    # Equivalently, half the two-sided p-value in the direction of the estimate.
    half = cmp.p_value / 2
    expected = half if cmp.difference.estimate < 0 else 1 - half
    assert row.p_one_sided == pytest.approx(expected)


def test_holm_across_three_candidates_matches_brute_force() -> None:
    models = ("base", "c1", "c2", "c3")
    res = make_results(n_tasks=50, runs=2, models=models, p=(0.6, 0.45, 0.55, 0.62), seed=5)
    result = gate(res, "base", ["c1", "c2", "c3"])
    p_one = []
    for c in ("c1", "c2", "c3"):
        cmp = paired_difference(res, c, "base")
        p_one.append(float(stats.t.cdf(cmp.t_stat, df=cmp.n_tasks - 1)))
    adjusted = brute_force_holm(p_one)
    assert [r.p_one_sided for r in result.rows] == pytest.approx(p_one)
    assert [r.p_holm for r in result.rows] == pytest.approx(adjusted)
    assert [r.decision for r in result.rows] == ["fail" if a < 0.025 else "pass" for a in adjusted]
    assert result.decision == ("fail" if min(adjusted) < 0.025 else "pass")
    assert result.mode == "regression" and result.alpha_one_sided == pytest.approx(0.025)
    assert "Holm-adjusted across 3 candidates" in render_gate(result)


def test_holm_can_turn_a_one_candidate_fail_into_a_pass() -> None:
    # Synthetic data chosen so that c1's one-sided p lies between 0.025 / 3 and 0.025 (checked
    # below): gated alone, c1 fails; gated beside two candidates with no planted change, Holm
    # lifts its p-value above 0.025 and it passes.
    models = ("base", "c1", "c2", "c3")
    res = make_results(n_tasks=40, runs=2, models=models, p=(0.6, 0.5, 0.6, 0.6), seed=7)
    alone = gate(res, "base", ["c1"]).rows[0]
    assert 0.025 / 3 < alone.p_one_sided < 0.025 and alone.decision == "fail"
    together = gate(res, "base", ["c1", "c2", "c3"])
    rows = together.rows
    assert rows[0].p_one_sided == alone.p_one_sided
    assert [r.p_holm for r in rows] == pytest.approx(holm([r.p_one_sided for r in rows]))
    assert rows[0].p_holm is not None and rows[0].p_holm > 0.025 and rows[0].decision == "pass"
    # The pass says so, and the interval's bound is marked as not adjusted.
    assert rows[0].comparison.difference.hi < 0  # the unadjusted interval lies below zero
    assert all(r.p_one_sided >= 0.025 for r in rows[1:])
    text = render_gate(together)
    assert text.count("it passes only after the Holm adjustment across 3 candidates") == 1
    assert f"would fail (one-sided p {alone.p_one_sided:.3g} < 0.025)" in text
    assert "not adjusted for the 3 candidates" in text


# --- missing and extra tasks -------------------------------------------------------------


def test_crashed_tasks_count_as_failures_by_default() -> None:
    res = crash_results()
    result = gate(res, "base", ["cand"])
    row = result.rows[0]
    assert row.n_missing == 20 and row.n_candidate_only == 0
    assert result.decision == "fail" and result.exit_code == EXIT_FAIL
    assert row.comparison.n_tasks == 60 and row.comparison.unpaired_tasks_b == 0
    # The same as scoring each missing task 0 by hand.
    base_tasks = set(res.frame.loc[res.frame["model"] == "base", "task"])
    cand_tasks = set(res.frame.loc[res.frame["model"] == "cand", "task"])
    filled = pd.concat(
        [
            res.frame,
            pd.DataFrame(
                [("cand", t, "0", 0.0) for t in sorted(base_tasks - cand_tasks)],
                columns=["model", "task", "run", "outcome"],
            ),
        ],
        ignore_index=True,
    )
    by_hand = paired_difference(EvalResults.from_frame(filled), "cand", "base")
    assert row.comparison.difference == by_hand.difference
    assert row.comparison.se == by_hand.se
    # The input has no status column; the added rows are infra_error, so the policy check
    # can say whether the fail survives counting them as successes. Here it does not.
    assert row.ambiguous_runs == 20 and row.holds_if_ambiguous_succeed is False
    text = render_gate(result)
    assert "20 of the baseline's 60 tasks" in text and "missing='fail'" in text
    assert "would pass" in text


def test_missing_drop_matches_compare_and_warns() -> None:
    res = crash_results()
    with pytest.warns(MissingTasksWarning, match=r"20 of the baseline's 60 tasks"):
        result = gate(res, "base", ["cand"], missing="drop")
    row = result.rows[0]
    assert row.comparison == paired_difference(res, "cand", "base")
    assert row.comparison.unpaired_tasks_b == 20 and row.n_missing == 20
    # The candidate copies the baseline on the shared tasks: a tie, so it passes.
    assert result.decision == "pass" and row.comparison.difference.estimate == 0.0
    assert row.ambiguous_runs is None and row.holds_if_ambiguous_succeed is None


def test_missing_error_raises_and_names_the_tasks() -> None:
    res = crash_results(crashed=3)
    lacking = sorted(
        set(res.frame.loc[res.frame["model"] == "base", "task"])
        - set(res.frame.loc[res.frame["model"] == "cand", "task"])
    )
    with pytest.raises(SchemaError, match="3 of the baseline's 60 tasks") as err:
        gate(res, "base", ["cand"], missing="error")
    assert all(t in str(err.value) for t in lacking)
    assert exit_code_for(err.value) == EXIT_DATA_ERROR


def crashed_runs_results(seed: int = 0) -> EvalResults:
    """Synthetic: the candidate copies the baseline's rows, but each failing run that has a
    passing run on its task left no row, as if it crashed (the first-visit audit's case)."""
    base = make_results(n_tasks=60, runs=3, models=("base",), p=(0.6,), seed=seed).frame
    passed = base.groupby("task")["outcome"].transform("max") > 0
    cand = base.loc[(base["outcome"] > 0) | ~passed].assign(model="cand")
    return EvalResults.from_frame(pd.concat([base, cand], ignore_index=True))


def test_crashed_runs_inside_a_task_count_as_failures_by_default() -> None:
    res = crashed_runs_results()
    frame = res.frame
    runs = frame.groupby(["model", "task"]).size()
    short = {
        t: int(runs[("base", t)] - runs[("cand", t)])
        for t in frame.loc[frame["model"] == "base", "task"].unique()
        if runs[("cand", t)] < runs[("base", t)]
    }
    assert short  # the construction leaves the candidate short of runs on some tasks
    result = gate(res, "base", ["cand"])
    row = result.rows[0]
    assert row.n_missing == 0 and row.n_missing_runs == sum(short.values())
    # The same as adding a failing row for each missing run by hand: the candidate's per-task
    # means then equal the baseline's, so the gate sees a tie and passes.
    added = pd.DataFrame(
        [("cand", t, f"missing-{i}", 0.0) for t, n in short.items() for i in range(n)],
        columns=["model", "task", "run", "outcome"],
    )
    filled = EvalResults.from_frame(pd.concat([frame, added], ignore_index=True))
    by_hand = paired_difference(filled, "cand", "base")
    assert row.comparison.difference == by_hand.difference
    assert row.comparison.difference.estimate == 0.0 and result.decision == "pass"
    text = render_gate(result)
    assert f"{row.n_missing_runs} runs this candidate is short of" in text
    assert "count as failures (missing='fail')" in text


def test_missing_runs_drop_warns_and_error_raises() -> None:
    res = crashed_runs_results()
    with pytest.warns(MissingTasksWarning, match="short of the baseline's run count"):
        dropped = gate(res, "base", ["cand"], missing="drop")
    row = dropped.rows[0]
    # Without the crashed runs, the candidate looks better than the baseline it copies.
    assert row.comparison == paired_difference(res, "cand", "base")
    assert row.comparison.difference.estimate > 0 and row.n_missing_runs > 0
    assert "are not counted (missing='drop')" in render_gate(dropped)
    with pytest.raises(SchemaError, match="short of the baseline's run count") as err:
        gate(res, "base", ["cand"], missing="error")
    assert exit_code_for(err.value) == EXIT_DATA_ERROR


def test_equal_run_counts_add_nothing() -> None:
    res = make_results(n_tasks=30, models=("cand", "base"), p=(0.6, 0.6), seed=4)
    row = gate(res, "base", ["cand"]).rows[0]
    assert row.n_missing_runs == 0 and row.comparison == paired_difference(res, "cand", "base")


def test_candidate_only_tasks_are_dropped_and_counted() -> None:
    res = make_results(n_tasks=30, models=("cand", "base"), p=(0.6, 0.6), seed=2)
    extra = pd.DataFrame(
        [("cand", f"x{i}", "0", 1.0) for i in range(5)], columns=["model", "task", "run", "outcome"]
    )
    more = EvalResults.from_frame(pd.concat([res.frame, extra], ignore_index=True))
    result = gate(more, "base", ["cand"])
    row = result.rows[0]
    assert row.n_candidate_only == 5 and row.n_missing == 0
    assert "5 tasks only this candidate has are left out" in render_gate(result)
    assert row.comparison.n_tasks == 30 and row.comparison.unpaired_tasks_a == 5
    assert row.comparison.difference == paired_difference(res, "cand", "base").difference


def test_status_column_says_whether_a_fail_survives_counting_ambiguous_runs_as_successes() -> None:
    # Synthetic: the candidate's crashed runs are recorded as infra_error rows with outcome 0,
    # one per run, as the Inspect and Harbor readers write them.
    res = crash_results()
    frame = res.frame.assign(status="ok")
    base_tasks = set(frame.loc[frame["model"] == "base", "task"])
    cand_tasks = set(frame.loc[frame["model"] == "cand", "task"])
    crashed = pd.DataFrame(
        [
            ("cand", t, run, 0.0, "infra_error")
            for t in sorted(base_tasks - cand_tasks)
            for run in ("0", "1", "2")
        ],
        columns=["model", "task", "run", "outcome", "status"],
    )
    recorded = EvalResults.from_frame(pd.concat([frame, crashed], ignore_index=True))
    row = gate(recorded, "base", ["cand"]).rows[0]
    assert row.n_missing == 0 and row.n_missing_runs == 0 and row.decision == "fail"
    assert row.ambiguous_runs == 60 and row.holds_if_ambiguous_succeed is False
    # A planted regression with a few ambiguous runs: the fail stands either way.
    real = make_results(n_tasks=60, models=("cand", "base"), p=(0.3, 0.7), seed=4).frame
    real = real.assign(status=np.where(np.arange(len(real)) % 50 == 0, "timeout", "ok"))
    result = gate(EvalResults.from_frame(real), "base", ["cand"])
    row = result.rows[0]
    assert row.decision == "fail" and row.ambiguous_runs is not None and row.ambiguous_runs > 0
    assert row.holds_if_ambiguous_succeed is True
    assert "the decision stands" in render_gate(result)
    # A status column with no ambiguous run: nothing to recount, so every decision stands.
    clean = gate(EvalResults.from_frame(real.assign(status="ok")), "base", ["cand"]).rows[0]
    assert clean.ambiguous_runs == 0 and clean.holds_if_ambiguous_succeed is True


def test_a_pass_that_depends_on_the_baselines_crashes_is_flagged() -> None:
    # Synthetic: a planted regression, hidden because 30 of the baseline's successes were
    # recorded as infra errors and scored 0. Counted as successes, they restore the regression.
    res = make_results(n_tasks=60, runs=1, models=("cand", "base"), p=(0.4, 0.7), seed=0).frame
    assert gate(EvalResults.from_frame(res), "base", ["cand"]).decision == "fail"
    hit = (res["model"] == "base") & (res["outcome"] == 1.0)
    hit &= hit.cumsum() <= 30
    frame = res.assign(
        status=np.where(hit, "infra_error", "ok"), outcome=np.where(hit, 0.0, res["outcome"])
    )
    result = gate(EvalResults.from_frame(frame), "base", ["cand"])
    row = result.rows[0]
    assert row.decision == "pass" and row.ambiguous_runs == 30
    assert row.holds_if_ambiguous_succeed is False
    assert "this candidate would fail" in render_gate(result)


def test_a_flip_through_holm_names_the_adjustment() -> None:
    # Synthetic, one run per task on 60 tasks. Candidate a loses 11 of the baseline's successes
    # and wins 3 tasks (one-sided p between 0.0125 and 0.025); candidate b loses 22, each a
    # timeout. Beside b, a fails; with b's timeouts counted as successes, b ties the baseline,
    # Holm doubles a's p-value, and a passes, though a's own pair has no ambiguous run.
    rows = []
    for i in range(60):
        task, base = f"t{i:02d}", float(i < 30)
        a = 0.0 if i < 11 else float(i < 33)
        b, b_status = (0.0, "timeout") if i < 22 else (base, "ok")
        rows += [("base", task, 0, base, "ok"), ("a", task, 0, a, "ok")]
        rows.append(("b", task, 0, b, b_status))
    res = EvalResults.from_frame(
        pd.DataFrame(rows, columns=["model", "task", "run", "outcome", "status"])
    )
    result = gate(res, "base", ["a", "b"])
    a_row, b_row = result.rows
    assert 0.0125 < a_row.p_one_sided < 0.025 and a_row.decision == "fail"
    assert a_row.ambiguous_runs == 0 and a_row.holds_if_ambiguous_succeed is False
    assert b_row.ambiguous_runs == 22 and b_row.holds_if_ambiguous_succeed is False
    text = render_gate(result)
    assert "its pair has no ambiguous runs, so the change comes from the Holm adjustment" in text
    assert "(0 such runs in this pair)" not in text
    assert "this candidate would pass (22 such runs in this pair)" in text


# --- margin mode -------------------------------------------------------------------------


def test_margin_mode_boundaries() -> None:
    res = make_results(n_tasks=40, models=("cand", "base"), p=(0.6, 0.6), seed=1)
    lo = paired_difference(res, "cand", "base").difference.lo
    assert lo < 0  # the design has no supported difference either way
    at = gate(res, "base", ["cand"], margin=-lo)
    assert at.decision == "fail" and at.exit_code == EXIT_FAIL  # lo > -margin is strict
    assert gate(res, "base", ["cand"], margin=-lo - 1e-9).decision == "fail"
    above = gate(res, "base", ["cand"], margin=-lo + 1e-9)
    assert above.decision == "pass" and above.exit_code == EXIT_PASS
    assert above.mode == "margin" and above.rows[0].p_holm is None
    assert "non-inferiority" in above.rows[0].reason
    text = render_gate(above)
    assert f"the interval allows a regression up to {-lo:.4f} and rules out a larger one" in text
    assert "not adjusted" not in text  # margin mode needs no adjustment
    assert "the gate detects a regression of" not in text  # the MDE line is regression mode's
    md = render_gate(above, markdown=True)
    assert "one-sided p (vs 0)" in md  # not the test against the margin


def test_margin_mode_needs_every_candidate_and_skips_holm() -> None:
    res = make_results(
        n_tasks=80, runs=2, models=("base", "same", "worse"), p=(0.6, 0.6, 0.35), seed=7
    )
    result = gate(res, "base", ["same", "worse"], margin=0.2)
    by_name = {r.candidate: r for r in result.rows}
    assert by_name["same"].decision == "pass" and by_name["worse"].decision == "fail"
    assert result.decision == "fail"
    assert all(r.p_holm is None for r in result.rows)
    # Each candidate's decision is the unadjusted lower end against the margin.
    for name, row in by_name.items():
        lo = paired_difference(res, name, "base").difference.lo
        assert (row.decision == "pass") == (lo > -0.2)


def test_a_regression_pass_need_not_show_non_inferiority() -> None:
    res = make_results(n_tasks=40, models=("cand", "base"), p=(0.58, 0.6), seed=1)
    assert gate(res, "base", ["cand"]).decision == "pass"
    tight = gate(res, "base", ["cand"], margin=0.01)
    assert tight.decision == "fail"
    assert tight.rows[0].mde > 0.01
    assert "MDE" in render_gate(tight)


# --- what a pass says about size ---------------------------------------------------------


def test_mde_is_reported_on_a_pass() -> None:
    res = make_results(n_tasks=60, models=("cand", "base"), p=(0.6, 0.6), seed=3)
    result = gate(res, "base", ["cand"])
    row = result.rows[0]
    assert result.decision == "pass"
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
    assert row.mde == pytest.approx(z * row.comparison.se)
    text = render_gate(result)
    # A power statement, not a bound: a smaller regression can pass.
    assert f"the gate detects a regression of {row.mde:.4f} with power 0.8" in text
    assert "normal approximation" in text and "a smaller regression can pass" in text
    assert "does not rule out" not in text
    # Beside it, the bound the interval gives.
    lo = row.comparison.difference.lo
    assert lo < 0 and f"the interval allows a regression up to {-lo:.4f}" in text
    other = gate(res, "base", ["cand"], level=0.9, power=0.9)
    z = stats.norm.ppf(0.95) + stats.norm.ppf(0.9)
    assert other.rows[0].mde == pytest.approx(z * other.rows[0].comparison.se)
    other_text = render_gate(other)
    assert "with power 0.9" in other_text and "one-sided level 0.05" in other_text


def test_a_pass_with_a_negative_estimate_states_the_regression_its_interval_allows() -> None:
    # Synthetic, one run per task on 50 tasks: the candidate loses 6 tasks the baseline solves
    # and wins 3, a difference of -0.06 with standard error 0.06. It passes, and its interval
    # allows a regression larger than the MDE, so the MDE alone would understate what the data
    # allow.
    rows = []
    for i in range(50):
        base = float(i < 6 or 9 <= i < 30)
        cand = float(6 <= i < 30)
        rows += [("base", f"t{i:02d}", 0, base), ("cand", f"t{i:02d}", 0, cand)]
    result = gate(frame_of(rows), "base", ["cand"])
    row = result.rows[0]
    d = row.comparison.difference
    assert result.decision == "pass" and d.estimate == pytest.approx(-0.06)
    assert row.comparison.se == pytest.approx(0.06)
    assert -d.lo > row.mde > 0
    for out in (render_gate(result), render_gate(result, markdown=True)):
        assert f"the interval allows a regression up to {-d.lo:.4f}" in out
        assert "rules out a larger one at one-sided level 0.025" in out
        assert f"the gate detects a regression of {row.mde:.4f} with power 0.8" in out
        assert "a smaller regression can pass" in out


def test_a_pass_above_zero_says_the_interval_allows_no_regression() -> None:
    res = make_results(n_tasks=60, models=("cand", "base"), p=(0.85, 0.4), seed=1)
    result = gate(res, "base", ["cand"])
    lo = result.rows[0].comparison.difference.lo
    assert result.decision == "pass" and lo > 0
    assert f"the interval allows no regression (lower end {lo:+.4f})" in render_gate(result)


def test_mde_with_several_candidates_uses_holms_first_step() -> None:
    res = make_results(
        n_tasks=60, models=("base", "c1", "c2", "c3"), p=(0.6, 0.6, 0.61, 0.59), seed=3
    )
    for row in gate(res, "base", ["c1", "c2", "c3"]).rows:
        z = stats.norm.ppf(1 - 0.025 / 3) + stats.norm.ppf(0.8)
        assert row.mde == pytest.approx(z * row.comparison.se)


def test_zero_standard_error_is_handled_as_compare_handles_it() -> None:
    tasks = [f"t{i}" for i in range(5)]
    worse = frame_of([("base", t, 0, 1.0) for t in tasks] + [("cand", t, 0, 0.0) for t in tasks])
    row = gate(worse, "base", ["cand"]).rows[0]
    assert row.comparison.se == 0.0 and row.comparison.t_stat == -math.inf
    assert row.p_one_sided == 0.0 and row.decision == "fail"
    same = frame_of([(m, t, 0, 1.0) for m in ("base", "cand") for t in tasks])
    result = gate(same, "base", ["cand"])
    row = result.rows[0]
    assert row.comparison.t_stat == 0.0 and row.comparison.p_value == 1.0
    assert row.p_one_sided == 0.5 and row.decision == "pass" and row.mde == 0.0
    assert any("standard error is 0" in note for note in result.notes)
    text = render_gate(result)  # no claim that the gate detects a regression of size 0
    assert "the gate detects a regression of" not in text
    assert "the interval allows no regression" in text
    better = frame_of([("base", t, 0, 0.0) for t in tasks] + [("cand", t, 0, 1.0) for t in tasks])
    row = gate(better, "base", ["cand"]).rows[0]
    assert row.p_one_sided == 1.0 and row.decision == "pass"


# --- methods -----------------------------------------------------------------------------


def test_bootstrap_is_refused_at_20_tasks_in_the_live_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(validity, "_DATA", validity._load())  # the packaged table, not the pin
    assert validity.unsupported_rules()["P-small-boot"]["max_tasks"] == 20
    small = make_results(n_tasks=20, models=("cand", "base"), seed=1)
    with pytest.raises(GateUsageError, match="P-small-boot") as err:
        gate(small, "base", ["cand"], method="bootstrap")
    assert exit_code_for(err.value) == EXIT_USAGE_ERROR


def test_bootstrap_is_refused_up_to_its_cells_task_count(monkeypatch: pytest.MonkeyPatch) -> None:
    small = make_results(n_tasks=20, models=("cand", "base"), seed=1)
    with pytest.raises(GateUsageError, match="X-small-boot") as err:
        gate(small, "base", ["cand"], method="bootstrap")
    assert exit_code_for(err.value) == EXIT_USAGE_ERROR
    ok = make_results(n_tasks=21, models=("cand", "base"), seed=1)
    result = gate(ok, "base", ["cand"], method="bootstrap", n_boot=500)
    assert result.rows[0].comparison.difference.method == "bootstrap"
    assert any("paired t-test" in note for note in result.notes)
    # The refusal follows the table: a bootstrap cell at 85 tasks refuses 60.
    monkeypatch.setattr(validity, "_DATA", {"unsupported": {"X-boot-85": cell("bootstrap", 85)}})
    mid = make_results(n_tasks=60, models=("cand", "base"), seed=1)
    with pytest.raises(GateUsageError, match="X-boot-85") as err:
        gate(mid, "base", ["cand"], method="bootstrap")
    assert exit_code_for(err.value) == EXIT_USAGE_ERROR


def test_another_methods_failing_cell_warns_and_is_noted_not_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Hypothetical cells of the kinds E0 part 2 could list (not E0 results). Only bootstrap is
    # refused; another method runs with the library's warning, as it does elsewhere, and the
    # notes name the cell. The decision is the one the gate gives without the cell.
    res = make_results(n_tasks=60, models=("cand", "base"), p=(0.5, 0.6), seed=3)
    before = gate(res, "base", ["cand"])
    table = {"X-t-85": cell("cluster_t", 85), "X-mw-30": cell("mover_wilson", 30)}
    monkeypatch.setattr(validity, "_DATA", {"unsupported": table})
    with pytest.warns(validity.UnsupportedDesignWarning, match="X-t-85"):
        after = gate(res, "base", ["cand"])
    assert after.rows == before.rows and after.exit_code == before.exit_code
    flagged = [n for n in after.notes if "X-t-85" in n]
    assert len(flagged) == 1 and flagged[0].startswith("cand: method cluster_t under-covered")
    assert "this pair has 60" in flagged[0] and "prefer more tasks" in flagged[0]
    assert flagged[0] in render_gate(after) and flagged[0] in render_gate(after, markdown=True)
    assert not any("X-t-85" in n for n in before.notes)
    with warnings.catch_warnings():  # a design larger than the cell's: no warning, no note
        warnings.simplefilter("error")
        large = gate(make_results(n_tasks=86, models=("cand", "base"), seed=3), "base", "cand")
    assert not any("X-t-85" in n for n in large.notes)
    # mover_wilson: a listed cell means E0 part 2 has checked it, so the pending note gives way.
    small = make_results(n_tasks=30, models=("cand", "base"), seed=2)
    with pytest.warns(validity.UnsupportedDesignWarning, match="X-mw-30"):
        mw = gate(small, "base", ["cand"], method="mover_wilson")
    assert any("X-mw-30" in n for n in mw.notes)
    assert not any(PENDING_NOTE in n for n in mw.notes)


def test_bootstrap_refusal_counts_paired_tasks_after_dropping() -> None:
    res = crash_results(n_tasks=25, crashed=5)
    with (
        pytest.warns(MissingTasksWarning),
        pytest.raises(GateUsageError, match="20 paired tasks"),
    ):
        gate(res, "base", ["cand"], method="bootstrap", missing="drop")


def test_mover_wilson_carries_the_pending_note() -> None:
    res = make_results(n_tasks=30, models=("cand", "base"), seed=2)
    result = gate(res, "base", ["cand"], method="mover_wilson")
    assert PENDING_NOTE == "coverage check pending (E0 part 2)"
    assert any(PENDING_NOTE in note for note in result.notes)
    assert result.rows[0].comparison.difference.method == "mover_wilson"


# --- exit codes and errors ---------------------------------------------------------------


def test_exit_code_mapping() -> None:
    assert (EXIT_PASS, EXIT_DATA_ERROR, EXIT_USAGE_ERROR, EXIT_FAIL) == (0, 1, 2, 3)
    res = make_results(n_tasks=60, models=("cand", "base"), p=(0.6, 0.6), seed=3)
    passed = gate(res, "base", ["cand"])
    assert passed.decision == "pass" and passed.exit_code == 0 and passed.passed
    failed = gate(crash_results(), "base", ["cand"])
    assert failed.decision == "fail" and failed.exit_code == 3 and not failed.passed
    assert exit_code_for(GateUsageError("bad flag")) == 2
    assert exit_code_for(SchemaError("bad table")) == 1
    assert exit_code_for(FileNotFoundError("runs.csv")) == 1
    assert exit_code_for(ValueError("bad value")) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "bca"},
        {"method": "nope"},
        {"missing": "skip"},
        {"level": 1.0},
        {"level": 0.0},
        {"power": 1.0},
        {"power": 0.0},
        {"power": 0.3},
        {"margin": 0.0},
        {"margin": -0.01},
        {"margin": 1.0},
        {"margin": math.nan},
        {"n_boot": 0},
    ],
)
def test_usage_errors(kwargs: dict[str, object]) -> None:
    res = make_results(n_tasks=30, models=("cand", "base"))
    with pytest.raises(GateUsageError) as err:
        gate(res, "base", ["cand"], **kwargs)
    assert exit_code_for(err.value) == EXIT_USAGE_ERROR


@pytest.mark.parametrize(
    ("candidates", "match"),
    [([], "at least one candidate"), (["base"], "baseline"), (["cand", "cand"], "twice")],
)
def test_candidate_list_usage_errors(candidates: list[str], match: str) -> None:
    res = make_results(n_tasks=30, models=("cand", "base"))
    with pytest.raises(GateUsageError, match=match):
        gate(res, "base", candidates)


def test_data_errors() -> None:
    res = make_results(n_tasks=30, models=("cand", "base"))
    for baseline, candidates in (("nope", ["cand"]), ("base", ["cand", "nope"])):
        with pytest.raises(SchemaError, match="nope") as err:
            gate(res, baseline, candidates)
        assert exit_code_for(err.value) == EXIT_DATA_ERROR
    one = frame_of([("base", "t0", 0, 1.0), ("cand", "t0", 0, 0.0)])
    with pytest.raises(SchemaError, match="at least 2"):
        gate(one, "base", ["cand"])


def test_a_single_candidate_name_is_accepted() -> None:
    res = make_results(n_tasks=30, models=("cand", "base"))
    assert gate(res, "base", "cand").rows == gate(res, "base", ["cand"]).rows


# --- output ------------------------------------------------------------------------------


def test_render_text_and_markdown() -> None:
    res = crash_results()
    synthetic = EvalResults.from_frame(res.frame.assign(synthetic=True))
    result = gate(synthetic, "base", ["cand"])
    assert result.synthetic
    text = render_gate(result)
    assert text.startswith("evalstats gate: FAIL (exit code 3")
    assert "exploratory" in text and "synthetic" in text.lower()
    assert "no coverage check of its own" in text
    md = render_gate(result, markdown=True)
    assert md.startswith("### evalstats gate: FAIL")
    assert "| candidate |" in md and "| cand |" in md
    for out in (text, md):
        assert "\u2014" not in out
    plain = gate(res, "base", ["cand"])
    assert not plain.synthetic and "synthetic" not in render_gate(plain).lower()


def test_null_smoke_false_fail_rate() -> None:
    # A sanity check, not a validation: with no true difference, the one-sided test at 0.025
    # should fail about one dataset in forty. Synthetic data; the rate is not reported anywhere.
    rng = np.random.default_rng(2026)
    n, fails = 300, 0
    tasks = np.repeat([f"t{i:02d}" for i in range(40)], 2)
    for _ in range(n):
        p = 1 / (1 + np.exp(-(0.3 + rng.normal(0, 1, size=40))))
        rows = {
            "model": np.repeat(["base", "cand"], 80),
            "task": np.tile(tasks, 2),
            "run": np.tile([0, 1], 80),
            "outcome": (rng.random(160) < np.tile(np.repeat(p, 2), 2)).astype(float),
        }
        result = gate(EvalResults.from_frame(pd.DataFrame(rows)), "base", ["cand"])
        fails += result.decision == "fail"
    rate, mcse = fails / n, math.sqrt(0.025 * 0.975 / n)
    assert abs(rate - 0.025) <= 3 * mcse
    assert fails > 0  # the band alone would accept a gate that never fails


def no_network_prefix() -> list[str]:
    """``unshare -rn`` where the OS allows it without privileges, as G9 runs the examples."""
    if shutil.which("unshare"):
        probe = subprocess.run(["unshare", "-rn", "true"], capture_output=True, check=False)
        if probe.returncode == 0:
            return ["unshare", "-rn"]
    return []


def test_example_runs_and_says_its_data_are_synthetic() -> None:
    # tools/ship_check.py's G9 runs each example in a network namespace where it can; so does
    # this test, and where the OS allows none it runs the example as it is.
    script = EXAMPLES / "06_ci_gate.py"
    out = subprocess.run(
        [*no_network_prefix(), sys.executable, str(script)],
        cwd=EXAMPLES,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert "Synthetic data" in out.stdout and "not model results" in out.stdout
    assert "evalstats gate: FAIL" in out.stdout and "evalstats gate: PASS" in out.stdout
    assert "the interval allows a regression up to" in out.stdout
    assert "a smaller regression can pass" in out.stdout


@pytest.mark.parametrize("path", ["06_ci_gate.py", "ci-gate.yml"])
def test_the_examples_state_the_mde_as_a_power_statement(path: str) -> None:
    # The MDE is the regression the gate detects with the stated power; a smaller one can pass.
    text = " ".join((EXAMPLES / path).read_text().replace("#", " ").split())
    assert "could have missed" not in text
    assert "a smaller regression can pass" in text
    assert "the largest regression the interval allows" in text


def test_draft_workflow_is_inert_and_uses_the_gate() -> None:
    draft = EXAMPLES / "ci-gate.yml"
    text = draft.read_text()
    assert not (REPO / ".github" / "workflows" / draft.name).exists()
    assert "runs nowhere" in text
    assert "evalstats gate" in text and "--baseline" in text and "--candidate" in text
    assert "GITHUB_STEP_SUMMARY" in text and "interleave" in text
    assert "git+https://" in text and "@<commit-sha>" in text
