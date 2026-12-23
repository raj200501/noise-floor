"""The command line's newer commands and options against the library functions they call.

``score``, ``plan``, ``power --exact``, ``compare --metric``, ``rank`` and ``report`` with
``--method``, ``--from swebench``, the rewriting of library advice into flags, and the exit
codes of ``score`` and ``plan`` against the help. Inputs are synthetic rows (tests/synth.py)
and the mock SWE-bench fixtures under tests/fixtures/adapters, so no number here is a model
result.
"""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from evalstats import (
    PairedDesign,
    allocate,
    cli,
    mde_t,
    paired_k,
    pass_at_k,
    pass_hat_k,
    rank_confidence,
    rank_confidence_studentized,
    read_results,
    report,
    score_interval,
    tasks_needed_t,
)
from evalstats.power import design_from_results
from synth import make_results

SWEBENCH = Path(__file__).resolve().parent / "fixtures" / "adapters" / "swebench"
INSTANCES = SWEBENCH / "run-5.0.2" / "instances.txt"
RUN_REPORT = SWEBENCH / "run-5.0.2" / "mock__model-x.mock-run.json"  # model mock__model-x
RESULTS_JSON = SWEBENCH / "experiments-1.1.5" / "mock-submission-v1" / "results" / "results.json"
MODELS = ("a", "b", "c")


def _results() -> Any:
    """Synthetic rows: three models, 40 tasks, 3 runs per task."""
    return make_results(n_tasks=40, runs=3, models=MODELS, p=(0.6, 0.5, 0.4))


@pytest.fixture
def csv_path(tmp_path: Path) -> Path:
    path = tmp_path / "runs.csv"
    _results().frame.to_csv(path, index=False)
    return path


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = cli.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _json(argv: list[str], capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    code, out, err = _run([*argv, "--json"], capsys)
    assert code == 0, err
    payload: dict[str, Any] = json.loads(out)
    return payload


# score


def test_score_matches_the_library(csv_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    payload = _json(["score", str(csv_path), "--pass-at", "2", "--pass-hat", "3"], capsys)
    assert payload["method"] == "cluster_wilson" and payload["level"] == 0.95
    assert [m["model"] for m in payload["models"]] == list(MODELS)
    results = _results()
    options = {"method": "cluster_wilson", "level": 0.95, "n_boot": 10_000, "seed": 0}
    for entry in payload["models"]:
        model = entry["model"]
        expected = score_interval(results, model, **options)
        assert entry["score"]["interval"]["estimate"] == pytest.approx(expected.interval.estimate)
        assert entry["score"]["uncut"] == pytest.approx(
            {"lo": expected.interval.lo, "hi": expected.interval.hi}
        )
        (at,) = entry["pass_at_k"]
        (hat,) = entry["pass_hat_k"]
        for got, fn, k in ((at, pass_at_k, 2), (hat, pass_hat_k, 3)):
            want = fn(results, model, k, **options)
            assert got["label"] == want.label and got["k"] == k
            assert got["estimate"] == pytest.approx(want.estimate)
            assert got["uncut"] == pytest.approx({"lo": want.interval.lo, "hi": want.interval.hi})
            assert got["exploratory"] is True and got["degenerate"] is want.degenerate
    assert any("cluster_wilson" in n and "pending" in n for n in payload["notes"])
    assert any("exploratory" in n for n in payload["notes"])


def test_score_text_flags_and_options(csv_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = _run(["score", str(csv_path), "--model", "b", "--pass-at", "3"], capsys)
    assert code == 0 and "pass@3" in out and "exploratory: no coverage cell" in out
    rows = [line for line in out.splitlines() if line.startswith(("a ", "b ", "c "))]
    assert len(rows) == 2 and all(line.startswith("b ") for line in rows)  # only model b
    code, out, _ = _run(["score", str(csv_path), "--method", "cluster_t", "--pass-at", "1"], capsys)
    assert code == 0 and "(cluster_t)" in out and "exploratory" not in out  # k = 1 is a score
    code, _, err = _run(["score", str(csv_path), "--model", "zz"], capsys)
    assert code == 1 and "unknown model: 'zz'" in err


def test_score_refuses_k_above_the_runs_per_task(
    csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = _run(["score", str(csv_path), "--pass-at", "4"], capsys)
    assert code == 1 and out == ""
    assert "--pass-at 4: no task of 'a' has at least 4 runs" in err
    code, _, err = _run(["score", str(csv_path), "--pass-hat", "5"], capsys)
    assert code == 1 and "--pass-hat 5" in err
    with pytest.raises(SystemExit) as exc:
        cli.main(["score", str(csv_path), "--pass-at", "0"])
    assert exc.value.code == 2


def test_score_notes_tasks_left_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    frame = _results().frame
    path = tmp_path / "ragged.csv"
    drop = (frame["task"] == "t000") & (frame["run"].astype(str) == "2")  # run ids are text
    frame.loc[~drop].to_csv(path, index=False)
    payload = _json(["score", str(path), "--pass-at", "3", "--model", "a"], capsys)
    (entry,) = payload["models"]
    assert entry["pass_at_k"][0]["n_dropped"] == 1
    assert any("leaves out 1 task with fewer than 3 runs" in n for n in payload["notes"])


# power --exact and plan


def test_power_exact_matches_the_planner(
    csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["power", str(csv_path), "--a", "a", "--b", "b", "--tasks", "50", "200"]
    plain = _json(argv, capsys)
    assert plain["exact"] is False and plain["mde_methods"] == {"mde": "normal approximation"}
    assert all("mde_t" not in row for row in plain["rows"])
    assert "mde_t" not in plain["input_size"]
    assert cli.EXACT_NOTE not in plain["notes"]
    payload = _json([*argv, "--exact", "--effect", "0.2"], capsys)
    design = design_from_results(_results(), "a", "b")
    assert payload["exact"] is True and cli.EXACT_NOTE in payload["notes"]
    assert "exploratory" in cli.EXACT_NOTE
    assert payload["mde_methods"]["mde_t"] == "paired t (noncentral t)"
    for row in payload["rows"]:
        want = mde_t(design, row["tasks"], row["runs"], alpha=0.05, power=0.8)
        assert row["mde_t"] == pytest.approx(want)
    by_runs_t = payload["tasks_needed"]["by_runs_t"]
    for runs, n in by_runs_t.items():
        assert n == tasks_needed_t(0.2, design, int(runs), alpha=0.05, power=0.8)
    # The input's own size gets the exact MDE too, beside the normal approximation.
    size = payload["input_size"]
    assert (size["tasks"], size["runs"]) == (40, 3) and size["mde"] == plain["input_size"]["mde"]
    assert size["mde_t"] == pytest.approx(mde_t(design, 40, 3, alpha=0.05, power=0.8))
    code, out, _ = _run([*argv, "--exact"], capsys)
    assert code == 0 and "mde_t: paired t (noncentral t)" in out and "normal approximation" in out
    assert f"(the median): mde {size['mde']:.4f}, mde_t {size['mde_t']:.4f}" in out
    assert out.rstrip().endswith(f"note: {cli.EXACT_NOTE}")


def test_power_exact_usage_errors_exit_2(
    csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["power", str(csv_path), "--a", "a", "--b", "b", "--exact"]
    code, _, err = _run([*argv, "--tasks", "1"], capsys)
    assert code == 2 and "--exact: the paired t test needs at least 2 tasks" in err
    code, _, err = _run([*argv, "--power", "0.01"], capsys)
    assert code == 2 and "power must be in (alpha, 1)" in err


def test_plan_matches_allocate(csv_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["plan", str(csv_path), "--a", "a", "--b", "b", "--budget", "2400", "--max-tasks", "200"]
    payload = _json(argv, capsys)
    design = design_from_results(_results(), "a", "b")
    want = allocate(design, 2400, max_tasks=200)
    assert payload["allocation"] == json.loads(json.dumps(asdict(want)))
    assert payload["budget"] == 2400 and payload["limits"]["max_tasks"] == 200
    assert payload["notes"] == [cli.PLAN_NOTE] and "exploratory" in cli.PLAN_NOTE
    code, out, _ = _run(argv, capsys)
    assert code == 0 and "paired t power at the normal-approximation MDE" in out
    assert out.rstrip().endswith(f"note: {cli.PLAN_NOTE}")
    given = ["plan", "--between-var", "0.02", "--within-var", "0.4", "--budget", "3000"]
    payload = _json(given, capsys)
    assert payload["source"] == "given" and payload["input"] is None
    assert payload["synthetic"] is False
    want = allocate(PairedDesign(0.02, 0.4), 3000)
    assert payload["allocation"] == json.loads(json.dumps(asdict(want)))


def test_plan_notes_when_it_assumes_more_tasks_than_the_input_has(
    csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["plan", str(csv_path), "--a", "a", "--b", "b", "--budget", "24000"]
    payload = _json(argv, capsys)
    assert payload["allocation"]["tasks"] > 40  # the input has 40 shared tasks
    note = "the input has 40 shared tasks and this plan assumes more can be added"
    assert payload["notes"][0] == cli.PLAN_NOTE and payload["notes"][1].startswith(note)
    code, out, _ = _run(argv, capsys)
    assert code == 0 and "pass --max-tasks 40 to stay within them" in out
    capped = _json([*argv, "--max-tasks", "40"], capsys)
    assert capped["allocation"]["tasks"] <= 40 and capped["notes"] == [cli.PLAN_NOTE]


def test_plan_errors(csv_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pair = ["plan", str(csv_path), "--a", "a", "--b", "b"]
    code, _, err = _run([*pair, "--budget", "10"], capsys)
    # allocate's keyword names come out as plan's options.
    assert code == 1 and "fewer than --min-tasks 20" in err and "min_tasks" not in err
    code, _, err = _run(
        [*pair, "--budget", "2400", "--min-tasks", "30", "--max-tasks", "25"], capsys
    )
    assert code == 1 and "--max-tasks 25 is below --min-tasks 30" in err
    with pytest.raises(SystemExit) as exc:
        cli.main(["plan", str(csv_path), "--a", "a", "--b", "b"])  # --budget is required
    assert exc.value.code == 2


def test_score_and_plan_exit_codes_match_the_help(
    csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The help: 2 for a usage error that argparse or gate reports, a misused --from swebench
    # option, --metric and --k apart, or a value power --exact cannot use; else 1.
    pair = ["--a", "a", "--b", "b"]
    for argv in (
        ["score", str(csv_path), "--ambiguous", "ok"],
        ["score", str(csv_path), "--level", "1.5"],
        ["plan", "--budget", "100"],  # neither an input nor the variances
        ["plan", str(csv_path), *pair, "--budget", "0"],
        ["plan", str(csv_path), *pair, "--budget", "2400", "--power", "0.01"],
    ):
        code, out, err = _run(argv, capsys)
        assert code == 1 and out == "" and "error:" in err, argv
    for argv in (
        ["gate", str(csv_path), "--baseline", "b", "--candidate", "a", "--ambiguous", "ok"],
        ["power", str(csv_path), *pair, "--exact", "--power", "0.01"],
        ["score", str(csv_path), "--instances", str(INSTANCES)],
        ["score", str(csv_path), str(csv_path)],
        ["plan", str(csv_path), str(csv_path), *pair, "--budget", "2400"],
    ):
        code, out, err = _run(argv, capsys)
        assert code == 2 and out == "" and "error:" in err, argv
    epilog = " ".join(cli.EPILOG.split())
    assert "2 a usage error that argparse or gate reports" in epilog
    assert "(score and plan included)" in epilog


# compare --metric


def test_compare_pass_at_k_matches_paired_k(
    csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["compare", str(csv_path), "--a", "a", "--b", "b"]
    payload = _json([*argv, "--metric", "pass@k", "--k", "2"], capsys)
    want = paired_k(_results(), "a", "b", 2, metric="pass@k", method="cluster_t", seed=0)
    assert payload["label"] == "pass@2" and payload["exploratory"] is True
    assert payload["difference"]["estimate"] == pytest.approx(want.difference.estimate)
    assert payload["supported"] is want.supported and payload["metric"] == "pass@k"
    assert _json(argv, capsys)["metric"] == "score"
    code, out, _ = _run([*argv, "--metric", "pass^k", "--k", "3"], capsys)
    assert code == 0 and "pass^3" in out and "exploratory: no coverage cell" in out


def test_compare_metric_and_k_go_together(
    csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["compare", str(csv_path), "--a", "a", "--b", "b"]
    code, _, err = _run([*argv, "--metric", "pass@k"], capsys)
    assert code == 2 and "needs --k" in err
    code, _, err = _run([*argv, "--k", "2"], capsys)
    assert code == 2 and "--k goes with --metric" in err
    code, _, err = _run([*argv, "--metric", "pass@k", "--k", "4"], capsys)
    assert code == 1 and "at least 4 runs" in err


# rank and report --method


def test_rank_method_studentized_matches_the_library(
    csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["rank", str(csv_path), "--n-boot", "300"]
    fixed = _json(argv, capsys)
    assert fixed["method"] == "fixed-se" and fixed["exploratory"] is False
    want = rank_confidence(_results(), n_boot=300, seed=0)
    assert fixed["critical_value"] == pytest.approx(want.critical_value)
    payload = _json([*argv, "--method", "studentized"], capsys)
    assert payload["method"] == "studentized" and payload["exploratory"] is True
    want = rank_confidence_studentized(_results(), n_boot=300, seed=0)
    got = [(r["model"], r["best_rank"], r["worst_rank"]) for r in payload["intervals"]]
    assert got == [(r.model, r.best_rank, r.worst_rank) for r in want.intervals]
    assert payload["critical_value"] == pytest.approx(want.critical_value)
    assert report.STUDENTIZED_NOTE in payload["notes"]
    code, out, _ = _run([*argv, "--method", "studentized"], capsys)
    assert code == 0 and "method studentized, exploratory" in out
    with pytest.raises(SystemExit) as exc:
        cli.main([*argv, "--method", "bootstrap"])
    assert exc.value.code == 2


def test_known_issue_n2_is_only_for_fixed_se(
    csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["rank", str(csv_path), "--n-boot", "200", "--marginal"]
    code, _, err = _run(argv, capsys)
    assert code == 0 and "known issue (N2)" in err
    code, _, err = _run([*argv, "--method", "studentized"], capsys)
    assert code == 0 and "N2" not in err


def test_report_method_studentized(csv_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["report", str(csv_path), "--n-boot", "300", "--method", "studentized"]
    code, out, _ = _run(argv, capsys)
    assert code == 0
    assert "with a studentized critical value (rank method studentized, exploratory)." in out
    assert report.STUDENTIZED_NOTE in out and "fixed-se)" not in out
    payload = _json(argv, capsys)
    assert payload["ranks"]["method"] == "studentized" and payload["ranks"]["exploratory"]
    assert payload["notes"] == [report.STUDENTIZED_NOTE]
    # The default report names its method too: the preregistered fixed-se critical value.
    code, out, _ = _run(argv[:-2], capsys)
    assert code == 0 and "studentized" not in out
    assert (
        "with the preregistered fixed-standard-error critical value (rank method fixed-se)." in out
    )
    default = _json(argv[:-2], capsys)
    assert default["ranks"]["method"] == "fixed-se" and default["notes"] == []
    text = report.confidence_report(_results(), n_boot=300, rank_method="studentized")
    assert report.STUDENTIZED_NOTE in text
    with pytest.raises(ValueError, match="unknown rank method"):
        report.confidence_report(_results(), n_boot=300, rank_method="max-t")


def test_report_method_takes_the_one_report_path(
    csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # report_parts is the one path behind confidence_report and evalstats report, and it
    # carries the rank method, so the Markdown, the JSON, and the library cannot drift apart.
    parts = report.report_parts(
        read_results(csv_path),
        n_boot=300,
        source="table",
        outcome="outcome column 'outcome'",
        rank_method="studentized",
    )
    assert parts.rank_method == "studentized" and parts.notes == (report.STUDENTIZED_NOTE,)
    argv = ["report", str(csv_path), "--n-boot", "300", "--method", "studentized"]
    code, out, _ = _run(argv, capsys)
    assert code == 0 and out == parts.markdown
    payload = _json(argv, capsys)
    assert payload["notes"] == list(parts.notes) and payload["cautions"] == list(parts.cautions)
    assert parts.ranks is not None
    assert payload["ranks"]["critical_value"] == pytest.approx(parts.ranks.critical_value)
    one = make_results(n_tasks=6, runs=2, models=("a",), p=(0.9,))
    assert report.report_parts(one, rank_method="studentized").rank_method == "studentized"
    with pytest.raises(ValueError, match="unknown rank method"):
        report.report_parts(one, rank_method="max-t")  # refused with one entry too


# --from swebench


def _swebench(*paths: Path, extra: tuple[str, ...] = ()) -> list[str]:
    return [*map(str, paths), "--from", "swebench", "--instances", str(INSTANCES), *extra]


def test_swebench_reports_feed_report_compare_and_rank(
    capsys: pytest.CaptureFixture[str],
) -> None:
    inputs = _swebench(RUN_REPORT, RESULTS_JSON)
    code, out, _ = _run(["report", *inputs], capsys)
    assert code == 0 and out.startswith("# Confidence report:")
    assert "Input: SWE-bench reports" in out and "## Ambiguous runs" in out
    payload = _json(["rank", *inputs, "--n-boot", "200"], capsys)
    assert sorted(r["model"] for r in payload["intervals"]) == [
        "mock-submission-v1",
        "mock__model-x",
    ]
    assert payload["input"]["source"] == "swebench"
    assert payload["input"]["paths"] == [str(RUN_REPORT), str(RESULTS_JSON)]
    assert payload["input"]["instances"] == str(INSTANCES)
    argv = ["compare", *inputs, "--a", "mock__model-x", "--b", "mock-submission-v1"]
    assert _json(argv, capsys)["n_tasks"] == len(INSTANCES.read_text().split())
    labelled = _swebench(RUN_REPORT, RESULTS_JSON, extra=("--label", "x", "--label", "y"))
    payload = _json(["rank", *labelled, "--n-boot", "200"], capsys)
    assert sorted(r["model"] for r in payload["intervals"]) == ["x", "y"]


def test_swebench_input_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = _run(["rank", str(RUN_REPORT), "--from", "swebench"], capsys)
    assert code == 2 and "--from swebench needs --instances FILE" in err
    argv = ["rank", *_swebench(RUN_REPORT, RESULTS_JSON, extra=("--label", "x"))]
    code, _, err = _run(argv, capsys)
    assert code == 2 and "--label is given 1 times for 2 inputs" in err
    code, _, err = _run(["rank", *_swebench(RUN_REPORT, RUN_REPORT)], capsys)
    assert code == 1 and "both read as model 'mock__model-x'" in err and str(RUN_REPORT) in err
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    code, _, err = _run(["rank", *_swebench(RUN_REPORT, bad)], capsys)
    assert code == 1 and str(bad) in err  # the error names the file
    table = tmp_path / "t.csv"
    _results().frame.to_csv(table, index=False)
    code, _, err = _run(["rank", str(table), str(table)], capsys)
    assert code == 2 and "only --from swebench takes several" in err
    code, _, err = _run(["rank", str(table), "--instances", str(INSTANCES)], capsys)
    assert code == 2 and "--instances and --label go with --from swebench" in err


def test_swebench_unknown_ids_name_the_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = INSTANCES.read_text().split()
    short = tmp_path / "instances.txt"
    short.write_text("\n".join(ids[1:]) + "\n")
    argv = ["score", str(RUN_REPORT), "--from", "swebench", "--instances", str(short)]
    code, _, err = _run(argv, capsys)
    assert code == 1 and "pass --on-unknown drop" in err and "on_unknown=" not in err
    assert _run([*argv, "--on-unknown", "drop"], capsys)[0] == 0


# library advice rewritten as flags


def test_method_advice_becomes_a_flag_only_where_the_command_has_it() -> None:
    message = "few tasks; prefer method='{}'"
    assert "prefer --method cluster_t" in cli._flags(message.format("cluster_t"), "compare")
    # compare has no --method cluster_wilson: the advice keeps its Python form there.
    kept = cli._flags(message.format("cluster_wilson"), "compare")
    assert "prefer method='cluster_wilson'" in kept and "--method" not in kept
    assert "prefer --method cluster_wilson" in cli._flags(message.format("cluster_wilson"), "score")
    assert "prefer method='cluster_t'" in cli._flags(message.format("cluster_t"), "rank")
    assert "prefer method='cluster_t'" in cli._flags(message.format("cluster_t"))
    # A validity warning's call stays Python; only its advice becomes a flag.
    warning = "paired_difference(method='bootstrap') under-covered; prefer method='cluster_t'"
    assert cli._flags(warning, "compare") == (
        "paired_difference(method='bootstrap') under-covered; prefer --method cluster_t"
    )
    floor = "the cluster_t interval can be too narrow; method='{}' keeps a width floor."
    assert "--method cluster_wilson keeps" in cli._flags(floor.format("cluster_wilson"), "score")
    assert "--method mover_wilson keeps" in cli._flags(floor.format("mover_wilson"), "compare")
    assert "method='cluster_wilson' keeps" in cli._flags(floor.format("cluster_wilson"), "compare")
    drop = "'new' has no rows on 1 of the baseline's 40 tasks; missing='drop' leaves them out"
    assert "; --missing drop leaves them out" in cli._flags(drop, "gate")
    assert "missing='drop'" in cli._flags(drop, "score")  # score has no --missing
    assert "fewer than --min-tasks 20" in cli._flags("fewer than min_tasks 20", "plan")
    assert "fewer than min_tasks 20" in cli._flags("fewer than min_tasks 20", "power")
    assert "read_swebench(categories=...)" in cli._flags(
        "unknown results.json categories ['x']; pass categories= to map them"
    )


def test_library_advice_reaches_the_terminal_as_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "high.csv"  # synthetic rows whose pass@2 lies near 1
    make_results(n_tasks=40, runs=3, models=("a", "b"), p=(0.97, 0.95)).frame.to_csv(
        path, index=False
    )
    code, _, err = _run(["score", str(path), "--method", "cluster_t", "--pass-at", "2"], capsys)
    assert code == 0 and "--method cluster_wilson keeps a width floor" in err
    assert "method='" not in err
    argv = ["compare", str(path), "--a", "a", "--b", "b", "--metric", "pass@k", "--k", "2"]
    code, _, err = _run(argv, capsys)
    assert code == 0 and "--method mover_wilson keeps a width floor" in err
    assert "method='" not in err


def test_every_command_that_reads_rows_says_when_they_are_synthetic(
    csv_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = _results().frame
    frame["synthetic"] = True
    marked = tmp_path / "marked.csv"
    frame.to_csv(marked, index=False)
    ab = ["--a", "a", "--b", "b"]
    for path, synthetic in ((marked, True), (csv_path, False)):
        for argv in (
            ["score", str(path)],
            ["plan", str(path), *ab, "--budget", "2400"],
            ["compare", str(path), *ab],
            ["compare", str(path), *ab, "--metric", "pass@k", "--k", "2"],
            ["rank", str(path)],
            ["power", str(path), *ab],
            [
                "decompose",
                str(path),
                "--random",
                "task",
                "--backend",
                "statsmodels",
                "--no-intervals",
            ],
        ):
            code, out, _ = _run(argv, capsys)
            assert code == 0 and out.startswith(cli.SYNTHETIC_LINE) is synthetic, argv
            assert ("Synthetic data" in out) is synthetic, argv
            assert _json(argv, capsys)["synthetic"] is synthetic, argv
