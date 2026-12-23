import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import evalstats
from evalstats import (
    EvalResults,
    cli,
    paired_difference,
    policy_bounds,
    rank_confidence,
    read_results,
    render_report,
    report,
    score_interval,
)
from evalstats.bounds import AMBIGUOUS
from evalstats.glmm import Decomposition, FitFailedError, VarianceComponent
from evalstats.report import pair_verdicts, provenance_line, rank_cautions, report_inputs
from synth import make_results

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def csv_path(tmp_path: Path) -> Path:
    path = tmp_path / "results.csv"
    make_results(n_tasks=40, runs=3).frame.to_csv(path, index=False)
    return path


def test_compare_text_and_json(csv_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["compare", str(csv_path), "--a", "a", "--b", "b"]) == 0
    text = capsys.readouterr().out
    assert "40 shared tasks" in text and "95% CI" in text and "cluster_t" in text
    assert cli.main(["compare", str(csv_path), "--a", "a", "--b", "b", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    expected = paired_difference(make_results(n_tasks=40, runs=3), "a", "b")
    assert payload["difference"]["estimate"] == pytest.approx(expected.difference.estimate)
    assert payload["supported"] == expected.supported


def test_compare_bootstrap_seeded(csv_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = [
        "compare",
        str(csv_path),
        "--a",
        "a",
        "--b",
        "b",
        "--method",
        "bca",
        "--n-boot",
        "500",
        "--seed",
        "3",
        "--json",
    ]
    assert cli.main(args) == 0
    first = capsys.readouterr().out
    assert cli.main(args) == 0
    assert capsys.readouterr().out == first and '"bca"' in first


def test_compare_errors(csv_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["compare", str(csv_path), "--a", "a", "--b", "zzz"]) == 1
    assert "unknown model" in capsys.readouterr().err
    assert cli.main(["compare", "missing.csv", "--a", "a", "--b", "b"]) == 1


def test_power_from_file_and_given(csv_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["power", str(csv_path), "--a", "a", "--b", "b", "--effect", "0.05"]) == 0
    text = capsys.readouterr().out
    assert "estimated from" in text and "tasks needed for effect 0.05" in text
    assert "at the input's size, 40 shared tasks and 3 runs per entry and task (the median)" in text
    args = [
        "power",
        "--between-var",
        "0.02",
        "--within-var",
        "0.4",
        "--tasks",
        "100",
        "--runs",
        "1",
        "4",
        "--json",
    ]
    assert cli.main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [r["runs"] for r in payload["rows"]] == [1, 4]
    assert payload["rows"][1]["mde"] < payload["rows"][0]["mde"]
    assert payload["input_size"] is None  # given variances: there is no input size


def test_power_argument_errors(csv_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["power"]) == 1
    assert cli.main(["power", str(csv_path)]) == 1
    assert "--a and --b" in capsys.readouterr().err


def test_run_column_optional(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    frame = make_results(n_tasks=10, runs=1).frame.drop(columns="run")
    path = tmp_path / "norun.csv"
    frame.to_csv(path, index=False)
    assert cli.main(["compare", str(path), "--a", "a", "--b", "b", "--run-col", ""]) == 0
    assert "10 shared tasks" in capsys.readouterr().out


def test_decompose_text_and_json(csv_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["decompose", str(csv_path), "--random", "task", "model", "--backend", "statsmodels"]
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert "outcome ~ 1 + (1 | task) + (1 | model)" in text and "residual" in text
    assert cli.main([*args, "--json", "--no-intervals"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [r["component"] for r in payload["components"]] == ["task", "model", "residual"]
    assert payload["components"][0]["lo"] is None
    assert cli.main(["decompose", str(csv_path), "--random", "nope"]) == 1


def test_rank_text_and_json(csv_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["rank", str(csv_path), "--n-boot", "300", "--seed", "1"]) == 0
    text = capsys.readouterr().out
    assert "simultaneous rank intervals" in text and "adjacent pairs" in text
    assert cli.main(["rank", str(csv_path), "--marginal", "--n-boot", "300", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["simultaneous"] is False and len(payload["intervals"]) == 2


ADAPTERS = Path(__file__).resolve().parent / "fixtures" / "adapters"
HARBOR_JOB = ADAPTERS / "harbor" / "jobs" / "2026-10-23__02-00-00"


def test_report_text_and_json(csv_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["report", str(csv_path), "--title", "synthetic", "--n-boot", "200"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("# Confidence report: synthetic")
    assert "| Rank | Entry | Score | Rank interval | Could rank first |" in text
    assert "adjacent orderings are supported" in text and "## Ambiguous runs" not in text
    assert cli.main(["report", str(csv_path), "--n-boot", "200", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert {i["model"] for i in payload["ranks"]["intervals"]} == {"a", "b"}
    assert payload["policy_bounds"] is None


def test_report_reads_harbor_jobs_and_bounds_ambiguous_runs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["report", str(HARBOR_JOB), "--from", "harbor"]) == 0
    text = capsys.readouterr().out
    assert "mock/model-a" in text and "mock/model-b" in text
    assert "## Ambiguous runs" in text
    assert "0 of 1 adjacent orderings hold under every way before sampling error" in text
    # Three tasks: the task bootstrap separates a pair that the paired interval does not.
    assert "Caution: the rank intervals order 1 adjacent pair whose paired interval" in text
    args = ["report", str(HARBOR_JOB), "--from", "harbor", "--level", "0.975"]
    assert cli.main(args) == 0
    assert "97.5% simultaneous rank intervals" in capsys.readouterr().out
    assert cli.main([*args, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ranks"]["level"] == payload["policy_bounds"]["level"] == 0.975
    assert len(payload["policy_bounds"]["models"]) == 2 and payload["synthetic"] is False


def _relabel_agent(job: Path, trials: tuple[str, ...], agent: str) -> None:
    for trial in trials:
        path = job / trial / "result.json"
        data = json.loads(path.read_text())
        data["config"]["agent"]["name"] = agent
        if isinstance(data.get("agent_info"), dict):
            data["agent_info"]["name"] = agent
        path.write_text(json.dumps(data))


def test_harbor_entries_that_pool_two_agents_warn(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    job = tmp_path / "job"
    shutil.copytree(HARBOR_JOB, job)
    # A second agent runs mock/model-a on every task: one entry now pools two agents.
    _relabel_agent(job, ("mock-build__mock005", "mock-hello__mock001", "mock-regex__mock003"), "b2")
    assert cli.main(["report", str(job), "--from", "harbor", "--n-boot", "200"]) == 0
    err = capsys.readouterr().err
    assert "warning: entry 'mock/model-a' pools the trials of agents b2, terminus-2" in err
    assert "pass --model-label agent_model" in err
    args = ["report", str(job), "--from", "harbor", "--model-label", "agent_model", "--json"]
    assert cli.main([*args, "--n-boot", "200"]) == 0
    out = capsys.readouterr()
    models = {i["model"] for i in json.loads(out.out)["ranks"]["intervals"]}
    assert models == {"b2__mock/model-a", "terminus-2__mock/model-a", "terminus-2__mock/model-b"}
    assert "pools" not in out.err


def test_compare_reads_inspect_logs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = next((ADAPTERS / "inspect" / "json").glob("*.json"))
    for i, model in enumerate(("mockllm/model-a", "mockllm/model-b")):
        log = json.loads(source.read_text())
        log["eval"]["model"] = model
        log["eval"]["eval_id"] = f"{log['eval']['eval_id']}-{i}"
        if i == 1:  # model-b answers the first sample correctly; model-a does not
            log["samples"][0]["scores"]["match"]["value"] = "C"
        (tmp_path / f"log-{i}.json").write_text(json.dumps(log))
    args = ["compare", str(tmp_path), "--from", "inspect"]
    assert cli.main([*args, "--a", "mockllm/model-a", "--b", "mockllm/model-b", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["difference"]["estimate"] < 0
    # One entry: nothing to rank, so the report gives its score and bounds instead.
    assert cli.main(["report", str(tmp_path / "log-0.json"), "--from", "inspect"]) == 0
    assert "there is nothing to rank" in capsys.readouterr().out


def test_one_custom_agent_is_not_reported_as_two(tmp_path: Path) -> None:
    import warnings

    from evalstats.adapters import read_harbor

    job = tmp_path / "job"
    shutil.copytree(HARBOR_JOB, job)
    for trial in job.iterdir():
        result, config = trial / "result.json", trial / "config.json"
        if result.is_file():  # a finished trial names its agent from agent_info
            data = json.loads(result.read_text())
            data["config"]["agent"] |= {"name": None, "import_path": "pkg.mod:MyAgent"}
            data["agent_info"] = (data.get("agent_info") or {}) | {"name": "my-agent"}
            result.write_text(json.dumps(data))
        elif config.is_file():  # a trial with no result names it from its config only
            data = json.loads(config.read_text())
            data["agent"] |= {"name": None, "import_path": "pkg.mod:MyAgent"}
            config.write_text(json.dumps(data))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        read_harbor(job)
    assert not [w for w in caught if "pools" in str(w.message)]


def test_messages_name_what_the_cli_can_pass(
    csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert "prefer --method cluster_t" in cli._flags("...; prefer method='cluster_t'", "compare")
    assert "read_inspect(value_map=...)" in cli._flags("cannot convert 'X'; pass value_map")
    with pytest.raises(SystemExit):
        cli.main(["rank", str(csv_path), "--n-boot", "abc"])
    assert "must be a whole number, not 'abc'" in capsys.readouterr().err


def test_inspect_options_reach_the_reader(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = next((ADAPTERS / "inspect" / "json").glob("*.json"))
    # Two logs of model-a on one task (a repeated eval) and one of model-b.
    for i, model in enumerate(("mockllm/model-a", "mockllm/model-a", "mockllm/model-b")):
        log = json.loads(source.read_text())
        log["eval"]["model"] = model
        log["eval"]["eval_id"] = f"{log['eval']['eval_id']}-{i}"
        (tmp_path / f"log-{i}.json").write_text(json.dumps(log))
    assert cli.main(["report", str(tmp_path), "--from", "inspect"]) == 1
    assert "pass --run-key eval_epoch" in capsys.readouterr().err  # the CLI's flag, not a kwarg
    args = ["report", str(tmp_path), "--from", "inspect", "--run-key", "eval_epoch", "--json"]
    assert cli.main([*args, "--n-boot", "200"]) == 0
    assert len(json.loads(capsys.readouterr().out)["ranks"]["intervals"]) == 2
    assert cli.main([*args, "--scorer", "no-such-scorer"]) == 1
    assert "no-such-scorer" in capsys.readouterr().err
    # The fixture directory holds one eval in several formats: copies, not repeats.
    assert (
        cli.main(
            ["rank", str(ADAPTERS / "inspect"), "--from", "inspect", "--run-key", "eval_epoch"]
        )
        == 1
    )
    assert "copies of one eval" in capsys.readouterr().err


def test_report_renders_marginal_ranks_and_dropped_tasks() -> None:
    from evalstats import confidence_report, rank_confidence, render_report

    results = make_results(n_tasks=20, runs=2, models=("a", "b", "c"), p=(0.6, 0.5, 0.4))
    frame = results.frame
    keep = ~((frame["model"] == "c") & (frame["task"] == frame["task"].iloc[0]))
    partial = type(results).from_frame(frame[keep].reset_index(drop=True))
    text = confidence_report(partial, title="t", n_boot=200)
    assert "(1 other task left out)" in text
    marginal = rank_confidence(results, simultaneous=False, n_boot=200, seed=0)
    assert "95% marginal rank intervals" in render_report(marginal, title="m")


def test_report_sections_share_tasks_order_and_labels(tmp_path: Path) -> None:
    from evalstats import confidence_report, read_results
    from evalstats.report import report_inputs

    frame = make_results(n_tasks=12, runs=2, models=("a|x", "b", "c"), p=(0.7, 0.5, 0.3)).frame
    frame["status"] = "ok"
    frame.loc[(frame["model"] == "b") & (frame["task"] == "t001"), "status"] = "timeout"
    frame = frame[~((frame["model"] == "c") & frame["task"].isin(["t010", "t011"]))]
    frame["synthetic"] = True
    path = tmp_path / "runs.csv"
    frame.to_csv(path, index=False)
    results = read_results(path)
    ranks, bounds = report_inputs(results, n_boot=200)
    assert bounds is not None
    order = [r.model for r in sorted(ranks.intervals, key=lambda r: r.rank)]
    assert [m.model for m in bounds.models] == order  # the bounds follow the ranking
    for r, m in zip(sorted(ranks.intervals, key=lambda r: r.rank), bounds.models, strict=True):
        assert m.scores["as_scored"] == pytest.approx(r.score)  # on the same tasks
    text = confidence_report(results, n_boot=200)
    assert "(2 other tasks left out)" in text and "a\\|x" in text
    assert "**Synthetic data.**" in text and "also with it" in text
    frame["status"] = "ok"
    frame.loc[(frame["model"] == "b") & (frame["task"] == "t011"), "status"] = "timeout"
    frame.to_csv(path, index=False)  # the only ambiguous runs are on a task c never attempted
    text = confidence_report(read_results(path), n_boot=200)
    assert "No run on these tasks has an ambiguous status" in text
    assert "hold under every way" not in text


def test_json_is_strict_and_flags_are_checked(
    tmp_path: Path, csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = make_results(n_tasks=10, runs=2, models=("a", "b", "c"), p=(0.6, 0.5, 0.4)).frame
    frame["status"] = "ok"
    frame.loc[frame["model"] == "c", "status"] = "infra_error"  # no unambiguous run of c
    path = tmp_path / "runs.csv"
    frame.to_csv(path, index=False)
    assert cli.main(["report", str(path), "--n-boot", "200", "--json"]) == 0
    text = capsys.readouterr().out
    assert "NaN" not in text  # undefined scores are null, not a bare NaN
    payload = json.loads(text)
    by_model = {m["model"]: m for m in payload["policy_bounds"]["models"]}
    assert by_model["c"]["scores"]["exclude"] is None
    assert cli.main(["rank", str(csv_path), "--level", "0.9", "--n-boot", "200"]) == 0
    assert "90% marginal interval" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["report", str(csv_path), "--n-boot", "0"])
    assert "must be at least 1" in capsys.readouterr().err
    args = ["power", "--from", "inspect", "--between-var", "0.01", "--within-var", "0.2"]
    assert cli.main(args) == 1
    assert "--from needs an input path" in capsys.readouterr().err


# Tests of the audit-round CLI changes (all data here are synthetic or mock fixtures).

DEMO = ROOT / "fixtures" / "demo" / "synthetic_results.csv"
ZSTD_LOGS = ADAPTERS / "inspect" / "eval-zstd"


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = cli.main(argv)
    out, err = capsys.readouterr()
    return code, out, err


def _json(argv: list[str], capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    code, out, err = _run([*argv, "--json"], capsys)
    assert code == 0, err
    payload: dict[str, Any] = json.loads(out)
    return payload


def _status_board(tmp_path: Path, *, timeout: bool = True) -> Path:
    """Synthetic runs (labeled synthetic) with statuses the defaults do and do not know.

    Statuses: ok, error (9 runs), and TIMEOUT (2 runs), none of them ambiguous by default, plus
    one run with the default-ambiguous status timeout unless ``timeout`` is false. At most one
    run in three of an entry on a task has a status other than ok, so no policy leaves a task
    without runs.
    """
    frame = make_results(n_tasks=12, runs=3, models=("a", "b", "c"), p=(0.7, 0.5, 0.3)).frame
    frame["status"] = "ok"
    run = frame["run"].astype(int)  # EvalResults keeps run labels as strings
    first = run == 0
    error = first & frame["task"].isin(["t000", "t001", "t002"])
    frame.loc[error, "status"] = "error"
    frame.loc[error, "outcome"] = 1.0  # so fail, exclude, and as recorded differ
    upper = first & frame["task"].isin(["t003", "t004"]) & (frame["model"] == "b")
    frame.loc[upper, "status"] = "TIMEOUT"
    if timeout:
        one = (run == 1) & (frame["task"] == "t005") & (frame["model"] == "c")
        frame.loc[one, "status"] = "timeout"
    frame["synthetic"] = True
    path = tmp_path / ("statuses.csv" if timeout else "statuses-no-timeout.csv")
    frame.to_csv(path, index=False)
    return path


def _robust_board(seed: int) -> EvalResults:
    """A small synthetic board (labeled synthetic) with one timeout run, on entry c."""
    frame = make_results(
        n_tasks=8, runs=4, models=("a", "b", "c"), p=(0.75, 0.5, 0.3), seed=seed
    ).frame
    frame["status"] = "ok"
    frame.loc[frame.index[frame["model"] == "c"][0], "status"] = "timeout"
    return EvalResults.from_frame(frame)


def test_report_names_other_statuses_and_takes_ambiguous(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _status_board(tmp_path)
    code, out, err = _run(["report", str(path), "--n-boot", "200"], capsys)
    assert code == 0
    assert "11 runs have a status that is neither ok nor ambiguous (error 9, TIMEOUT 2)" in out
    assert "no bound here covers them" in out and "no score here depends" not in out
    assert "warning: runs with a status that is neither ok nor ambiguous (error 9" in err
    payload = _json(["report", str(path), "--n-boot", "200"], capsys)
    assert payload["other_statuses"] == {"error": 9, "TIMEOUT": 2}
    assert any("(error 9, TIMEOUT 2)" in w for w in payload["warnings"])
    narrow = {m["model"]: (m["lower"], m["upper"]) for m in payload["policy_bounds"]["models"]}
    statuses = ["error", "TIMEOUT", "timeout"]
    wide_payload = _json(["report", str(path), "--n-boot", "200", "--ambiguous", *statuses], capsys)
    assert wide_payload["other_statuses"] == {} and wide_payload["warnings"] == []
    wide = {m["model"]: (m["lower"], m["upper"]) for m in wide_payload["policy_bounds"]["models"]}
    for m in policy_bounds(read_results(path), ambiguous=statuses).models:
        assert wide[m.model] == pytest.approx((m.lower, m.upper))
    assert wide != narrow  # naming more statuses ambiguous widens the bounds
    for model, (lo, hi) in narrow.items():
        assert wide[model][0] <= lo + 1e-12 and hi <= wide[model][1] + 1e-12
    renamed = tmp_path / "state.csv"
    pd.read_csv(path).rename(columns={"status": "state"}).to_csv(renamed, index=False)
    code, out, _ = _run(["report", str(renamed), "--n-boot", "200"], capsys)
    assert code == 0 and "## Ambiguous runs" not in out and "no run statuses" in out
    payload = _json(["report", str(renamed), "--n-boot", "200", "--status-col", "state"], capsys)
    assert payload["other_statuses"] == {"error": 9, "TIMEOUT": 2}
    code, _, err = _run(["report", str(renamed), "--status-col", "status"], capsys)
    assert code == 1 and "no column 'status' (--status-col)" in err
    code, _, err = _run(["report", str(path), "--ambiguous", "ok"], capsys)
    assert code == 1 and "--ambiguous cannot list 'ok'" in err


def test_report_with_no_ambiguous_status_still_names_the_others(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # ENG-02's own case: the statuses are ok, error, and TIMEOUT, none of them ambiguous by
    # default, so no run is bounded; the report must not say that no score depends on them.
    path = _status_board(tmp_path, timeout=False)
    assert set(pd.read_csv(path)["status"]) == {"ok", "error", "TIMEOUT"}
    argv = ["report", str(path), "--n-boot", "200"]
    code, out, err = _run(argv, capsys)
    assert code == 0
    assert (
        "No run on these tasks has an ambiguous status (infra_error, timeout, flagged). 11 runs "
        "have a status that is neither ok nor ambiguous (error 9, TIMEOUT 2)"
    ) in out
    assert "no score here depends" not in out and "| Entry | As scored |" not in out
    warned = "warning: runs with a status that is neither ok nor ambiguous (error 9, TIMEOUT 2)"
    assert warned in err
    payload = _json(argv, capsys)
    assert payload["other_statuses"] == {"error": 9, "TIMEOUT": 2}
    assert any("(error 9, TIMEOUT 2)" in w for w in payload["warnings"])
    assert all(m["ambiguous_runs"] == 0 for m in payload["policy_bounds"]["models"])
    named = [*argv, "--ambiguous", "error", "TIMEOUT"]
    code, out, err = _run(named, capsys)
    assert code == 0 and err == ""
    assert "| Entry | As scored | Bounds | Ambiguous runs |" in out
    assert "adjacent orderings hold under every way before sampling error" in out
    assert "neither ok nor ambiguous" not in out and "No run on these tasks" not in out
    payload = _json(named, capsys)
    assert payload["other_statuses"] == {} and payload["warnings"] == []
    bounds = {m["model"]: (m["lower"], m["upper"]) for m in payload["policy_bounds"]["models"]}
    for m in policy_bounds(read_results(path), ambiguous=["error", "TIMEOUT"]).models:
        assert bounds[m.model] == pytest.approx((m.lower, m.upper))


def test_runs_with_no_status_are_counted_and_cannot_be_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = pd.read_csv(_status_board(tmp_path)).assign(status="ok")
    blank = (frame["model"] == "a") & (frame["run"] == 2) & frame["task"].isin(["t006", "t007"])
    frame.loc[blank, "status"] = np.nan  # an empty cell in the table
    path = tmp_path / "blank.csv"
    frame.to_csv(path, index=False)
    code, out, err = _run(["report", str(path), "--n-boot", "200"], capsys)
    assert code == 0 and "((" not in out and "((" not in err  # the label is not parenthesized
    assert "2 runs have a status that is neither ok nor ambiguous (no status 2)" in out
    assert "neither ok nor ambiguous (no status 2)" in err
    assert report.NO_STATUS_HINT in out and report.NO_STATUS_HINT in err
    line = next(line for line in out.splitlines() if line.startswith("Input: "))
    assert f"statuses ok {len(frame) - 2}, no status 2;" in line
    # Naming the label does not make such runs ambiguous, and the report keeps saying so.
    payload = _json(["report", str(path), "--n-boot", "200", "--ambiguous", "no status"], capsys)
    assert payload["other_statuses"] == {"no status": 2}
    code, _, err = _run(["compare", str(path), "--a", "a", "--b", "b"], capsys)
    assert code == 0 and "note: a: 2 of 36 runs are not ok (no status 2)" in err


def test_policy_scores_runs_as_the_bounds_policies_do(
    tmp_path: Path, csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _status_board(tmp_path)
    results = read_results(path)
    for statuses in (list(AMBIGUOUS), ["error", "TIMEOUT", "timeout"]):
        scores = {m.model: m.scores for m in policy_bounds(results, ambiguous=statuses).models}
        for policy in ("as_scored", "fail", "exclude"):
            flags = ["--policy", policy, "--ambiguous", *statuses]
            compared = _json(["compare", str(path), "--a", "a", "--b", "c", *flags], capsys)
            assert compared["score_a"] == pytest.approx(scores["a"][policy])
            assert compared["score_b"] == pytest.approx(scores["c"][policy])
            assert compared["policy"] == {
                "policy": policy,
                "ambiguous": statuses,
                "status_col": "status",
            }
            ranked = _json(["rank", str(path), "--n-boot", "200", *flags], capsys)
            for interval in ranked["intervals"]:
                assert interval["score"] == pytest.approx(scores[interval["model"]][policy])
    a = scores["a"]  # the last statuses: the three policies give three scores
    assert len({round(a[p], 9) for p in ("as_scored", "fail", "exclude")}) == 3
    powered = _json(["power", str(path), "--a", "a", "--b", "c", "--policy", "fail"], capsys)
    assert powered["policy"]["policy"] == "fail" and powered["status_counts"]["a"]["not_ok"] == 3
    code, _, err = _run(
        ["compare", str(csv_path), "--a", "a", "--b", "b", "--policy", "fail"], capsys
    )
    assert code == 1 and "--policy fail needs run statuses" in err


def test_no_ordering_is_robust_while_its_paired_interval_includes_zero() -> None:
    flagged = 0
    for seed in range(30):
        ranks, bounds = report_inputs(_robust_board(seed), n_boot=200, seed=0)
        assert bounds is not None
        supported = {(p.higher, p.lower): bool(p.supported) for p in ranks.adjacent}
        cautions = [c for c in rank_cautions(ranks, bounds) if "Imbens and Manski" in c]
        verdicts = pair_verdicts(bounds, ranks)
        for pair, verdict in zip(bounds.adjacent, verdicts, strict=True):
            paired = supported[(pair.higher, pair.lower)]
            assert verdict["supported"] == paired
            assert verdict["robust_and_supported"] == (pair.robust and paired)
            named = any(f"{pair.higher} over {pair.lower}" in c for c in cautions)
            assert named == (pair.robust and not paired)
            flagged += int(named)
        text = render_report(ranks, bounds, title="synthetic")
        both = sum(bool(v["robust_and_supported"]) for v in verdicts)
        assert f"and {both} also with it" in text
        assert all(c in text for c in cautions)
    assert flagged > 0  # some boards have such a pair, so the property is exercised


def test_rank_prints_cautions_and_the_design_note(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = _run(["rank", str(HARBOR_JOB), "--from", "harbor"], capsys)
    assert code == 0 and "Caution: the rank intervals order 1 adjacent pair" in out
    assert "note: no coverage check exists for rank intervals at 3 tasks" in out
    payload = _json(["rank", str(HARBOR_JOB), "--from", "harbor"], capsys)
    from evalstats.adapters import read_harbor

    expected = rank_cautions(rank_confidence(read_harbor(HARBOR_JOB), n_boot=2000, seed=0))
    assert expected and payload["cautions"] == expected
    assert all(c in out for c in expected)
    assert report.design_note(3) in payload["notes"]
    code, out, _ = _run(["rank", str(DEMO), "--n-boot", "500"], capsys)
    assert code == 0 and "Caution" not in out and "note:" not in out
    payload = _json(["rank", str(DEMO), "--n-boot", "500"], capsys)
    assert payload["cautions"] == [] and payload["notes"] == []


def _md_table(text: str, header: str) -> list[list[str]]:
    lines = text.splitlines()
    rows = []
    for line in lines[lines.index(header) + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def _check_report_json(text: str, payload: dict[str, Any]) -> None:
    """Every verdict the Markdown report shows is in its JSON."""
    ranks = payload["ranks"]
    rows = _md_table(text, "| Rank | Entry | Score | Rank interval | Could rank first |")
    assert rows == [
        [
            str(r["rank"]),
            r["model"],
            f"{r['score']:.3f}",
            f"{r['best_rank']} to {r['worst_rank']}",
            "yes" if r["could_be_best"] else "no",
        ]
        for r in sorted(ranks["intervals"], key=lambda r: r["rank"])
    ]
    assert set(ranks["top_set"]) == {row[1] for row in rows if row[4] == "yes"}
    pairs = ranks["adjacent"]
    assert _md_table(text, "| Higher | Lower | Gap | Interval | Supported |") == [
        [
            p["higher"],
            p["lower"],
            f"{p['difference']:+.3f}",
            f"[{p['lo']:+.3f}, {p['hi']:+.3f}]",
            "yes" if p["supported"] else "no",
        ]
        for p in pairs
    ]
    n_supported = sum(bool(p["supported"]) for p in pairs)
    assert f"{n_supported} of {len(pairs)} adjacent orderings are supported" in text
    assert ranks["share_adjacent_supported"] == pytest.approx(n_supported / len(pairs))
    lines = text.splitlines()
    assert [line for line in lines if line.startswith("Caution:")] == payload["cautions"]
    notes = [line.removeprefix("Note: ") for line in lines if line.startswith("Note: ")]
    assert all(n in payload["notes"] for n in notes)
    assert report.provenance_line(payload["provenance"]) in lines
    assert ("**Synthetic data.**" in text) == payload["synthetic"]
    bounds = payload["policy_bounds"]
    if bounds is None:
        assert "## Ambiguous runs" not in text
        return
    others = payload["other_statuses"]
    if others:
        listed = sorted(others.items(), key=lambda kv: (-kv[1], kv[0]))  # JSON sorts keys
        assert "(" + ", ".join(f"{k} {v}" for k, v in listed) + ")" in text
    if not any(m["ambiguous_runs"] for m in bounds["models"]):
        assert "hold under every way" not in text
        # "No score depends on how such runs are scored" only when every run is ok or ambiguous.
        assert ("no score here depends" in text) == (not others)
        return
    held = sum(bool(p["identified"]) for p in bounds["adjacent"])
    both = sum(bool(p["robust_and_supported"]) for p in bounds["adjacent"])
    assert (
        f"{held} of {len(bounds['adjacent'])} adjacent orderings hold under every way before "
        f"sampling error, and {both} also with it"
    ) in text
    assert _md_table(text, "| Entry | As scored | Bounds | Ambiguous runs |") == [
        [
            m["model"],
            f"{m['scores']['as_scored']:.3f}",
            f"[{m['lower']:.3f}, {m['upper']:.3f}]",
            str(m["ambiguous_runs"]),
        ]
        for m in bounds["models"]
    ]


def test_every_markdown_verdict_is_in_the_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    statuses = _status_board(tmp_path)
    no_timeout = _status_board(tmp_path, timeout=False)  # no run has an ambiguous status
    clean = tmp_path / "clean.csv"
    pd.read_csv(no_timeout).assign(status="ok").to_csv(clean, index=False)
    robust = tmp_path / "robust.csv"
    _robust_board(1).frame.to_csv(robust, index=False)
    inputs = [
        [str(HARBOR_JOB), "--from", "harbor"],
        [str(statuses), "--n-boot", "200"],
        [str(statuses), "--n-boot", "200", "--ambiguous", "error", "TIMEOUT", "timeout"],
        [str(no_timeout), "--n-boot", "200"],
        [str(no_timeout), "--n-boot", "200", "--ambiguous", "error", "TIMEOUT"],
        [str(clean), "--n-boot", "200"],
        [str(robust), "--n-boot", "200"],
        [str(DEMO), "--n-boot", "200"],
    ]
    cautions: list[str] = []
    for argv in inputs:
        code, text, _ = _run(["report", *argv], capsys)
        assert code == 0
        payload = _json(["report", *argv], capsys)
        _check_report_json(text, payload)
        cautions += payload["cautions"]
    # Both kinds of caution were compared.
    assert any(c.startswith("Caution: the rank intervals order") for c in cautions)
    assert any(c.startswith("Caution: the Imbens and Manski interval") for c in cautions)


def test_json_carries_warnings_version_and_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "small.csv"
    make_results(n_tasks=12, runs=2).frame.to_csv(path, index=False)
    argv = [
        "compare",
        str(path),
        "--a",
        "a",
        "--b",
        "b",
        "--method",
        "bootstrap",
        "--n-boot",
        "500",
    ]
    code, out, err = _run([*argv, "--json"], capsys)
    assert code == 0
    payload = json.loads(out)
    assert any("P-small-boot" in w and "--method" in w for w in payload["warnings"])
    assert "warning:" in err and "P-small-boot" in err
    assert payload["evalstats_version"] == evalstats.__version__
    assert payload["input"]["source"] == "table" and payload["input"]["path"] == str(path)
    assert payload["input"]["outcome"] == "outcome column 'outcome'"
    harbor = _json(
        [
            "power",
            str(HARBOR_JOB),
            "--from",
            "harbor",
            "--a",
            "mock/model-a",
            "--b",
            "mock/model-b",
            "--reward-key",
            "reward",
        ],
        capsys,
    )
    assert harbor["input"]["source"] == "harbor" and harbor["input"]["reward_key"] == "reward"
    inspect = _json(["report", str(ADAPTERS / "inspect" / "json"), "--from", "inspect"], capsys)
    assert inspect["input"]["outcome"] == "scorer 'match'"
    decomposed = _json(
        ["decompose", str(path), "--no-intervals", "--backend", "statsmodels", "--random", "task"],
        capsys,
    )
    assert decomposed["level"] == 0.95
    assert decomposed["warnings"] == [cli.VB_ESTIMATES_WARNING]  # no intervals, still VB


@pytest.mark.parametrize("module", ["statsmodels", "rpy2", "zstandard"])
def test_missing_optional_modules_give_one_line(
    module: str,
    csv_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(*args: object, **kwargs: object) -> None:
        raise ModuleNotFoundError(f"No module named {module!r}", name=module)

    monkeypatch.setattr(cli, "_load", missing)
    code, out, err = _run(["rank", str(csv_path)], capsys)
    assert code == 1 and out == "" and "Traceback" not in err
    assert len(err.splitlines()) == 1 and module in err
    assert "pip install evalstats" not in err  # that PyPI name is another project's (D-058)
    if module != "zstandard":
        assert "@ git+https://github.com/raj200501/noise-floor" in err


@pytest.mark.parametrize(("module", "backend"), [("statsmodels", "statsmodels"), ("rpy2", "lme4")])
def test_a_missing_glmm_backend_gives_its_install_line(
    module: str,
    backend: str,
    csv_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, module, None)  # as if it were not installed
    code, out, err = _run(["decompose", str(csv_path), "--backend", backend], capsys)
    assert code == 1 and out == "" and len(err.splitlines()) == 1
    assert "@ git+https://github.com/raj200501/noise-floor" in err


def test_a_zstd_log_without_zstandard_gives_one_line(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "zstandard", None)
    code, _, err = _run(["report", str(ZSTD_LOGS), "--from", "inspect"], capsys)
    if sys.version_info >= (3, 14):  # the standard library reads zstd members itself
        assert code == 0
    else:
        assert code == 1 and len(err.splitlines()) == 1 and "zstandard" in err
        assert "Traceback" not in err


def test_broken_pipe_and_interrupts_end_quietly(
    csv_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise BrokenPipeError

    with monkeypatch.context() as patch:
        patch.setattr(cli, "_emit", broken)
        assert _run(["compare", str(csv_path), "--a", "a", "--b", "b"], capsys)[::2] == (0, "")

    def interrupted(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_load", interrupted)
    assert cli.main(["rank", str(csv_path)]) == 130


def test_broken_pipe_in_a_real_process(csv_path: Path) -> None:
    read_end, write_end = os.pipe()
    os.close(read_end)  # nobody reads: every write to the pipe fails
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from evalstats.cli import main; sys.exit(main(sys.argv[1:]))",
                "compare",
                str(csv_path),
                "--a",
                "a",
                "--b",
                "b",
            ],
            stdout=write_end,
            stderr=subprocess.PIPE,
            timeout=120,
            check=False,
        )
    finally:
        os.close(write_end)
    assert proc.returncode == 0 and proc.stderr == b""


class _ClosedPipe:
    """A stream whose reader went away: every write fails as a closed pipe does."""

    def write(self, text: str) -> int:
        raise BrokenPipeError

    def flush(self) -> None:
        raise BrokenPipeError


def test_a_closed_stderr_does_not_stop_the_output(
    csv_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "stderr", _ClosedPipe())
    # --marginal warns on stderr while the command runs; the result still reaches stdout.
    assert cli.main(["rank", str(csv_path), "--marginal", "--n-boot", "300"]) == 0
    assert "95% marginal rank intervals" in capsys.readouterr().out
    assert cli.main(["compare", "missing.csv", "--a", "a", "--b", "b"]) == 1  # the error is lost


def test_a_closed_stderr_in_a_real_process(csv_path: Path) -> None:
    read_end, write_end = os.pipe()
    os.close(read_end)  # nobody reads stderr: every write to it fails
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from evalstats.cli import main; sys.exit(main(sys.argv[1:]))",
                "rank",
                str(csv_path),
                "--marginal",
                "--n-boot",
                "300",
            ],
            stdout=subprocess.PIPE,
            stderr=write_end,
            timeout=120,
            check=False,
        )
    finally:
        os.close(write_end)
    assert proc.returncode == 0 and b"95% marginal rank intervals" in proc.stdout


def test_fit_failures_and_r_errors_give_one_line(
    csv_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    class RRuntimeError(Exception):  # rpy2's error class, by name
        pass

    errors: list[BaseException] = [
        FitFailedError("no optimizer converged"),
        RRuntimeError("Error in glmer(f):\n  bad formula"),
    ]
    expected = [
        "the model could not be fitted: no optimizer converged",
        "R: Error in glmer(f): bad",
    ]
    for error, text in zip(errors, expected, strict=True):

        def fail(*args: object, error: BaseException = error, **kwargs: object) -> None:
            raise error

        monkeypatch.setattr(cli, "decompose", fail)
        code, out, err = _run(["decompose", str(csv_path)], capsys)
        assert code == 1 and out == "" and len(err.splitlines()) == 1 and text in err

    def other(*args: object, **kwargs: object) -> None:
        raise ModuleNotFoundError("No module named 'elsewhere'", name="elsewhere")

    monkeypatch.setattr(cli, "decompose", other)
    with pytest.raises(ModuleNotFoundError):  # an unexpected missing module is not hidden
        cli.main(["decompose", str(csv_path)])


def test_one_entry_report_renders_its_score_and_bounds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = make_results(n_tasks=6, runs=2, models=("a",), p=(0.9,)).frame
    frame["status"] = "ok"
    frame.loc[0, "status"] = "timeout"
    path = tmp_path / "one.csv"
    frame.to_csv(path, index=False)
    code, out, _ = _run(["report", str(path)], capsys)
    assert code == 0 and "there is nothing to rank" in out
    assert "| Rank |" not in out and "## Adjacent orderings" not in out
    expected = score_interval(read_results(path), "a", method="cluster_t")
    lo, hi = max(0.0, expected.interval.lo), min(1.0, expected.interval.hi)
    assert f"| a | {expected.interval.estimate:.3f} | [{lo:.3f}, {hi:.3f}] | 6 | 2 |" in out
    assert expected.interval.hi > 1 and "cut to [0, 1]" in out
    assert "## Ambiguous runs" in out and "the score's bounds cover every way" in out
    payload = _json(["report", str(path)], capsys)
    assert payload["ranks"] is None and payload["skipped"] == "one entry: there is nothing to rank"
    assert payload["score"]["interval"]["lo"] == pytest.approx(lo)
    assert payload["score"]["interval"]["hi"] == pytest.approx(hi)
    assert payload["score"]["uncut"]["hi"] == pytest.approx(expected.interval.hi)
    assert payload["policy_bounds"]["models"][0]["ambiguous_runs"] == 1


def test_confidence_report_and_the_cli_render_the_same_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from evalstats import confidence_report

    frame = make_results(n_tasks=6, runs=2, models=("a",), p=(0.9,)).frame
    frame["status"] = "ok"
    frame.loc[0, "status"] = "timeout"
    frame.loc[1, "status"] = "error"
    one = tmp_path / "one.csv"
    frame.to_csv(one, index=False)
    texts = {}
    for path in (one, _status_board(tmp_path)):  # one entry, then three
        texts[path] = confidence_report(
            read_results(path), source="table", outcome="outcome column 'outcome'"
        )
        code, out, _ = _run(["report", str(path)], capsys)
        assert code == 0 and out == texts[path]
    assert "there is nothing to rank" in texts[one]
    assert "neither ok nor ambiguous (error 1)" in texts[one]


def test_policy_exclude_refuses_to_drop_an_entry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = make_results(n_tasks=10, runs=2, models=("a", "b", "c"), p=(0.6, 0.5, 0.4)).frame
    frame["status"] = "ok"
    frame.loc[frame["model"] == "c", "status"] = "infra_error"  # no unambiguous run of c
    path = tmp_path / "runs.csv"
    frame.to_csv(path, index=False)
    code, out, err = _run(["rank", str(path), "--policy", "exclude"], capsys)
    assert code == 1 and out == ""
    assert "--policy exclude leaves no runs of 'c': every one of its runs has an ambiguous" in err
    payload = _json(["rank", str(path), "--policy", "fail", "--n-boot", "200"], capsys)
    assert {i["model"]: i["score"] for i in payload["intervals"]}["c"] == 0.0


def test_unknown_models_list_close_matches(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "names.csv"
    models = ("synth-alpha", "synth-beta")
    make_results(n_tasks=5, runs=1, models=models, p=(0.6, 0.5)).frame.to_csv(path, index=False)
    code, _, err = _run(["compare", str(path), "--a", "synth-alpah", "--b", "synth-beta"], capsys)
    assert code == 1 and "unknown model: 'synth-alpah'; did you mean 'synth-alpha'" in err
    assert "(the input has 2 models: 'synth-alpha', 'synth-beta')" in err
    code, _, err = _run(["power", str(path), "--a", "zzz", "--b", "synth-beta"], capsys)
    assert code == 1 and "unknown model: 'zzz' (the input has 2 models" in err


def test_rank_and_compare_are_seeded_by_default(
    csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = cli.build_parser()
    for command in ("compare", "rank", "report"):
        extra = ["--a", "a", "--b", "b"] if command == "compare" else []
        assert parser.parse_args([command, "x.csv", *extra]).seed == 0
    argv = ["rank", str(csv_path), "--n-boot", "300"]
    first, second = _json(argv, capsys), _json(argv, capsys)
    assert (
        first["intervals"]
        == second["intervals"]
        == _json([*argv, "--seed", "0"], capsys)["intervals"]
    )
    assert first["critical_value"] == second["critical_value"]
    argv = [
        "compare",
        str(csv_path),
        "--a",
        "a",
        "--b",
        "b",
        "--method",
        "bootstrap",
        "--n-boot",
        "300",
    ]
    assert _json(argv, capsys)["difference"] == _json(argv, capsys)["difference"]


def test_power_on_one_run_data_uses_the_task_differences(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = make_results(n_tasks=30, runs=1)
    path = tmp_path / "one_run.csv"
    results.frame.to_csv(path, index=False)
    argv = ["power", str(path), "--a", "a", "--b", "b"]  # the default grid
    code, out, err = _run(argv, capsys)
    assert code == 0 and "cannot be told apart" in err and "understate" not in err
    d = results.paired("a", "b").differences
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
    own = z * math.sqrt(np.var(d, ddof=1) / 30)  # the input's own size: 30 tasks, 1 run
    lines = out.splitlines()
    assert lines[2] == (
        f"at the input's size, 30 shared tasks and 1 run per entry and task (the median): {own:.4f}"
    )
    assert lines[3].split() == ["tasks", "runs", "mde"]  # the grid follows
    payload = _json(argv, capsys)
    size = payload["input_size"]
    assert (size["tasks"], size["runs"], size["median_runs"]) == (30, 1, 1.0)
    assert size["mde"] == pytest.approx(own)
    grid = [(t, k) for t in (50, 100, 200, 500) for k in (1, 3, 5)]
    assert [(r["tasks"], r["runs"]) for r in payload["rows"]] == grid
    assert all(math.isfinite(row["mde"]) for row in payload["rows"])
    assert payload["design"]["within_task_var"] == 0.0
    assert any("cannot be told apart" in n for n in payload["notes"])
    frame = make_results(n_tasks=30, runs=3).frame
    frame = frame[~(frame["task"].isin(["t000", "t001"]) & (frame["run"].astype(int) > 0))]
    mixed = tmp_path / "mixed.csv"
    frame.to_csv(mixed, index=False)
    payload = _json(["power", str(mixed), "--a", "a", "--b", "b"], capsys)
    assert any("2 of 30 shared tasks" in n and "conservative" in n for n in payload["notes"])
    assert (payload["input_size"]["tasks"], payload["input_size"]["runs"]) == (30, 3)
    # Two runs of a and three of b on every task: the median, 2.5, is rounded down.
    uneven = make_results(n_tasks=20, runs=3)
    frame = uneven.frame
    frame = frame[~((frame["model"] == "a") & (frame["run"].astype(int) == 2))]
    path = tmp_path / "uneven.csv"
    frame.to_csv(path, index=False)
    code, out, _ = _run(["power", str(path), "--a", "a", "--b", "b"], capsys)
    assert code == 0 and "2 runs per entry and task (the median, 2.5, rounded down)" in out
    size = _json(["power", str(path), "--a", "a", "--b", "b"], capsys)["input_size"]
    design = evalstats.design_from_results(read_results(path), "a", "b")
    assert (size["runs"], size["median_runs"]) == (2, 2.5)
    assert size["mde"] == pytest.approx(evalstats.mde(design, 20, 2))
    # One run of a and three of b: still the fallback, and rows with one run understate it.
    frame = uneven.frame
    frame = frame[~((frame["model"] == "a") & (frame["run"].astype(int) > 0))]
    path = tmp_path / "one_and_three.csv"
    frame.to_csv(path, index=False)
    code, _, err = _run(["power", str(path), "--a", "a", "--b", "b"], capsys)
    assert code == 0 and "cannot be told apart" in err
    assert "rows with fewer runs than the input has understate the MDE" in err


def test_compare_and_power_refuse_degenerate_requests(
    tmp_path: Path, csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "one_task.csv"
    make_results(n_tasks=1, runs=3).frame.to_csv(path, index=False)
    for method in ("bootstrap", "bca"):
        code, _, err = _run(
            ["compare", str(path), "--a", "a", "--b", "b", "--method", method], capsys
        )
        assert code == 1 and f"--method {method} needs at least 2 shared tasks" in err
    assert cli.main(["compare", str(path), "--a", "a", "--b", "b"]) == 0  # cluster_t still runs
    capsys.readouterr()
    for command in ("compare", "power"):
        code, _, err = _run([command, str(csv_path), "--a", "a", "--b", "a"], capsys)
        assert code == 1 and "--a and --b name the same model" in err


def test_provenance_line_counts_match_the_frame(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _status_board(tmp_path)
    frame = pd.read_csv(path)
    frame = frame[
        ~((frame["model"] == "a") & frame["task"].isin(["t010", "t011"]) & (frame["run"] == 2))
    ]
    frame.to_csv(path, index=False)
    code, out, _ = _run(["report", str(path), "--n-boot", "200"], capsys)
    assert code == 0
    line = next(line for line in out.splitlines() if line.startswith("Input: "))
    runs = frame.groupby(["model", "task"]).size()
    assert line.startswith("Input: a results table (outcome column 'outcome'); ")
    assert (
        f"{frame['model'].nunique()} entries, {frame['task'].nunique()} tasks, {len(frame)} runs"
        in line
    )
    assert f"min {runs.min()}, median {runs.median():g}, max {runs.max()}" in line
    counts = frame["status"].value_counts()
    assert "statuses " + ", ".join(f"{k} {v}" for k, v in counts.items()) in line
    assert line.endswith(f"evalstats {evalstats.__version__}.")
    payload = _json(["report", str(path), "--n-boot", "200"], capsys)
    info = payload["provenance"]
    assert (info["entries"], info["tasks"], info["runs"]) == (3, 12, len(frame))
    assert info["runs_per_task"] == {"min": 2, "median": 3.0, "max": 3}
    assert info["status_counts"] == {str(k): int(v) for k, v in counts.items()}
    assert provenance_line(info) == line


def test_smallest_rank_cells_match_the_coverage_study() -> None:
    cells = json.loads((ROOT / "artifacts" / "e0" / "coverage.json").read_text())["cells"]
    tasks: dict[str, dict[str, int]] = {}
    for c in cells:
        if c["method"].startswith("rank_"):
            tasks.setdefault(c["method"], {})[c["cell"]] = c["params"]["n_tasks"]
    sim, marg = tasks.pop("rank_simultaneous"), tasks.pop("rank_marginal")
    assert tasks == {}  # no other kind of rank interval was checked
    assert sim["R-small-sim"] == report.SMALLEST_RANK_CELL_TASKS == min(sim.values())
    assert min(*sim.values(), *marg.values()) == report.SMALLEST_RANK_CELL_TASKS
    assert marg["R-tb2-marg"] == report.SMALLEST_MARGINAL_RANK_CELL_TASKS == min(marg.values())


def test_help_is_plain_and_options_name_their_caveats(
    csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    helps = []
    for argv in ([], *([c] for c in cli.SUBCOMMANDS)):
        with pytest.raises(SystemExit):
            cli.main([*argv, "--help"])
        helps.append(capsys.readouterr().out)
    assert all("``" not in text for text in helps)
    assert cli.DESCRIPTION in helps[0]
    rank_help = " ".join(helps[1 + list(cli.SUBCOMMANDS).index("rank")].split())
    assert "known issue N2" in rank_help
    payload = _json(
        ["compare", str(csv_path), "--a", "a", "--b", "b", "--method", "mover_wilson"], capsys
    )
    expected = paired_difference(read_results(csv_path), "a", "b", method="mover_wilson")
    assert payload["difference"]["method"] == expected.difference.method
    assert payload["difference"]["lo"] == pytest.approx(expected.difference.lo)


def test_every_option_has_help_and_a_missing_input_is_named_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    subparsers = cli.build_parser()._subparsers
    assert subparsers is not None
    commands = subparsers._group_actions[0].choices
    bare = [
        (name, action.option_strings)
        for name, sub in commands.items()
        for action in sub._actions
        if action.option_strings and not action.help
    ]
    assert bare == []
    with pytest.raises(SystemExit):
        cli.main(["rank"])
    err = capsys.readouterr().err
    assert err.rstrip().endswith("required: input")  # not INPUT, the extra SWE-bench inputs
    tabs = tmp_path / "runs.csv"
    tabs.write_text("model\ttask\trun\toutcome\na\tt1\t0\t1\nb\tt1\t0\t0\n")
    code, _, err = _run(["rank", str(tabs)], capsys)
    assert code == 1 and "separated by tabs" in err and "--model-col" not in err


def test_every_option_with_a_default_names_it_in_its_help() -> None:
    subparsers = cli.build_parser()._subparsers
    assert subparsers is not None
    unnamed = []
    for name, sub in subparsers._group_actions[0].choices.items():
        formatter = sub._get_formatter()
        for action in sub._actions:
            default = action.default
            if (
                not action.option_strings
                or default is None
                or default is argparse.SUPPRESS
                or isinstance(default, bool)
                or default == []
            ):
                continue  # a flag, or an option with no default to name
            text = formatter._expand_help(action)
            values = default if isinstance(default, list) else [default]
            if "default" not in text or not all(str(v) in text for v in values):
                unnamed.append((name, action.option_strings, text))
    assert unnamed == []  # D-072
    report = subparsers._group_actions[0].choices["report"].format_help()
    assert "confidence level (default: 0.95)" in " ".join(report.split())
    power = subparsers._group_actions[0].choices["power"].format_help()
    assert "(default: 50 100 200 500)" in " ".join(power.split())


def test_marginal_ranks_warn_on_stderr_and_keep_the_json(
    csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = _run(
        ["rank", str(csv_path), "--marginal", "--n-boot", "300", "--json"], capsys
    )
    assert code == 0 and "warning: marginal rank intervals have a known issue (N2)" in err
    payload = json.loads(out)
    assert any("(N2)" in w for w in payload["warnings"]) and payload["simultaneous"] is False
    expected = rank_confidence(read_results(csv_path), simultaneous=False, n_boot=300, seed=0)
    assert [(i["model"], i["best_rank"], i["worst_rank"]) for i in payload["intervals"]] == [
        (r.model, r.best_rank, r.worst_rank) for r in expected.intervals
    ]
    assert "known issue (N2)" in render_report(expected, title="m")
    code, _, err = _run(["rank", str(csv_path), "--n-boot", "300"], capsys)
    assert code == 0 and "N2" not in err


def test_input_errors_say_what_to_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = _run(["report", str(HARBOR_JOB)], capsys)
    assert code == 1 and "is a directory" in err and "--from harbor" in err
    path = tmp_path / "renamed.csv"
    frame = make_results(n_tasks=4, runs=2).frame.rename(columns={"model": "entry", "run": "trial"})
    frame.to_csv(path, index=False)
    code, _, err = _run(["rank", str(path)], capsys)
    assert code == 1 and "missing columns: model, run" in err
    assert "entry, task, trial, outcome" in err  # the file's own columns, named once
    assert err.count("entry, task, trial, outcome") == 1
    assert "--model-col" in err and "--run-col ''" in err
    argv = ["rank", str(path), "--model-col", "entry", "--run-col", "trial", "--n-boot", "200"]
    assert cli.main(argv) == 0


def _decomposition(backend: str, interval: str, messages: tuple[str, ...] = ()) -> Decomposition:
    component = VarianceComponent(
        name="task",
        kind="random",
        variance=1.0,
        share=0.5,
        lo=0.8,
        hi=1.2,
        interval_method=interval,
    )
    return Decomposition(
        backend=backend,
        formula="outcome ~ 1 + (1 | task)",
        n_obs=240,
        level=0.95,
        components=(component,),
        fixed_effects={},
        converged=True,
        messages=messages,
    )


def test_decompose_warns_about_variational_bayes_intervals(
    csv_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    vb = _decomposition(
        "statsmodels 0.15.0 BinomialBayesMixedGLM (variational Bayes)",
        "vb_posterior",
        ("VB fitting did not converge",),
    )
    monkeypatch.setattr(cli, "decompose", lambda *args, **kwargs: vb)
    code, out, err = _run(["decompose", str(csv_path)], capsys)
    assert code == 0 and "converged: False" in out
    assert "warning: statsmodels' variational-Bayes posterior intervals (vb_posterior)" in err
    assert "approximate and have no coverage check" in err
    assert "R with lme4" in err and "--no-intervals" in err and "evalstats[r] @ git+" in err
    assert "narrower" not in err and "profile-likelihood" not in err  # no width comparison
    payload = _json(["decompose", str(csv_path)], capsys)
    assert payload["converged"] is False and payload["level"] == 0.95
    assert any("vb_posterior" in w for w in payload["warnings"])
    # Without intervals the point estimates still come from variational Bayes: say so.
    code, _, err = _run(["decompose", str(csv_path), "--no-intervals"], capsys)
    assert code == 0 and "vb_posterior" not in err and len(err.splitlines()) == 1
    assert "warning: statsmodels' variational-Bayes fit gives approximate variance estimates" in err
    payload = _json(["decompose", str(csv_path), "--no-intervals"], capsys)
    assert payload["warnings"] == [cli.VB_ESTIMATES_WARNING]
    lme4 = _decomposition("lme4 1.1-35.5 via rpy2", "profile")
    monkeypatch.setattr(cli, "decompose", lambda *args, **kwargs: lme4)
    code, out, err = _run(["decompose", str(csv_path)], capsys)
    assert code == 0 and err == "" and "converged: True" in out
    payload = _json(["decompose", str(csv_path)], capsys)
    assert payload["warnings"] == [] and payload["converged"] is True
    assert _run(["decompose", str(csv_path), "--no-intervals"], capsys)[2] == ""


def test_the_real_statsmodels_backend_gets_the_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "small.csv"
    make_results(n_tasks=15, runs=2).frame.to_csv(path, index=False)
    code, _, err = _run(
        ["decompose", str(path), "--backend", "statsmodels", "--random", "task"], capsys
    )
    assert code == 0 and "variational-Bayes posterior intervals (vb_posterior)" in err


def test_compare_rank_and_power_count_runs_that_are_not_ok(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from evalstats.adapters import read_harbor

    frame = read_harbor(HARBOR_JOB).frame
    pair = ["--a", "mock/model-a", "--b", "mock/model-b"]
    for command in (["compare", *pair], ["rank"], ["power", *pair]):
        code, out, err = _run(
            [command[0], str(HARBOR_JOB), "--from", "harbor", *command[1:], "--json"], capsys
        )
        assert code == 0
        counts = json.loads(out)["status_counts"]
        for model, rows in frame.groupby("model"):
            bad = rows[rows["status"] != "ok"]
            assert counts[model]["runs"] == len(rows) and counts[model]["not_ok"] == len(bad)
            labels = (bad["status"] + "/" + bad["status_reason"]).value_counts()
            assert counts[model]["by_status"] == {str(k): int(v) for k, v in labels.items()}
            assert f"note: {model}: {len(bad)} of {len(rows)} runs are not ok (" in err


def test_a_narrow_critical_value_is_cautioned_without_a_conflict() -> None:
    # Synthetic: 3 entries on 4 tasks, where the bootstrap critical value is below the paired t.
    results = make_results(n_tasks=4, runs=2, models=("a", "b", "c"), p=(0.9, 0.5, 0.1), seed=1)
    ranks = rank_confidence(results, n_boot=300, seed=0)
    assert ranks.critical_value < stats.t.ppf(0.975, df=ranks.n_tasks - 1)
    assert not any(p.supported_simultaneous and not p.supported for p in ranks.adjacent)
    cautions = rank_cautions(ranks)
    assert len(cautions) == 1 and cautions[0].startswith("Caution: with 4 tasks the bootstrap")
    assert "so the simultaneous intervals behind these ranks" in cautions[0]
    assert cautions[0] in render_report(ranks, title="synthetic")
    # Marginal intervals have one critical value per entry; the caution names them as such.
    marginal = rank_confidence(results, simultaneous=False, n_boot=300, seed=0)
    assert marginal.critical_value < stats.t.ppf(0.975, df=marginal.n_tasks - 1)
    cautions = rank_cautions(marginal)
    assert len(cautions) == 1 and "simultaneous" not in cautions[0]
    assert cautions[0].startswith(
        "Caution: with 4 tasks the largest of the entries' bootstrap critical values ("
    )
    assert "so the marginal intervals behind these ranks" in cautions[0]
    assert cautions[0] in render_report(marginal, title="synthetic")
    pair = make_results(n_tasks=4, runs=2, models=("a", "b"), p=(0.9, 0.1), seed=1)
    assert rank_cautions(rank_confidence(pair, n_boot=300, seed=0)) == []  # nothing else to order


def test_marginal_rank_intervals_get_their_own_design_note(
    csv_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 40 tasks: the smallest simultaneous rank design in E0, but below the marginal one.
    assert report.design_note(40) is None
    note = report.design_note(40, simultaneous=False)
    assert note is not None and note.startswith(
        "no coverage check exists for marginal rank intervals at 40 tasks"
    )
    assert "cell R-tb2-marg" in note
    smallest = report.SMALLEST_MARGINAL_RANK_CELL_TASKS
    assert report.design_note(smallest, simultaneous=False) is None
    argv = ["rank", str(csv_path), "--marginal", "--n-boot", "300"]
    code, out, _ = _run(argv, capsys)
    assert code == 0 and f"note: {note}" in out
    assert _json(argv, capsys)["notes"] == [note]
    code, out, _ = _run(["rank", str(csv_path), "--n-boot", "300"], capsys)
    assert code == 0 and "note:" not in out
    marginal = rank_confidence(read_results(csv_path), simultaneous=False, n_boot=300, seed=0)
    assert f"Note: {note}" in render_report(marginal, title="synthetic")


def test_rank_counts_the_tasks_policy_exclude_empties(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """D-070: a task whose every run --policy exclude leaves out is counted with the drops, and
    rank's error names scored runs, not attempts."""
    rows = ["model,task,run,outcome,status"]
    for m in "ABC":
        for t in range(1, 7):
            if m == "C" and t == 5:
                continue  # C never ran t5
            timeout = t == 6 or (m == "B" and t == 4)
            rows.append(f"{m},t{t},1,{(t + ord(m)) % 2},{'timeout' if timeout else 'ok'}")
    path = tmp_path / "pol.csv"
    path.write_text("\n".join(rows) + "\n")
    code, out, _ = _run(["rank", str(path), "--policy", "exclude", "--n-boot", "200"], capsys)
    assert code == 0
    assert out.splitlines()[0] == (
        "3 models on 3 shared tasks (2 tasks dropped: some model has no scored run on them; "
        "1 more: --policy exclude left out every run on them)"
    )
    code, out, _ = _run(["rank", str(path), "--policy", "fail", "--n-boot", "200"], capsys)
    assert code == 0 and out.splitlines()[0] == (
        "3 models on 5 shared tasks (1 tasks dropped: some model has no scored run on them)"
    )
    path.write_text(
        "model,task,run,outcome,status\n"
        + "".join(f"A,t{t},1,1,ok\nB,t{t},1,1,{'ok' if t == 1 else 'timeout'}\n" for t in (1, 2, 3))
    )
    code, _, err = _run(["rank", str(path), "--policy", "exclude"], capsys)
    assert code == 1
    assert "need at least 2 tasks on which every model has a scored run" in err
