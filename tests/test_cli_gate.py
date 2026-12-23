"""``evalstats gate``: exit codes, JSON, the Markdown summary, and the CI example's command.

Every input is synthetic (tests/synth.py and fixtures/demo/synthetic_results.csv, whose rows
are marked synthetic), so no number here is a model result.
"""

import hashlib
import json
import math
import shlex
from pathlib import Path
from typing import Any

import pytest
import yaml

from evalstats import EvalResults, cli, gate
from synth import make_results

ROOT = Path(__file__).resolve().parent.parent
DEMO = "fixtures/demo/synthetic_results.csv"  # relative to ROOT, as the golden records it
GOLDEN = Path(__file__).parent / "golden" / "gate.json"
GOLDEN_ARGS = [
    "gate",
    DEMO,
    "--baseline",
    "synth-alpha",
    "--candidate",
    "synth-beta",
    "--candidate",
    "synth-delta",
    "--json",
]


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = cli.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _synthetic() -> EvalResults:
    """Synthetic rows: base at 0.5, better at 0.7, worse at 0.3 (a planted regression)."""
    models, p = ("base", "better", "worse"), (0.5, 0.7, 0.3)
    return make_results(n_tasks=40, runs=3, models=models, p=p)


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    path = tmp_path / "runs.csv"
    _synthetic().frame.to_csv(path, index=False)
    return path


def test_gate_passes_with_exit_0_and_fails_a_planted_regression_with_exit_3(
    runs: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = _run(["gate", str(runs), "--baseline", "base", "--candidate", "better"], capsys)
    assert code == gate.EXIT_PASS == 0
    assert "PASS" in out and "the gate detects a regression of" in out
    assert "a smaller regression can pass" in out  # the MDE as a power statement
    assert "candidate - baseline" in out and "95% CI" in out
    code, out, _ = _run(["gate", str(runs), "--baseline", "base", "--candidate", "worse"], capsys)
    assert code == gate.EXIT_FAIL == 3
    assert "FAIL worse: regression supported" in out
    # Several candidates: the gate fails if any does.
    argv = [
        "gate",
        str(runs),
        "--baseline",
        "base",
        "--candidate",
        "better",
        "--candidate",
        "worse",
    ]
    assert _run(argv, capsys)[0] == 3


def test_gate_data_errors_exit_1(
    runs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["gate", str(tmp_path / "missing.csv"), "--baseline", "base", "--candidate", "better"]
    code, out, err = _run(argv, capsys)
    assert code == gate.EXIT_DATA_ERROR == 1 and out == "" and "missing.csv" in err
    code, _, err = _run(
        ["gate", str(runs), "--baseline", "nobody", "--candidate", "better"], capsys
    )
    assert code == 1 and "unknown model 'nobody'" in err
    # A candidate without rows on a baseline task stops the gate only with --missing error.
    frame = make_results(n_tasks=40, runs=3, models=("base", "new"), p=(0.5, 0.5)).frame
    short = tmp_path / "short.csv"
    frame.loc[~((frame["model"] == "new") & (frame["task"] == "t000"))].to_csv(short, index=False)
    argv = ["gate", str(short), "--baseline", "base", "--candidate", "new", "--missing", "error"]
    code, _, err = _run(argv, capsys)
    assert code == 1 and "no rows on 1 of the baseline's 40 tasks" in err
    assert "(--missing error)" in err and "missing='" not in err  # the flag, not the keyword
    code, _, err = _run([*argv[:-1], "drop"], capsys)
    assert code in (0, 3) and "--missing drop leaves them out" in err and "missing='" not in err


def test_gate_usage_errors_exit_2(runs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = ["gate", str(runs), "--baseline", "base", "--candidate", "better"]
    for extra, message in [
        (["--margin", "2"], "margin must be in (0, 1)"),
        (["--level", "1.5"], "level must be in (0, 1)"),
        (["--power", "0.3"], "power must be in [0.5, 1)"),
        (["--candidate", "base"], "also listed as a candidate"),
        (["--candidate", "better"], "candidate listed twice"),
        (["--ambiguous", "ok"], "--ambiguous cannot list 'ok'"),
    ]:
        code, out, err = _run([*base, *extra], capsys)
        assert code == gate.EXIT_USAGE_ERROR == 2, extra
        assert out == "" and message in err, extra
    # argparse's own usage errors exit 2 as well.
    with pytest.raises(SystemExit) as exc:
        cli.main(["gate", str(runs), "--baseline", "base"])
    assert exc.value.code == 2 and "--candidate" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        cli.main([*base, "--method", "bca"])  # no paired bca cell in E0: not offered
    assert exc.value.code == 2


def test_gate_json_carries_every_field(runs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["gate", str(runs), "--baseline", "base", "--candidate", "worse", "--json"]
    code, out, _ = _run(argv, capsys)
    payload = json.loads(out)
    assert code == payload["exit_code"] == 3
    result = gate.gate(_synthetic(), "base", ["worse"])
    fields = {
        "alpha_one_sided",
        "baseline",
        "decision",
        "exit_code",
        "level",
        "margin",
        "method",
        "missing",
        "mode",
        "n_baseline_tasks",
        "notes",
        "power",
        "rows",
        "synthetic",
    }
    added = {"passed", "schema_version", "evalstats_version", "input", "input_sha256", "warnings"}
    assert fields | added <= set(payload)
    assert payload["passed"] is False and payload["decision"] == result.decision == "fail"
    assert payload["schema_version"] == cli.GATE_SCHEMA_VERSION
    digest = hashlib.sha256(runs.read_bytes()).hexdigest()
    assert payload["input_sha256"] == {str(runs): digest}
    (row,) = payload["rows"]
    assert row["candidate"] == "worse" and row["failed"] is True
    assert row["mde"] == pytest.approx(result.rows[0].mde)
    assert row["comparison"]["difference"]["estimate"] == pytest.approx(
        result.rows[0].comparison.difference.estimate
    )
    assert "supported" in row["comparison"]


def _close(a: Any, b: Any, where: str = "") -> None:
    """Equal JSON values, with floats equal to a relative 1e-9."""
    if isinstance(a, float) or isinstance(b, float):
        assert isinstance(a, int | float) and isinstance(b, int | float), where
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12), where
    elif isinstance(a, dict):
        assert isinstance(b, dict) and sorted(a) == sorted(b), where
        for key in a:
            _close(a[key], b[key], f"{where}.{key}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _close(x, y, f"{where}[{i}]")
    else:
        assert a == b, where


def test_gate_json_matches_the_golden(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regenerate with: evalstats gate <GOLDEN_ARGS> > tests/golden/gate.json, from the repo root.
    monkeypatch.chdir(ROOT)
    code, out, _ = _run(GOLDEN_ARGS, capsys)
    payload = json.loads(out)
    golden = json.loads(GOLDEN.read_text())
    assert code == golden["exit_code"] == 3 and payload["synthetic"] is True
    assert payload.pop("evalstats_version") == cli.__version__
    golden.pop("evalstats_version")
    _close(payload, golden)


def test_summary_md_appends_the_markdown_summary(
    runs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    summary = tmp_path / "summary.md"
    argv = ["gate", str(runs), "--baseline", "base", "--candidate", "better"]
    assert _run([*argv, "--summary-md", str(summary)], capsys)[0] == 0
    first = summary.read_text()
    assert first.startswith("### evalstats gate: PASS") and "| candidate |" in first
    assert _run([*argv[:-1], "worse", "--summary-md", str(summary)], capsys)[0] == 3
    text = summary.read_text()
    assert text.startswith(first) and "\n\n### evalstats gate: FAIL" in text
    # A summary that cannot be written is a data error, named as such.
    code, _, err = _run([*argv, "--summary-md", str(tmp_path / "no" / "dir" / "s.md")], capsys)
    assert code == 1 and "cannot write --summary-md" in err


def test_gate_help_states_the_exit_codes(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["gate", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "Exit codes: 0 pass; 3 fail" in text and "2 usage error" in text
    assert "a --summary-md file that cannot be written" in text  # exit 1, as tested above
    assert "evalstats.gate.gate" in text and "Exploratory" in text
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "3 gate: fail" in " ".join(capsys.readouterr().out.split())


def test_the_ci_example_gate_command_parses() -> None:
    workflow = yaml.safe_load((ROOT / "docs" / "examples" / "ci-gate.yml").read_text())
    (step,) = [s for s in workflow["jobs"]["gate"]["steps"] if s.get("name") == "Gate"]
    argv = shlex.split(step["run"])
    assert argv[:2] == ["evalstats", "gate"]
    args = cli.build_parser().parse_args(argv[1:])
    assert (args.command, args.baseline, args.candidate) == ("gate", "main", ["candidate"])
    assert args.summary_md == "$GITHUB_STEP_SUMMARY" and args.missing == "fail"
    assert cli.build_parser().parse_args([*argv[1:], "--margin", "0.02"]).margin == 0.02


def test_a_closed_pipe_keeps_the_gate_decision(
    runs: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise BrokenPipeError

    monkeypatch.setattr(cli, "_emit", broken)
    argv = ["gate", str(runs), "--baseline", "base", "--candidate", "worse"]
    assert _run(argv, capsys)[::2] == (3, "")  # `| head` must not turn a fail into a pass
    assert _run([*argv[:-1], "better"], capsys)[::2] == (0, "")


def test_only_json_output_hashes_the_inputs(
    runs: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unused(path: Path) -> str:
        raise AssertionError(f"{path} was hashed for text output")

    monkeypatch.setattr(cli, "_sha256", unused)  # a job directory would be read in full
    argv = ["gate", str(runs), "--baseline", "base", "--candidate", "better"]
    assert _run(argv, capsys)[0] == 0


def test_input_digests_cover_directories(tmp_path: Path) -> None:
    job = tmp_path / "job"
    (job / "trial").mkdir(parents=True)
    (job / "trial" / "result.json").write_text("{}")
    (job / "config.json").write_text("{}")
    (job / "trial" / "loop").symlink_to(job, target_is_directory=True)  # not followed
    first = cli._sha256(job)
    assert first == cli._sha256(job)
    (job / "config.json").write_text('{"changed": true}')
    assert cli._sha256(job) != first
