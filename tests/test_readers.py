"""The table readers and concat, on synthetic rows (labeled synthetic) and committed files."""

import gzip
import io
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pandas._libs.parsers import STR_NA_VALUES

from evalstats import EvalResults, SchemaError
from evalstats import readers as readers_module
from evalstats.adapters import inspect as inspect_adapter
from evalstats.adapters import read_inspect, read_swebench
from evalstats.readers import concat, read_csv, read_jsonl, read_results
from noisefloor.reanalysis import e2
from synth import make_results

REPO = Path(__file__).resolve().parents[1]
# Synthetic; `make demo`, docs/examples, and the E0 cross-check read it with read_csv.
DEMO = REPO / "fixtures" / "demo" / "synthetic_results.csv"
# Pinned third-party outcomes with a license line and a canary line on top. It holds every
# submission, including the entries prereg/0001 excludes, so reading it is not the E2 analysis.
SNAPSHOT = REPO / "data" / "snapshots" / "tb2-572b2614" / "trials.csv.gz"
INSPECT = REPO / "tests" / "fixtures" / "adapters" / "inspect"
SWEBENCH = REPO / "tests" / "fixtures" / "adapters" / "swebench" / "run-5.0.2"
COLUMN_FLAGS = ("--model-col", "--task-col", "--run-col", "--outcome-col")
ODD_MODELS = ("nan", "None")
ODD_TASKS = ("NA", "None", "null", "nan", "N/A")


def odd_rows() -> list[dict[str, Any]]:
    """Synthetic rows whose ids pandas reads as missing by default (labeled synthetic)."""
    return [
        {"model": m, "task": t, "run": "NA" if j == 0 else "0", "outcome": float((i + j) % 2)}
        for i, m in enumerate(ODD_MODELS)
        for j, t in enumerate(ODD_TASKS)
    ]


def write(path: Path, text: str) -> Path:
    """Write ``text``, gzipped if the name ends in .gz (any case)."""
    data = text.encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.name.lower().endswith(".gz") else data)
    return path


def table_text(rows: list[dict[str, Any]], sep: str = ",") -> str:
    columns = list(rows[0])
    lines = [sep.join(columns), *(sep.join(str(r[c]) for c in columns) for r in rows)]
    return "\n".join(lines) + "\n"


def jsonl_text(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(r) + "\n" for r in rows)


def text_for(name: str, rows: list[dict[str, Any]]) -> str:
    if ".jsonl" in name or ".ndjson" in name:
        return jsonl_text(rows)
    return table_text(rows, sep="\t" if ".tsv" in name else ",")


# --------------------------------------------------------------------------- ids and missing values


@pytest.mark.parametrize("name", ["runs.csv", "runs.tsv"])
def test_ids_that_look_missing_stay_text(tmp_path: Path, name: str) -> None:
    rows = odd_rows()
    res = read_results(write(tmp_path / name, text_for(name, rows)))
    assert res.models == list(ODD_MODELS) and res.tasks == list(ODD_TASKS)
    assert sorted(set(res.frame["run"])) == ["0", "NA"]
    as_jsonl = read_jsonl(write(tmp_path / "runs.jsonl", jsonl_text(rows)))
    pd.testing.assert_frame_equal(res.frame, as_jsonl.frame)  # JSON Lines always kept them


@pytest.mark.parametrize("name", ["runs.csv", "runs.tsv"])
def test_run_labels_keep_their_text(tmp_path: Path, name: str) -> None:
    runs = ["007", "7", "01", "1", "1.50"]  # read as numbers, 007 and 7 (01 and 1) would clash
    rows = [{"model": "a", "task": "t1", "run": r, "outcome": 1.0} for r in runs]
    res = read_results(write(tmp_path / name, text_for(name, rows)))
    assert res.frame["run"].tolist() == runs
    as_jsonl = read_jsonl(write(tmp_path / "runs.jsonl", jsonl_text(rows)))
    pd.testing.assert_frame_equal(res.frame, as_jsonl.frame)


def test_an_empty_id_cell_is_still_missing(tmp_path: Path) -> None:
    path = write(tmp_path / "runs.csv", "model,task,run,outcome\na,NA,0,1\na,,0,0\n")
    with pytest.raises(SchemaError, match=rf"^{re.escape(str(path))}: missing values in task"):
        read_csv(path)


def test_missing_outcomes_fail_and_are_counted(tmp_path: Path) -> None:
    values = ["1", "", "NA", "0", "None", "inf", "null", "nan"]
    text = "agent,task,score\n" + "".join(f"a,t{i},{v}\n" for i, v in enumerate(values))
    path = write(tmp_path / "runs.csv", text)
    with pytest.raises(SchemaError) as err:
        read_csv(path, model="agent", run=None, outcome="score")
    message = str(err.value)
    assert message.startswith(f"{path}: 6 of 8 rows have a missing or non-finite outcome")
    assert "in column 'score' (first: model 'a', task 't1')" in message
    records = [
        {"model": "a", "task": "t1", "run": 0, "outcome": 1},
        {"model": "a", "task": "t2", "run": 0, "outcome": None},
        {"model": "a", "task": "t3", "run": 0},
        {"model": "a", "task": "t4", "run": 0, "outcome": float("nan")},
        {"model": "a", "task": "t5", "run": 0, "outcome": ""},  # the schema reads "" as missing
    ]
    jsonl = write(tmp_path / "runs.jsonl", jsonl_text(records))
    with pytest.raises(
        SchemaError, match=r"4 of 5 rows .* \(first: model 'a', task 't2', run '0'\)"
    ):
        read_jsonl(jsonl)
    write(jsonl, jsonl_text([records[0], records[4]]))  # an empty string alone
    with pytest.raises(SchemaError, match=r"1 of 2 rows .* \(first: model 'a', task 't5'"):
        read_jsonl(jsonl)
    write(jsonl, jsonl_text([records[4], {**records[0], "task": "t6", "outcome": " "}]))
    with pytest.raises(SchemaError, match=r"runs\.jsonl: non-numeric outcome"):
        read_jsonl(jsonl)  # a value that is not a number keeps the schema's own message


def test_other_columns_keep_pandas_missing_values(tmp_path: Path) -> None:
    text = "model,task,run,outcome,harness,seconds,synthetic\na,t1,0,1,NA,1.5,True\na,t2,0,0,,,\n"
    path = write(tmp_path / "runs.csv", text)
    res, default = read_csv(path), pd.read_csv(path)  # pandas' defaults, as before
    for col in ("harness", "seconds", "synthetic"):
        pd.testing.assert_series_equal(res.frame[col], default[col])
    assert set(readers_module._PANDAS_NA) == set(STR_NA_VALUES)  # the same list as pandas'


def test_the_demo_fixture_parses_as_before() -> None:
    before = EvalResults.from_frame(pd.read_csv(DEMO, dtype={"model": str, "task": str}))
    pd.testing.assert_frame_equal(read_csv(DEMO).frame, before.frame)
    pd.testing.assert_frame_equal(read_results(DEMO).frame, before.frame)


# --------------------------------------------------------------------------- gzip and comments


@pytest.mark.parametrize("suffix", [".csv", ".tsv", ".jsonl", ".ndjson"])
def test_gzip_files_read_like_plain_ones(tmp_path: Path, suffix: str) -> None:
    rows = odd_rows()
    plain = write(tmp_path / f"runs{suffix}", text_for(suffix, rows))
    packed = write(tmp_path / f"RUNS{suffix.upper()}.GZ", text_for(suffix, rows))
    assert packed.read_bytes()[:2] == b"\x1f\x8b"  # gzip magic
    pd.testing.assert_frame_equal(read_results(packed).frame, read_results(plain).frame)
    direct = read_jsonl if "json" in suffix else read_csv
    if suffix != ".tsv":  # read_csv reads commas; .tsv goes through read_results
        pd.testing.assert_frame_equal(direct(packed).frame, read_results(plain).frame)


def test_leading_comment_lines_are_skipped(tmp_path: Path) -> None:
    head = (  # a byte order mark, an unbalanced quote, and a blank line among the comments
        "\ufeff# Synthetic rows from \"a generator's run (CC0).\n\n"
        "# canary GUID 00000000-0000-0000-0000-000000000000\n"
    )
    rows = [
        {"model": "a#1", "task": "t#1", "run": 0, "outcome": 1.0},
        {"model": "a#1", "task": "t2", "run": 0, "outcome": 0.0},
    ]
    for name in ("runs.csv.gz", "runs.tsv", "runs.jsonl"):
        res = read_results(write(tmp_path / name, head + text_for(name, rows)))
        assert res.models == ["a#1"] and res.tasks == ["t#1", "t2"], name  # '#' in a field stays


def test_the_committed_canary_headed_snapshot_reads() -> None:
    with gzip.open(SNAPSHOT, "rt") as fh:
        assert [fh.readline()[:2] for _ in range(2)] == ["# ", "# "]  # license, canary
    res = read_results(SNAPSHOT, model="submission", run="trial")
    reference = e2.read_gz_csv(SNAPSHOT)  # E2's own reader of the snapshot
    assert len(res) == len(reference)
    assert res.models == list(pd.unique(reference["submission"]))
    assert res.frame["outcome"].tolist() == reference["outcome"].astype(float).tolist()
    assert res.frame["status"].tolist() == reference["status"].tolist()


# --------------------------------------------------------------------------- messages


def test_a_malformed_table_names_the_file_and_the_flags(tmp_path: Path) -> None:
    path = write(
        tmp_path / "runs.csv", "# synthetic\nmodel,task,run,outcome\na,t1,0,1\na,t2,0,0,1\n"
    )
    with pytest.raises(SchemaError) as err:
        read_results(path)
    message = str(err.value)
    assert message.startswith(f"{path}: not a readable table (Expected 4 fields in line 4, saw 5)")
    assert all(flag in message for flag in COLUMN_FLAGS)


def test_missing_columns_list_the_file_columns_and_the_flags(tmp_path: Path) -> None:
    path = write(tmp_path / "runs.csv", "agent,task,trial,score\na,t1,0,1\n")
    with pytest.raises(SchemaError) as err:
        read_results(path)
    message = str(err.value)
    assert message.startswith(f"{path}: missing columns: model, run, outcome")
    assert "(the file has agent, task, trial, score)" in message
    assert all(flag in message for flag in COLUMN_FLAGS)
    assert len(read_results(path, model="agent", run="trial", outcome="score")) == 1
    wide = write(
        tmp_path / "wide.csv", ",".join(f"c{i}" for i in range(20)) + "\n" + "0," * 19 + "0\n"
    )
    with pytest.raises(SchemaError, match=r"c11, and 8 more\)"):
        read_results(wide)
    norun = write(tmp_path / "norun.jsonl", '{"model": "a", "task": "t1", "outcome": 1}\n')
    with pytest.raises(SchemaError, match=r"missing columns: run .*--run-col ''"):
        read_results(norun)
    assert len(read_results(norun, run=None)) == 1


def test_a_header_with_another_separator_names_the_fix(tmp_path: Path) -> None:
    tabs = "model\ttask\trun\toutcome\na\tt1\t0\t1\n"
    with pytest.raises(
        SchemaError,
        match=r"separated by tabs: give the file a \.tsv name and read it with read_results",
    ) as err:
        read_results(write(tmp_path / "runs.csv", tabs))
    assert "--model-col" not in str(err.value)  # renaming columns would not help
    assert len(read_results(write(tmp_path / "runs.tsv", tabs))) == 1
    with pytest.raises(SchemaError, match=r"separated by semicolons: save the file with commas"):
        read_results(write(tmp_path / "semi.csv", "model;task;run;outcome\na;t1;0;1\n"))
    with pytest.raises(SchemaError, match=r"or with tabs under a \.tsv name"):
        read_results(write(tmp_path / "semi.tsv", "model;task;run;outcome\na;t1;0;1\n"))


def test_directories_and_other_types_say_what_to_use(tmp_path: Path) -> None:
    with pytest.raises(SchemaError, match=r"is a directory; pass --from inspect .* --from harbor"):
        read_results(tmp_path)
    with pytest.raises(SchemaError, match=r"unsupported file type '\.parquet'; use \.csv"):
        read_results(tmp_path / "r.parquet")
    with pytest.raises(SchemaError, match=r"unsupported file type '\.gz'"):
        read_results(tmp_path / "runs.gz")
    for name in ("log.json", "log.eval"):
        with pytest.raises(SchemaError, match="an Inspect AI log needs --from inspect"):
            read_results(tmp_path / name)
    with pytest.raises(SchemaError, match="no file extension"):
        read_results(tmp_path / "runs")


def test_paths_expand_the_home_directory_and_urls_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))  # pandas expanded ~ before, so the readers do
    write(tmp_path / "runs.csv", "model,task,run,outcome\na,t1,0,1\n")
    write(tmp_path / "runs.jsonl", '{"model": "a", "task": "t1", "run": 0, "outcome": 1}\n')
    assert len(read_csv("~/runs.csv")) == len(read_results("~/runs.jsonl")) == 1
    assert len(read_jsonl("~/runs.jsonl")) == len(read_csv(Path("~/runs.csv"))) == 1
    for url in ("https://example.com/runs.csv", "s3://bucket/runs.jsonl"):
        with pytest.raises(SchemaError, match="not a URL; download it first"):
            read_results(url)


def test_a_name_that_starts_with_a_tilde_but_names_no_user_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # pandas leaves ~runs.csv as written, as no user has that name
    write(tmp_path / "~runs.csv", "model,task,run,outcome\na,t1,0,1\n")
    write(tmp_path / "~runs.jsonl", '{"model": "a", "task": "t1", "run": 0, "outcome": 1}\n')
    assert len(read_csv("~runs.csv")) == len(read_results("~runs.csv")) == 1
    assert len(read_jsonl("~runs.jsonl")) == len(read_results("~runs.jsonl")) == 1


def test_buffers_are_refused_with_a_type_error_that_says_what_to_pass() -> None:
    buffer = io.StringIO("model,task,run,outcome\na,t1,0,1\n")
    for reader in (read_csv, read_jsonl, read_results):
        with pytest.raises(TypeError, match=r"a file path \(str or pathlib\.Path\), not StringIO"):
            reader(buffer)  # type: ignore[arg-type]  # a buffer on purpose, to test the error


def test_unreadable_files_raise_schema_errors(tmp_path: Path) -> None:
    for name, text in (("empty.csv", ""), ("comments.tsv", "# a license line only\n\n")):
        with pytest.raises(SchemaError, match="no header row"):
            read_results(write(tmp_path / name, text))
    fake = tmp_path / "fake.csv.gz"
    fake.write_text("model,task,run,outcome\n")
    packed = gzip.compress(b"model,task,run,outcome\n" + b"a,t1,0,1\n" * 50, mtime=0)
    cut_csv, cut_jsonl = tmp_path / "cut.csv.gz", tmp_path / "cut.jsonl.gz"
    cut_csv.write_bytes(packed[:-12])
    cut_jsonl.write_bytes(gzip.compress(jsonl_text(odd_rows()).encode(), mtime=0)[:-12])
    for path in (fake, cut_csv, cut_jsonl):
        with pytest.raises(SchemaError, match=rf"^{re.escape(str(path))}: not a readable gzip"):
            read_results(path)
    latin = tmp_path / "latin.csv"
    latin.write_bytes("model,task,run,outcome\nmod\u00e8le,t1,0,1\n".encode("latin-1"))
    with pytest.raises(SchemaError, match=rf"^{re.escape(str(latin))}: not UTF-8 text"):
        read_results(latin)


def test_jsonl_problems_name_the_line(tmp_path: Path) -> None:
    good = '{"model": "a", "task": "t1", "run": 0, "outcome": 1}\n'
    path = write(tmp_path / "runs.jsonl", good + "[1, 2]\n")
    with pytest.raises(SchemaError, match=r"runs\.jsonl:2: expected a JSON object, got list"):
        read_jsonl(path)
    write(path, "# synthetic\n" + good + "# a comment after the first row is not skipped\n")
    with pytest.raises(SchemaError, match=r"runs\.jsonl:3: invalid JSON \(Expecting value"):
        read_jsonl(path)
    write(path, "\n# only a comment\n")
    with pytest.raises(SchemaError, match=r"runs\.jsonl: no rows"):
        read_jsonl(path)
    write(path, good.replace('"outcome": 1', '"outcome": [1]'))
    with pytest.raises(SchemaError, match=r"runs\.jsonl: non-numeric outcome"):
        read_jsonl(path)
    write(path, good.replace('"outcome": 1', '"outcome": {"value": 1}'))
    with pytest.raises(SchemaError, match=r"runs\.jsonl: non-numeric outcome"):
        read_jsonl(path)


def test_schema_errors_name_the_file(tmp_path: Path) -> None:
    path = write(tmp_path / "runs.csv", "model,task,run,outcome\na,t1,0,1\na,t1,0,0\n")
    with pytest.raises(SchemaError, match=rf"^{re.escape(str(path))}: duplicate \(model, task"):
        read_csv(path)


# --------------------------------------------------------------------------- concat


def test_concat_matches_one_combined_table(tmp_path: Path) -> None:
    models, p = ("a", "b", "c"), (0.6, 0.5, 0.4)
    whole = make_results(n_tasks=6, runs=2, models=models, p=p).frame
    whole = whole.assign(harness="h1", seed=7)
    whole.to_csv(tmp_path / "all.csv", index=False)
    parts = []
    for model in models:
        part = whole[whole["model"] == model]
        if model == "b":  # the same covariates in another order
            part = part[["seed", "harness", "model", "task", "run", "outcome"]]
        part.to_csv(tmp_path / f"{model}.csv", index=False)
        parts.append(read_csv(tmp_path / f"{model}.csv"))
    combined = concat(*parts)
    pd.testing.assert_frame_equal(combined.frame, read_csv(tmp_path / "all.csv").frame)
    pd.testing.assert_frame_equal(concat(parts[0]).frame, parts[0].frame)


def test_concat_refuses_duplicates_and_mismatched_inputs() -> None:
    res = make_results(n_tasks=4, runs=1)
    with pytest.raises(
        SchemaError, match="model 'a', task 't000', run '0' appears in inputs 1 and 3"
    ):
        concat(res.subset(models=["a"]), res.subset(models=["b"]), res)
    other = EvalResults.from_frame(res.frame.assign(harness="h1"))
    with pytest.raises(SchemaError, match=r"only in input 1: none; only in input 2: harness"):
        concat(res, other)
    with pytest.raises(SchemaError, match="at least one"):
        concat()
    with pytest.raises(TypeError, match=r"argument 1 is a list, not EvalResults"):
        concat([res])  # type: ignore[arg-type]  # a list on purpose: the TypeError is tested


def test_concat_combines_swebench_submissions() -> None:
    report, instances = SWEBENCH / "mock__model-x.mock-run.json", SWEBENCH / "instances.txt"
    first = read_swebench(report, instances, model="sub-a")
    second = read_swebench(report, instances, model="sub-b")
    both = concat(first, second)
    assert both.models == ["sub-a", "sub-b"] and len(both) == len(first) + len(second)
    assert both.covariates == first.covariates
    with pytest.raises(SchemaError, match="appears in inputs 1 and 2"):
        concat(first, read_swebench(report, instances, model="sub-a"))


# --------------------------------------------------------------------------- Inspect and zstd


@pytest.fixture
def no_zstandard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Python 3.11 to 3.13 without the zstandard package.

    zipfile then cannot read zstd members (this also undoes zipfile_zstd's process-wide patch,
    which importing inspect_ai applies), and ``import zstandard`` fails.
    """
    current = zipfile._get_decompressor  # type: ignore[attr-defined]  # private stdlib helper

    def without_zstd(compress_type: int) -> Any:
        if compress_type == inspect_adapter._ZIP_ZSTANDARD:
            raise NotImplementedError("That compression method is not supported")
        return current(compress_type)

    monkeypatch.setattr(zipfile, "_get_decompressor", without_zstd)
    monkeypatch.setitem(sys.modules, "zstandard", None)


@pytest.mark.usefixtures("no_zstandard")
def test_zstd_logs_name_both_fixes_when_zstandard_is_missing() -> None:
    with pytest.raises(SchemaError) as err:
        read_inspect(INSPECT / "eval-zstd")
    message = str(err.value)
    assert (
        "pip install zstandard" in message
        and "inspect log convert <log> --to json --output-dir <dir>" in message
    )
    assert len(read_inspect(INSPECT / "eval-deflate")) > 0  # deflate members need no package
    doc = " ".join((read_inspect.__doc__ or "").split())
    assert "on Python 3.11 to 3.13, also run ``pip install zstandard``" in doc
    assert "``inspect log convert <log> --to json --output-dir <dir>``" in doc
