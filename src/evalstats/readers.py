"""Readers for generic long-format results files (CSV, TSV, and JSON Lines).

A results file has one row per task run: a model, a task, a run (optional), and an outcome in
[0, 1], plus any covariate columns. Files may be gzipped (``.gz``), and lines at the top of a
file that start with ``#``, such as a license line or a canary string, are skipped. A file
that cannot be read raises :class:`~evalstats.schema.SchemaError` naming the file and what to
change. :func:`concat` combines results read from several files.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd

from evalstats.schema import KEY_COLUMNS, EvalResults, SchemaError

# pandas' default missing-value strings (the list in pandas.read_csv's documentation). The id
# columns use only the empty cell instead; every other column, the outcome included, uses these.
_PANDAS_NA = (
    "",
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "<NA>",
    "N/A",
    "NA",
    "NULL",
    "NaN",
    "None",
    "n/a",
    "nan",
    "null",
)
_SEPARATORS = {".csv": ",", ".tsv": "\t"}
_JSON_LINES = (".jsonl", ".ndjson")
_COLUMN_HINT = (
    "name the columns with --model-col, --task-col, --run-col, and --outcome-col "
    "(model=, task=, run=, and outcome= in Python)"
)
_SHOWN_COLUMNS = 12
_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://")


def read_csv(
    path: str | Path,
    *,
    model: str = "model",
    task: str = "task",
    run: str | None = "run",
    outcome: str = "outcome",
) -> EvalResults:
    """Read a CSV file with one row per task run.

    The model, task, and run columns keep their text: ids such as ``NA``, ``None``, ``null``,
    and ``nan`` stay strings, a run label such as ``007`` keeps its zeros, and only an empty
    cell counts as missing. The other columns, the outcome included, use pandas' default
    missing-value strings, so a missing outcome still fails validation. A ``.gz`` file is
    decompressed, and lines at the top of the file that start with ``#`` are skipped.
    ``model``, ``task``, ``run``, and ``outcome`` name the columns; ``run=None`` numbers runs
    in row order. ``path`` is a local file (a ``str`` or :class:`~pathlib.Path`), not a URL or
    an open file. Raises :class:`SchemaError` naming the file if it cannot be parsed, lacks a
    column, or has missing outcomes.
    """
    return _read_table(_local(path), ",", model=model, task=task, run=run, outcome=outcome)


def read_jsonl(
    path: str | Path,
    *,
    model: str = "model",
    task: str = "task",
    run: str | None = "run",
    outcome: str = "outcome",
) -> EvalResults:
    """Read a JSON Lines file with one object per task run.

    Blank lines, and lines at the top of the file that start with ``#``, are skipped; a
    ``.gz`` file is decompressed. Values are taken as JSON gives them, so a string id such as
    ``"NA"`` stays text, and only ``null`` or an absent key is missing.
    """
    source = _local(path)
    records: list[dict[str, Any]] = []
    with _reading(source), _open_text(source) as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip() or (not records and line.lstrip().startswith("#")):
                continue
            try:
                record = json.loads(line)
            except ValueError as exc:
                raise SchemaError(f"{source}:{lineno}: invalid JSON ({exc})") from exc
            if not isinstance(record, dict):
                kind = type(record).__name__
                raise SchemaError(f"{source}:{lineno}: expected a JSON object, got {kind}")
            records.append(record)
    if not records:
        raise SchemaError(f"{source}: no rows")
    frame = pd.DataFrame.from_records(records)
    return _results(frame, source, model=model, task=task, run=run, outcome=outcome)


def read_results(
    path: str | Path,
    *,
    model: str = "model",
    task: str = "task",
    run: str | None = "run",
    outcome: str = "outcome",
) -> EvalResults:
    """Read CSV, TSV, or JSON Lines (.jsonl or .ndjson), chosen by file extension.

    Each may be gzipped (for example ``runs.csv.gz``). Tables are read as :func:`read_csv`
    reads them, so ids keep their text, and JSON Lines as :func:`read_jsonl` reads them. A
    harness's own output, such as an Inspect AI log directory or a Harbor job directory, needs
    its reader in :mod:`evalstats.adapters` (``--from`` on the command line).
    """
    source = _local(path)
    if source.is_dir():
        raise SchemaError(
            f"{source} is a directory; pass --from inspect for Inspect AI logs or --from harbor "
            "for a Harbor job directory (in Python, evalstats.adapters.read_inspect or "
            "read_harbor)"
        )
    gzipped = _is_gzip(source)
    suffix = Path(source.name.lower().removesuffix(".gz")).suffix
    if suffix in _JSON_LINES:
        return read_jsonl(source, model=model, task=task, run=run, outcome=outcome)
    if suffix in _SEPARATORS:
        sep = _SEPARATORS[suffix]
        return _read_table(source, sep, model=model, task=task, run=run, outcome=outcome)
    kind = suffix + (".gz" if gzipped else "")
    if not kind:
        raise SchemaError(f"{source}: no file extension; use .csv, .tsv, .jsonl, or .ndjson")
    message = (
        f"{source}: unsupported file type {kind!r}; use .csv, .tsv, .jsonl, or .ndjson, each "
        "optionally gzipped (.gz)"
    )
    if suffix in (".eval", ".json"):
        message += "; an Inspect AI log needs --from inspect (evalstats.adapters.read_inspect)"
    raise SchemaError(message)


def concat(*results: EvalResults) -> EvalResults:
    """Combine results read separately, such as one SWE-bench submission per file, into one table.

    The inputs must have the same columns, covariates included (their order may differ; the
    first input's order is kept), and rows keep their order, the first input's first. Raises
    :class:`SchemaError` if the columns differ or a (model, task, run) appears in more than one
    input: each run must appear once, so give repeated runs their own run labels when reading
    them (for example ``read_swebench(..., run=1)``).
    """
    if not results:
        raise SchemaError("concat needs at least one EvalResults")
    for i, res in enumerate(results, 1):
        if not isinstance(res, EvalResults):
            raise TypeError(
                f"concat: argument {i} is a {type(res).__name__}, not EvalResults; pass each "
                "as its own argument, as in concat(*results)"
            )
    columns = list(results[0].frame.columns)
    for i, res in enumerate(results[1:], 2):
        other = list(res.frame.columns)
        if set(other) != set(columns):
            first_only = ", ".join(c for c in columns if c not in other) or "none"
            this_only = ", ".join(c for c in other if c not in columns) or "none"
            raise SchemaError(
                f"concat: inputs 1 and {i} have different columns (only in input 1: "
                f"{first_only}; only in input {i}: {this_only})"
            )
    frame = pd.concat([res.frame[columns] for res in results], ignore_index=True)
    keys = list(KEY_COLUMNS)
    repeated = frame.duplicated(subset=keys, keep=False).to_numpy()
    if repeated.any():
        origin = np.repeat(np.arange(1, len(results) + 1), [len(res) for res in results])
        key = frame.loc[int(np.flatnonzero(repeated)[0]), keys]
        same = (frame[keys] == key).all(axis=1).to_numpy()
        inputs = " and ".join(str(i) for i in sorted(set(origin[same].tolist())))
        raise SchemaError(
            f"concat: model {key['model']!r}, task {key['task']!r}, run {key['run']!r} appears "
            f"in inputs {inputs}; each run must appear once"
        )
    return EvalResults.from_frame(frame)


def _read_table(
    source: Path, sep: str, *, model: str, task: str, run: str | None, outcome: str
) -> EvalResults:
    ids = [model, task] if run is None else [model, task, run]
    with _reading(source):
        skip = _comment_lines(source)
        header = pd.read_csv(source, sep=sep, skiprows=skip, nrows=0)
    columns = [str(c) for c in header.columns]
    _check_columns(source, columns, model=model, task=task, run=run, outcome=outcome)
    na_values = {c: [""] if c in ids else list(_PANDAS_NA) for c in columns}
    with _reading(source):
        frame = pd.read_csv(
            source,
            sep=sep,
            skiprows=skip,
            dtype={c: str for c in ids},
            keep_default_na=False,
            na_values=na_values,
        )
    return _results(frame, source, model=model, task=task, run=run, outcome=outcome)


def _local(path: str | Path) -> Path:
    """The local file a reader opens, with ``~`` expanded as pandas expands it; no URLs.

    ``os.path.expanduser`` is what pandas calls: it leaves ``~name`` as written when no user
    has that name, so a file named ``~runs.csv`` reads (``Path.expanduser`` would raise).
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(
            f"expected a file path (str or pathlib.Path), not {type(path).__name__}; for rows "
            "already in memory, build a DataFrame and call EvalResults.from_frame"
        )
    if isinstance(path, str) and _URL.match(path):
        raise SchemaError(f"{path}: the readers take a local file, not a URL; download it first")
    return Path(os.path.expanduser(path))


def _is_gzip(source: Path) -> bool:
    return source.name.lower().endswith(".gz")


def _open_text(source: Path, errors: str = "strict") -> IO[str]:
    """Open a text file, gzipped or not, dropping a UTF-8 byte order mark."""
    if _is_gzip(source):
        return gzip.open(source, "rt", encoding="utf-8-sig", errors=errors)
    return source.open(encoding="utf-8-sig", errors=errors)


def _comment_lines(source: Path) -> int:
    """Number of lines at the top of a table that are blank or start with ``#``.

    They are skipped by line count, not with pandas' ``comment="#"``, which would also cut
    every field after a ``#``.
    """
    count = 0
    with _open_text(source, errors="replace") as fh:  # pandas reports the encoding itself
        for line in fh:
            if line.strip() and not line.lstrip().startswith("#"):
                break
            count += 1
    return count


@contextmanager
def _reading(source: Path) -> Iterator[None]:
    """Turn the ways a file can fail to parse into a :class:`SchemaError` that names it."""
    try:
        yield
    except pd.errors.EmptyDataError as exc:
        raise SchemaError(
            f"{source}: no header row (the file is empty or holds only comment lines)"
        ) from exc
    except pd.errors.ParserError as exc:
        detail = str(exc).strip().removeprefix("Error tokenizing data. C error: ")
        raise SchemaError(
            f"{source}: not a readable table ({detail}); every row needs as many fields as the "
            f"header, and a field that holds the separator must be quoted; {_COLUMN_HINT}"
        ) from exc
    except UnicodeDecodeError as exc:
        raise SchemaError(f"{source}: not UTF-8 text ({exc}); save it as UTF-8") from exc
    except (EOFError, gzip.BadGzipFile, zlib.error) as exc:
        # a truncated or damaged stream; read_csv also lets pandas decompress other suffixes
        kind = "gzip file" if _is_gzip(source) else "compressed file"
        raise SchemaError(f"{source}: not a readable {kind} ({exc})") from exc


def _check_columns(
    source: Path, columns: list[str], *, model: str, task: str, run: str | None, outcome: str
) -> None:
    missing = [c for c in (model, task, run, outcome) if c is not None and c not in columns]
    if not missing:
        return
    shown = ", ".join(columns[:_SHOWN_COLUMNS]) or "no columns"
    if len(columns) > _SHOWN_COLUMNS:
        shown += f", and {len(columns) - _SHOWN_COLUMNS} more"
    hint = _COLUMN_HINT
    if len(columns) == 1 and "\t" in columns[0]:  # a tab-separated file read with commas
        hint = (
            "the header is separated by tabs: give the file a .tsv name and read it with "
            "read_results (the command line reads .tsv files as tab-separated)"
        )
    elif len(columns) == 1 and ";" in columns[0]:  # a spreadsheet export from some locales
        hint = (
            "the header is separated by semicolons: save the file with commas as separators "
            "under a .csv name, or with tabs under a .tsv name"
        )
    elif missing == [run]:
        hint = (
            "name the run column with --run-col (run= in Python), or pass --run-col '' "
            "(run=None in Python) if there is none, to number runs in row order"
        )
    raise SchemaError(
        f"{source}: missing columns: {', '.join(missing)} (the file has {shown}); {hint}"
    )


def _check_outcomes(
    frame: pd.DataFrame, source: Path, *, model: str, task: str, run: str | None, outcome: str
) -> None:
    """Count the outcomes the schema rejects as missing or non-finite, which it does not count.

    The conversion is the schema's own, so every value it would reject that way is counted,
    such as ``None``, NaN, infinity, or an empty JSON string. A value that is not a number at
    all is left to the schema's "non-numeric outcome" message.
    """
    try:
        numbers = pd.to_numeric(frame[outcome], errors="raise").astype(np.float64).to_numpy()
    except (TypeError, ValueError):
        return
    bad = ~np.isfinite(numbers)
    if not bad.any():
        return
    row = frame.iloc[int(np.flatnonzero(bad)[0])]
    names = (("model", model), ("task", task), ("run", run))
    first = ", ".join(f"{name} '{row[col]}'" for name, col in names if col is not None)
    raise SchemaError(
        f"{source}: {int(bad.sum())} of {len(frame)} rows have a missing or non-finite outcome "
        f"in column {outcome!r} (first: {first}); fill in or drop those rows"
    )


def _results(
    frame: pd.DataFrame, source: Path, *, model: str, task: str, run: str | None, outcome: str
) -> EvalResults:
    columns = [str(c) for c in frame.columns]
    _check_columns(source, columns, model=model, task=task, run=run, outcome=outcome)
    _check_outcomes(frame, source, model=model, task=task, run=run, outcome=outcome)
    try:
        return EvalResults.from_frame(frame, model=model, task=task, run=run, outcome=outcome)
    except SchemaError as exc:
        raise SchemaError(f"{source}: {exc}") from exc
