"""Command-line interface: ``evalstats compare|power|rank|decompose|report``.

Every command prints text, or with ``--json`` one JSON object that also carries the warnings and
notes printed on stderr, the evalstats version, and a description of the input.
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import re
import sys
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import pandas as pd

from evalstats import __version__
from evalstats.bounds import AMBIGUOUS, PolicyReport
from evalstats.compare import ScoreInterval, paired_difference
from evalstats.glmm import FitFailedError, decompose, describe
from evalstats.intervals import INTERVAL_METHODS
from evalstats.power import PairedDesign, design_from_results, mde, tasks_needed
from evalstats.rank import RankConfidence, rank_confidence
from evalstats.readers import read_results
from evalstats.report import (
    MISSING_STATUS,
    NO_STATUS_HINT,
    OK,
    design_note,
    pair_verdicts,
    rank_cautions,
    report_parts,
)
from evalstats.schema import OUTCOME, EvalResults, SchemaError

DESCRIPTION = "Statistics for eval results: compare, power, rank, decompose, report."
EPILOG = (
    "example: evalstats report runs.csv > report.md (run 'evalstats COMMAND --help' for the "
    "options of a command)"
)
SUBCOMMANDS: dict[str, str] = {
    "compare": "paired comparison of two models on shared tasks",
    "power": "power and minimum detectable effect for an eval design",
    "rank": "rank-confidence sets for a leaderboard",
    "decompose": "variance components of eval outcomes",
    "report": "confidence report for a leaderboard",
}
# Input formats: a results table, or a harness's own output read by evalstats.adapters.
SOURCES = ("table", "inspect", "harbor")
STATUS = "status"
# How runs with an ambiguous status are scored (the evalstats.bounds policies but "success").
POLICIES = ("as_scored", "exclude", "fail")
COMPARE_METHODS = sorted({*INTERVAL_METHODS, "mover_wilson"})
RESAMPLING = ("bootstrap", "bca")
REPOSITORY = "https://github.com/raj200501/noise-floor"
_MISSING_MODULES = {
    "statsmodels": (
        "needs a GLMM backend: pip install "
        f'"evalstats[glmm] @ git+{REPOSITORY}" for statsmodels, or install R with lme4 and '
        f'then pip install "evalstats[r] @ git+{REPOSITORY}"'
    ),
    "rpy2": (
        "the lme4 backend needs R with lme4 and rpy2: install R and lme4, then pip install "
        f'"evalstats[r] @ git+{REPOSITORY}"; or use --backend statsmodels (the glmm extra)'
    ),
    "zstandard": (
        "this Inspect .eval log uses zstd compression (Inspect 0.3.206 and later), which needs "
        "Python 3.14 or the zstandard package (pip install zstandard); or convert it first with "
        "inspect log convert --to json"
    ),
}
VB_WARNING = (
    "statsmodels' variational-Bayes posterior intervals (vb_posterior) are approximate, have no "
    "coverage check, and can be much narrower than lme4's profile-likelihood intervals; for "
    "those, install R with lme4 and then pip install "
    f'"evalstats[r] @ git+{REPOSITORY}", or pass --no-intervals'
)
VB_ESTIMATES_WARNING = (
    "statsmodels' variational-Bayes fit gives approximate variance estimates that no check "
    "covers, and they can differ from lme4's; for lme4, install R with lme4 and then pip install "
    f'"evalstats[r] @ git+{REPOSITORY}"'
)
MARGINAL_WARNING = (
    "marginal rank intervals have a known issue (N2): an entry's best rank is judged with other "
    "entries' critical values instead of its own; the fix waits until after the E1 analysis, and "
    "simultaneous intervals (the default) are not affected"
)


class _Note(UserWarning):
    """A note for stderr and the ``notes`` list of ``--json`` output (not a warning)."""


def _note(message: str) -> None:
    warnings.warn(message, _Note, stacklevel=2)


def _add_input(p: argparse.ArgumentParser, required: bool) -> None:
    p.add_argument(
        "input",
        nargs=None if required else "?",
        help="a CSV, TSV, or JSONL results table; with --from, an Inspect AI log file or "
        "directory, or a Harbor job directory",
    )
    p.add_argument(
        "--from",
        dest="source",
        default="table",
        choices=SOURCES,
        help="input format (default: a results table)",
    )
    p.add_argument("--model-col", default="model", help="tables only")
    p.add_argument("--task-col", default="task", help="tables only")
    p.add_argument("--run-col", default="run", help="tables only; use '' if there is no run column")
    p.add_argument("--outcome-col", default="outcome", help="tables only")
    p.add_argument("--scorer", help="with --from inspect: the scorer whose value is the outcome")
    p.add_argument("--value-key", help="with --from inspect: the entry of dict-valued scores")
    p.add_argument(
        "--run-key",
        default="epoch",
        choices=["epoch", "eval_epoch"],
        help="with --from inspect: eval_epoch keeps repeated logs of one model and task apart",
    )
    p.add_argument("--reward-key", help="with --from harbor: the reward used as the outcome")
    p.add_argument(
        "--model-label",
        default="model",
        choices=["model", "agent_model"],
        help="with --from harbor: agent_model names entries <agent>__<model>, so two agents "
        "with one model stay apart",
    )


def _add_statuses(p: argparse.ArgumentParser, policy: bool) -> None:
    p.add_argument(
        "--status-col",
        default=None,
        help="the column of run statuses (default: status, which the --from readers add)",
    )
    p.add_argument(
        "--ambiguous",
        nargs="+",
        default=list(AMBIGUOUS),
        metavar="STATUS",
        help="statuses whose runs can be scored more than one way (default: "
        + " ".join(AMBIGUOUS)
        + "); put the input path before this option",
    )
    if policy:
        p.add_argument(
            "--policy",
            default="as_scored",
            choices=POLICIES,
            help="how to score runs with an ambiguous status: as recorded (as_scored, the "
            "default), as failures (fail), or left out (exclude)",
        )


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a whole number, not {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(prog="evalstats", description=DESCRIPTION, epilog=EPILOG)
    parser.add_argument("--version", action="version", version=f"evalstats {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    seed_help = "bootstrap seed (fixed, so reruns match)"
    for name, help_text in SUBCOMMANDS.items():
        p = sub.add_parser(name, help=help_text, description=help_text)
        if name == "compare":
            _add_input(p, required=True)
            p.add_argument("--a", required=True, help="first model")
            p.add_argument("--b", required=True, help="second model")
            p.add_argument("--method", default="cluster_t", choices=COMPARE_METHODS)
            p.add_argument("--level", type=float, default=0.95)
            p.add_argument("--n-boot", type=_positive_int, default=10_000)
            p.add_argument("--seed", type=int, default=0, help=seed_help)
            _add_statuses(p, policy=True)
        elif name == "power":
            _add_input(p, required=False)
            p.add_argument("--a", help="first model (estimate variances from input)")
            p.add_argument("--b", help="second model (estimate variances from input)")
            p.add_argument(
                "--between-var", type=float, help="between-task variance of the difference"
            )
            p.add_argument("--within-var", type=float, help="run-level variance of A plus B")
            p.add_argument("--tasks", type=int, nargs="+", default=[50, 100, 200, 500])
            p.add_argument("--runs", type=int, nargs="+", default=[1, 3, 5])
            p.add_argument("--effect", type=float, help="also report tasks needed for this effect")
            p.add_argument("--alpha", type=float, default=0.05)
            p.add_argument("--power", type=float, default=0.8)
            _add_statuses(p, policy=True)
        elif name == "rank":
            _add_input(p, required=True)
            p.add_argument("--level", type=float, default=0.95)
            p.add_argument(
                "--marginal",
                action="store_true",
                help="marginal rank intervals instead of simultaneous ones (known issue N2: an "
                "entry's best rank uses other entries' critical values; see docs/REVIEW_LOG.md "
                "in the repository)",
            )
            p.add_argument("--n-boot", type=_positive_int, default=2000)
            p.add_argument("--seed", type=int, default=0, help=seed_help)
            _add_statuses(p, policy=True)
        elif name == "decompose":
            _add_input(p, required=True)
            p.add_argument(
                "--random",
                nargs="+",
                default=["task", "model", "model:task"],
                help="grouping terms with random intercepts (a:b for combinations)",
            )
            p.add_argument("--fixed", nargs="*", default=[], help="categorical fixed factors")
            p.add_argument("--backend", default="auto", choices=["auto", "lme4", "statsmodels"])
            p.add_argument("--level", type=float, default=0.95)
            p.add_argument("--no-intervals", action="store_true", help="skip profile intervals")
        elif name == "report":
            _add_input(p, required=True)
            p.add_argument("--title", default="leaderboard", help="report title")
            p.add_argument("--level", type=float, default=0.95, help="confidence level")
            p.add_argument(
                "--n-boot", type=_positive_int, default=2000, help="task-bootstrap replicates"
            )
            p.add_argument("--seed", type=int, default=0, help=seed_help)
            _add_statuses(p, policy=False)
        p.add_argument("--json", action="store_true", help="print JSON")
    return parser


def _file_columns(path: Path) -> list[str]:
    """The column names of a results table, or [] if they cannot be read."""
    suffix = path.suffix.lower()
    try:
        if suffix in (".csv", ".tsv"):
            frame = pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",", nrows=0)
            return [str(c) for c in frame.columns]
        if suffix in (".jsonl", ".ndjson"):
            with path.open() as fh:
                for line in fh:
                    if line.strip():
                        record = json.loads(line)
                        return [str(k) for k in record] if isinstance(record, dict) else []
    except (OSError, ValueError):  # pandas' parser errors are ValueErrors
        return []
    return []


def _explain_columns(message: str, path: Path, args: argparse.Namespace) -> str:
    """Add the file's own columns and the flags that name columns to a missing-column error.

    ``read_results`` already names the file's columns and the flags (``... missing columns:
    a, b (the file has ...); name the columns with ...``); other sources give the bare schema
    message (``missing columns: a, b``). Either way, add only what the message lacks.
    """
    _, sep, tail = message.partition("missing columns:")
    if not sep and not message.startswith("missing column"):
        return message
    if not sep:
        _, sep, tail = message.partition(":")
    missing = [m.strip() for m in tail.split("(")[0].split(";")[0].split(",") if m.strip()]
    extra = ""
    if "(the file has" not in message:
        columns = _file_columns(path)
        if columns:
            extra += f"; the file's columns are {', '.join(columns)}"
    if "--model-col" not in message:
        extra += "; name your columns with --model-col, --task-col, --run-col, and --outcome-col"
    if args.run_col and args.run_col in missing and "--run-col ''" not in message:
        extra += f" (--run-col '' numbers the runs in row order when there is no {args.run_col!r})"
    return f"{message}{extra}"


def _load(args: argparse.Namespace) -> EvalResults:
    if args.source == "inspect":
        from evalstats.adapters import read_inspect  # noqa: PLC0415 - only when asked

        return read_inspect(
            args.input, scorer=args.scorer, value_key=args.value_key, run_key=args.run_key
        )
    if args.source == "harbor":
        from evalstats.adapters import read_harbor  # noqa: PLC0415 - only when asked

        return read_harbor(args.input, reward_key=args.reward_key, model_label=args.model_label)
    path = Path(args.input)
    if path.is_dir():
        raise SchemaError(
            f"{args.input} is a directory: for Inspect AI logs pass --from inspect, and for a "
            "Harbor job pass --from harbor"
        )
    try:
        return read_results(
            path,
            model=args.model_col,
            task=args.task_col,
            run=args.run_col or None,
            outcome=args.outcome_col,
        )
    except SchemaError as exc:
        raise SchemaError(_explain_columns(str(exc), path, args)) from exc


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


def _check_models(results: EvalResults, names: Sequence[str]) -> None:
    """Raise a SchemaError for a name not in ``results``, with the models and close matches."""
    models = results.models
    for name in names:
        if name in models:
            continue
        close = difflib.get_close_matches(name, models, n=3)
        hint = f"; did you mean {' or '.join(repr(c) for c in close)}?" if close else ""
        shown = ", ".join(repr(m) for m in models[:20])
        more = f", and {len(models) - 20} more" if len(models) > 20 else ""
        raise SchemaError(
            f"unknown model: {name!r}{hint} (the input has {_count(len(models), 'model')}: "
            f"{shown}{more})"
        )


def _outcome(args: argparse.Namespace, results: EvalResults | None) -> str | None:
    """Where the outcomes come from: a column, a scorer, or a reward key."""
    if not getattr(args, "input", None):
        return None
    if args.source == "inspect":
        names: list[str] = []
        if results is not None and "scorer" in results.frame.columns:
            names = sorted({str(s) for s in results.frame["scorer"].dropna()})
        if not names and args.scorer:
            names = [args.scorer]
        text = "scorer " + ", ".join(repr(n) for n in names) if names else "the first scorer"
        return text + (f", value key {args.value_key!r}" if args.value_key else "")
    if args.source == "harbor":
        if args.reward_key:
            return f"reward {args.reward_key!r}"
        return "reward 'reward', or the only reward"
    return f"outcome column {args.outcome_col!r}"


def _input(args: argparse.Namespace, results: EvalResults | None) -> dict[str, Any] | None:
    """The input of a command for --json output: format, path, and outcome options."""
    if not getattr(args, "input", None):
        return None
    info: dict[str, Any] = {"source": args.source, "path": args.input}
    if args.source == "inspect":
        info |= {"scorer": args.scorer, "value_key": args.value_key, "run_key": args.run_key}
    elif args.source == "harbor":
        info |= {"reward_key": args.reward_key, "model_label": args.model_label}
    else:
        info["columns"] = {
            "model": args.model_col,
            "task": args.task_col,
            "run": args.run_col or None,
            "outcome": args.outcome_col,
        }
    return info | {"outcome": _outcome(args, results)}


def _status_col(args: argparse.Namespace, results: EvalResults) -> str | None:
    """The status column to use, None if absent; an explicit --status-col must exist."""
    col = args.status_col or STATUS
    if col in results.frame.columns:
        return col
    if args.status_col:
        raise SchemaError(f"no column {col!r} (--status-col)")
    return None


def _check_ambiguous(args: argparse.Namespace) -> None:
    if OK in args.ambiguous:
        raise SchemaError(f"--ambiguous cannot list {OK!r}, the status of a normal run")


def _not_ok(results: EvalResults, models: Sequence[str], col: str) -> dict[str, dict[str, Any]]:
    """Per model: its runs, how many are not ok, and their counts by status and reason."""
    frame = results.frame
    out: dict[str, dict[str, Any]] = {}
    for model in models:
        rows = frame.loc[frame["model"] == model]
        bad = rows.loc[rows[col].ne(OK)]
        labels = bad[col].astype(object).where(bad[col].notna(), MISSING_STATUS).astype(str)
        if col == STATUS and "status_reason" in bad.columns:
            reason = bad["status_reason"]
            labels = labels.where(reason.isna(), labels + "/" + reason.astype(str))
        counts = sorted(
            ((str(k), int(v)) for k, v in labels.value_counts().items()),
            key=lambda kv: (-kv[1], kv[0]),
        )
        out[model] = {"runs": len(rows), "not_ok": len(bad), "by_status": dict(counts)}
    return out


def _apply_policy(
    results: EvalResults, policy: str, ambiguous: Sequence[str], col: str
) -> EvalResults:
    """Score runs with an ambiguous status as evalstats.bounds' policy of that name does."""
    frame = results.frame
    amb = frame[col].isin(list(ambiguous))
    if policy == "as_scored" or not amb.any():
        return results
    if policy == "fail":
        frame = frame.assign(**{OUTCOME: frame[OUTCOME].where(~amb, 0.0)})
    else:  # exclude: a task left with no runs drops out for that model
        gone = sorted(set(frame["model"]) - set(frame.loc[~amb, "model"]))
        if gone:
            raise SchemaError(
                f"--policy exclude leaves no runs of {', '.join(repr(m) for m in gone)}: "
                "every one of its runs has an ambiguous status"
            )
        frame = frame.loc[~amb]
    return EvalResults(frame.reset_index(drop=True))


def _scored(
    args: argparse.Namespace, models: Sequence[str] | None = None
) -> tuple[EvalResults, dict[str, Any]]:
    """Load the input, check model names, note runs that are not ok, and apply --policy.

    Returns the results to analyse and the ``policy`` and ``status_counts`` JSON entries.
    """
    _check_ambiguous(args)
    results = _load(args)
    if models is not None:
        _check_models(results, models)
        results = results.subset(models=list(models))
    col = _status_col(args, results)
    if col is None and args.policy != "as_scored":
        raise SchemaError(
            f"--policy {args.policy} needs run statuses, and the input has no "
            f"{args.status_col or STATUS!r} column (name it with --status-col)"
        )
    policy = {"policy": args.policy, "ambiguous": list(args.ambiguous), "status_col": col}
    if col is None:
        return results, {"policy": policy, "status_counts": None}
    counts = _not_ok(results, models or results.models, col)
    for model, c in counts.items():
        if c["not_ok"]:
            listed = ", ".join(f"{k} {v}" for k, v in c["by_status"].items())
            _note(f"{model}: {c['not_ok']} of {c['runs']} runs are not ok ({listed})")
    if any(c["not_ok"] for c in counts.values()):
        amb = ", ".join(args.ambiguous)
        if args.policy == "as_scored":
            _note(
                "runs that are not ok are scored as recorded; --policy fail or exclude changes "
                f"that for the ambiguous statuses ({amb}), and evalstats report bounds each "
                "score over every way of scoring them"
            )
        else:
            done = "scored as failures" if args.policy == "fail" else "left out"
            _note(
                f"--policy {args.policy}: runs with an ambiguous status ({amb}) are {done}; "
                "other runs that are not ok are scored as recorded"
            )
    scored = _apply_policy(results, args.policy, args.ambiguous, col)
    return scored, {"policy": policy, "status_counts": counts}


def _finite(value: Any) -> Any:
    """JSON-safe values: NaN and infinities become None, recursively."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(v) for v in value]
    return value


def _json_text(payload: dict[str, Any]) -> str:
    return json.dumps(_finite(payload), indent=2, sort_keys=True, allow_nan=False)


def _emit(text: str) -> None:
    """Print a command's output and flush it, so a reader that went away shows up here."""
    print(text)
    sys.stdout.flush()


Result = tuple[dict[str, Any], str]


def cmd_compare(args: argparse.Namespace) -> Result:
    """Run ``evalstats compare``; return its JSON payload and its text."""
    if args.a == args.b:
        raise SchemaError("--a and --b name the same model; compare two different models")
    results, status = _scored(args, [args.a, args.b])
    shared = len(results.paired(args.a, args.b).tasks)
    if args.method in RESAMPLING and shared < 2:
        raise SchemaError(
            f"--method {args.method} needs at least 2 shared tasks, and {args.a!r} and "
            f"{args.b!r} share {shared}: resampling one task gives a single point, not an "
            "interval (--method cluster_t gives an unbounded interval instead)"
        )
    res = paired_difference(
        results,
        args.a,
        args.b,
        method=args.method,
        level=args.level,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    d = res.difference
    text = "\n".join(
        [
            f"{res.model_a} vs {res.model_b} on {res.n_tasks} shared tasks "
            f"(unpaired: {res.unpaired_tasks_a} only in A, {res.unpaired_tasks_b} only in B)",
            f"score A {res.score_a:.4f}, score B {res.score_b:.4f}",
            f"difference A - B {d.estimate:+.4f}, {100 * d.level:g}% CI "
            f"[{d.lo:+.4f}, {d.hi:+.4f}] ({d.method})",
            f"paired t {res.t_stat:.3f}, p = {res.p_value:.4g}; ordering "
            + ("supported" if res.supported else "not supported")
            + f" at {100 * d.level:g}%",
        ]
    )
    payload = asdict(res) | {"supported": res.supported, "input": _input(args, results)} | status
    return payload, text


def _power_design(results: EvalResults, model_a: str, model_b: str) -> PairedDesign:
    """Variance inputs from the results, with a fallback and a note for single-run tasks.

    When no shared task has 2 or more runs of both models, the design puts the whole variance
    of the per-task differences in the between-task term. That fallback is the CLI's alone:
    :func:`evalstats.design_from_results` raises on such data until the pinned power module
    gets the same change, so the CLI and the Python API differ there.
    """
    pair = results.paired(model_a, model_b)
    if len(pair.tasks) < 2:
        raise SchemaError("need at least 2 shared tasks")
    multi = (pair.runs_a >= 2) & (pair.runs_b >= 2)
    if not multi.any():
        fewer = ""
        if int(np.max(np.concatenate([pair.runs_a, pair.runs_b]))) > 1:  # one model ran more
            fewer = "; rows with fewer runs than the input has understate the MDE"
        _note(
            "no shared task has 2 or more runs of both models, so the between-task and "
            "run-level variances cannot be told apart: the design puts the whole variance of the "
            "per-task differences in the between-task term (within 0). The MDEs hold at the "
            "input's runs per task; rows with more runs give no credit for them, so they are "
            f"conservative{fewer}"
        )
        return PairedDesign(float(np.var(pair.differences, ddof=1)), 0.0)
    if not multi.all():
        _note(
            f"{int((~multi).sum())} of {len(multi)} shared tasks have fewer than 2 runs of a "
            "model: the between-task variance keeps their run-level variance, so it is too large "
            "on average and the MDEs are conservative"
        )
    return design_from_results(results, model_a, model_b)


def _input_size(results: EvalResults, model_a: str, model_b: str) -> tuple[int, int, float]:
    """The input's own size: shared tasks, runs per entry and task, and the median runs.

    The runs are the median over both models' shared tasks, rounded down to a whole number
    (fewer runs give a larger, so conservative, MDE).
    """
    pair = results.paired(model_a, model_b)
    median = float(np.median(np.concatenate([pair.runs_a, pair.runs_b])))
    return len(pair.tasks), max(1, math.floor(median)), median


def cmd_power(args: argparse.Namespace) -> Result:
    """Run ``evalstats power``; return its JSON payload and its text."""
    results: EvalResults | None = None
    status: dict[str, Any] = {"policy": None, "status_counts": None}
    size: tuple[int, int, float] | None = None
    if args.input:
        if not (args.a and args.b):
            raise SchemaError("--a and --b are required with an input file")
        if args.a == args.b:
            raise SchemaError("--a and --b name the same model; compare two different models")
        results, status = _scored(args, [args.a, args.b])
        design = _power_design(results, args.a, args.b)
        source = f"estimated from {args.input} ({args.a} vs {args.b})"
        size = _input_size(results, args.a, args.b)
    elif args.source != "table":
        raise SchemaError("--from needs an input path")
    elif args.policy != "as_scored":
        raise SchemaError("--policy needs an input file")
    elif args.between_var is not None and args.within_var is not None:
        design = PairedDesign(args.between_var, args.within_var)
        source = "given"
    else:
        raise SchemaError("give an input file with --a/--b, or --between-var and --within-var")
    rows = [
        {"tasks": t, "runs": k, "mde": mde(design, t, k, alpha=args.alpha, power=args.power)}
        for t in args.tasks
        for k in args.runs
    ]
    lines = [
        f"variances {source}: between {design.between_task_var:.5f}, "
        f"within {design.within_task_var:.5f}",
        f"MDE at alpha {args.alpha:g}, power {args.power:g} (normal approximation)",
    ]
    own: dict[str, Any] | None = None
    if size is not None:
        tasks, runs, median = size
        own = {
            "tasks": tasks,
            "runs": runs,
            "median_runs": median,
            "mde": mde(design, tasks, runs, alpha=args.alpha, power=args.power),
        }
        median_text = "the median" if runs == median else f"the median, {median:g}, rounded down"
        lines.append(
            f"at the input's size, {_count(tasks, 'shared task')} and {_count(runs, 'run')} per "
            f"entry and task ({median_text}): {own['mde']:.4f}"
        )
    lines += [
        f"{'tasks':>6} {'runs':>5} {'mde':>8}",
        *[f"{r['tasks']:>6} {r['runs']:>5} {r['mde']:>8.4f}" for r in rows],
    ]
    payload: dict[str, Any] = {
        "design": asdict(design),
        "source": source,
        "input_size": own,
        "rows": rows,
        "input": _input(args, results),
    } | status
    if args.effect is not None:
        needed = {
            str(k): tasks_needed(args.effect, design, k, alpha=args.alpha, power=args.power)
            for k in args.runs
        }
        payload["tasks_needed"] = {"effect": args.effect, "by_runs": needed}
        lines.append(
            f"tasks needed for effect {args.effect:g}: "
            + ", ".join(f"{n} at {k} runs" for k, n in needed.items())
        )
    return payload, "\n".join(lines)


def cmd_decompose(args: argparse.Namespace) -> Result:
    """Run ``evalstats decompose``; return its JSON payload and its text."""
    results = _load(args)
    d = decompose(
        results,
        random=args.random,
        fixed=args.fixed,
        level=args.level,
        intervals=not args.no_intervals,
        backend=args.backend,
    )
    rows = describe(d)
    # statsmodels' variational Bayes reports converged=True whatever happened; its optimizer's
    # own failure shows up only as a "did not converge" message.
    converged = d.converged and not any("did not converge" in m for m in d.messages)
    vb = "variational Bayes" in d.backend or any(r["interval"] == "vb_posterior" for r in rows)
    if vb:
        warnings.warn(VB_ESTIMATES_WARNING if args.no_intervals else VB_WARNING, stacklevel=1)

    def fmt(x: float | None) -> str:
        return "-" if x is None else f"{x:.4f}"

    lines = [
        f"{d.formula}  [{d.backend}; {d.n_obs} runs; converged: {converged}]",
        f"latent (logit) scale; {100 * d.level:g}% intervals",
        f"{'component':<16} {'kind':<9} {'variance':>9} {'share':>6}  interval",
        *[
            f"{r['component']:<16} {r['kind']:<9} {r['variance']:9.4f} {r['share']:6.3f}  "
            f"[{fmt(r['lo'])}, {fmt(r['hi'])}] {r['interval']}"
            for r in rows
        ],
        *[f"note: {m}" for m in d.messages],
    ]
    payload = {
        "backend": d.backend,
        "formula": d.formula,
        "n_obs": d.n_obs,
        "level": d.level,
        "converged": converged,
        "components": rows,
        "messages": list(d.messages),
        "input": _input(args, results),
    }
    return payload, "\n".join(lines)


def _rank_payload(rc: RankConfidence) -> dict[str, Any]:
    """A rank result for JSON, with the verdicts its properties hold (asdict skips them)."""
    data = asdict(rc)
    for item, interval in zip(data["intervals"], rc.intervals, strict=True):
        item["could_be_best"] = interval.could_be_best
    return data | {
        "share_adjacent_supported": rc.share_adjacent_supported,
        "top_set": list(rc.top_set),
    }


def _bounds_payload(bounds: PolicyReport | None, ranks: RankConfidence | None) -> Any:
    """Policy bounds for JSON, with each adjacent pair's verdicts."""
    if bounds is None:
        return None
    data = asdict(bounds)
    for item, verdicts in zip(data["adjacent"], pair_verdicts(bounds, ranks), strict=True):
        item.update(verdicts)
    return data


def cmd_rank(args: argparse.Namespace) -> Result:
    """Run ``evalstats rank``; return its JSON payload and its text."""
    results, status = _scored(args)
    rc = rank_confidence(
        results,
        level=args.level,
        simultaneous=not args.marginal,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    if args.marginal:
        warnings.warn(MARGINAL_WARNING, stacklevel=1)
    cautions = rank_cautions(rc)
    note = design_note(rc.n_tasks, simultaneous=rc.simultaneous)
    notes = [] if note is None else [note]
    kind = "simultaneous" if rc.simultaneous else "marginal"
    width = max(len(r.model) for r in rc.intervals)
    lines = [
        f"{len(rc.intervals)} models on {rc.n_tasks} shared tasks "
        f"({rc.dropped_tasks} tasks dropped: not attempted by every model)",
        f"{100 * rc.level:g}% {kind} rank intervals ({rc.n_boot} task resamples)",
        f"{'rank':>4}  {'model':<{width}} {'score':>6}  interval",
        *[
            f"{r.rank:>4}  {r.model:<{width}} {r.score:6.3f}  [{r.best_rank}, {r.worst_rank}]"
            for r in rc.intervals
        ],
        f"adjacent pairs (paired difference, {100 * rc.level:g}% marginal interval):",
        *[
            f"  {p.higher} > {p.lower}: {p.difference:+.3f} [{p.lo:+.3f}, {p.hi:+.3f}] "
            + ("supported" if p.supported else "not supported")
            for p in rc.adjacent
        ],
        f"share of adjacent pairs supported: {rc.share_adjacent_supported:.3f}",
        *cautions,
        *[f"note: {n}" for n in notes],
    ]
    payload = (
        _rank_payload(rc)
        | {"cautions": cautions, "notes": notes, "input": _input(args, results)}
        | status
    )
    return payload, "\n".join(lines)


def _score_payload(score: ScoreInterval) -> dict[str, Any]:
    """A single entry's score for JSON: the interval as shown (cut to [0, 1]) and as computed."""
    data = asdict(score)
    iv = score.interval
    data["interval"] |= {"lo": max(0.0, iv.lo), "hi": min(1.0, iv.hi)}
    data["uncut"] = {"lo": iv.lo, "hi": iv.hi}
    return data


def cmd_report(args: argparse.Namespace) -> Result:
    """``evalstats report``: a Markdown confidence report for a leaderboard."""
    _check_ambiguous(args)
    results = _load(args)
    col = _status_col(args, results) or STATUS
    parts = report_parts(
        results,
        title=args.title,
        level=args.level,
        n_boot=args.n_boot,
        seed=args.seed,
        ambiguous=args.ambiguous,
        status_col=col,
        source=args.source,
        outcome=_outcome(args, results),
    )
    others = parts.other_statuses
    if others:
        listed = ", ".join(f"{k} {v}" for k, v in others.items())
        hint = f". {NO_STATUS_HINT}" if MISSING_STATUS in others else ""
        warnings.warn(
            f"runs with a status that is neither ok nor ambiguous ({listed}) are scored as "
            "recorded, and the bounds do not cover them; to bound them, pass --ambiguous with "
            f"every status to treat as ambiguous{hint}",
            stacklevel=1,
        )
    ranks, score = parts.ranks, parts.score
    payload = {
        "ranks": None if ranks is None else _rank_payload(ranks),
        "score": None if score is None else _score_payload(score),
        "skipped": None if ranks is not None else "one entry: there is nothing to rank",
        "policy_bounds": _bounds_payload(parts.bounds, ranks),
        "cautions": list(parts.cautions),
        "notes": list(parts.notes),
        "other_statuses": others,
        "provenance": parts.provenance,
        "synthetic": parts.synthetic,
        "input": _input(args, results),
    }
    return payload, parts.markdown.rstrip("\n")


COMMANDS: dict[str, Callable[[argparse.Namespace], Result]] = {
    "compare": cmd_compare,
    "power": cmd_power,
    "decompose": cmd_decompose,
    "rank": cmd_rank,
    "report": cmd_report,
}


# Library messages name keyword arguments ("pass run_key='eval_epoch'"); here they are flags.
_KEYWORD = re.compile(r"\bpass (run_key|reward_key|value_key|model_label)(?:='([^']*)')?")


def _flags(message: str) -> str:
    def flag(m: re.Match[str]) -> str:
        value = f" {m.group(2)}" if m.group(2) else ""
        return f"pass --{m.group(1).replace('_', '-')}{value}"

    message = message.replace(
        "pass value_map", "map such values with read_inspect(value_map=...) in Python"
    )
    message = re.sub(r"\bprefer method='([^']*)'", r"prefer --method \1", message)
    return _KEYWORD.sub(flag, message)


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _quiet(stream: TextIO) -> None:
    """Point a stream whose reader went away at the null device.

    Later writes, and the flush at exit, then cannot fail again.
    """
    try:
        fd = stream.fileno()
    except (AttributeError, OSError, ValueError):  # a replaced stream without a descriptor
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, fd)
    os.close(devnull)


def _to_stderr(text: str) -> None:
    """Print a line on stderr; if nobody reads stderr any more, drop it and carry on."""
    try:
        print(text, file=sys.stderr, flush=True)
    except BrokenPipeError:
        _quiet(sys.stderr)


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0911 - one exit code per failure kind
    """Run the CLI and return a process exit code."""
    args = build_parser().parse_args(argv)
    prefix = f"evalstats {args.command}"
    captured: dict[str, list[str]] = {"warning": [], "note": []}

    def show(  # noqa: PLR0917 - the signature of warnings.showwarning
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: TextIO | None = None,
        line: str | None = None,
    ) -> None:
        kind = "note" if issubclass(category, _Note) else "warning"
        text = _flags(str(message))
        captured[kind].append(text)
        _to_stderr(f"{prefix}: {kind}: {text}")

    def fail(message: str) -> int:
        _to_stderr(f"{prefix}: error: {_one_line(message)}")
        return 1

    with warnings.catch_warnings():
        warnings.showwarning = show
        warnings.simplefilter("always", _Note)
        try:
            payload, text = COMMANDS[args.command](args)
            payload |= {
                "warnings": captured["warning"],
                "notes": [*payload.get("notes", []), *captured["note"]],
                "evalstats_version": __version__,
            }
            if args.json:
                text = _json_text(payload)
        except KeyboardInterrupt:
            return 130
        except ModuleNotFoundError as exc:
            hint = _MISSING_MODULES.get((exc.name or "").partition(".")[0])
            if hint is None:
                raise
            return fail(hint)
        except FitFailedError as exc:
            return fail(f"the model could not be fitted: {exc}")
        except (SchemaError, ValueError, OSError) as exc:
            return fail(_flags(str(exc)))
        except Exception as exc:
            if type(exc).__name__ != "RRuntimeError":  # rpy2's, which subclasses Exception
                raise
            return fail(f"R: {exc}")
    try:
        _emit(text)
    except BrokenPipeError:  # the reader went away (for example `| head`): stop quietly
        _quiet(sys.stdout)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
