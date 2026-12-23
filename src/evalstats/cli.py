"""Command-line interface: ``evalstats compare|rank|report|score|gate|power|plan|decompose``.

Every command prints text, or with ``--json`` one JSON object that also carries the warnings and
notes printed on stderr, the evalstats version, and a description of the input. Exit codes: 0
when a command finishes (for ``gate``, a pass) and 3 when ``gate`` fails; 2 for a usage error
that argparse or ``gate`` reports, a misuse of the ``--from swebench`` input options (several
inputs, ``--instances``, or ``--label`` without ``--from swebench``; ``--from swebench`` without
``--instances``; or a ``--label`` count that differs from the number of inputs), ``compare``'s
``--metric`` and ``--k`` given apart, and a value ``power --exact`` cannot use; 1 for any other
error: an input it cannot read or use, an unknown model, and the other checks of option values,
in ``score`` and ``plan`` too.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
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
from evalstats.compare import ScoreInterval, paired_difference, score_interval
from evalstats.gate import (
    EXIT_USAGE_ERROR,
    MISSING_POLICIES,
    PENDING_NOTE,
    GateResult,
    exit_code_for,
    gate,
    render_gate,
)
from evalstats.gate import METHODS as GATE_METHODS
from evalstats.glmm import FitFailedError, decompose, describe
from evalstats.intervals import INTERVAL_METHODS, Interval
from evalstats.passk import METRICS, KComparison, KScore, paired_k, pass_at_k, pass_hat_k
from evalstats.plan import allocate, mde_t, tasks_needed_t
from evalstats.power import PairedDesign, design_from_results, mde, tasks_needed
from evalstats.rank import RankConfidence, rank_confidence
from evalstats.rank_studentized import rank_confidence_studentized
from evalstats.readers import concat, read_results
from evalstats.report import (
    MISSING_STATUS,
    NO_STATUS_HINT,
    OK,
    RANK_METHODS,
    SYNTHETIC_NOTE,
    is_synthetic,
    pair_verdicts,
    rank_cautions,
    rank_notes,
    report_parts,
)
from evalstats.schema import OUTCOME, EvalResults, SchemaError

DESCRIPTION = "Statistics for eval results: one subcommand per analysis, listed below."
EPILOG = (
    "example: evalstats report runs.csv > report.md (run 'evalstats COMMAND --help' for the "
    "options of a command). Exit codes: 0 when a command finishes (gate: pass); 3 gate: fail; "
    "2 a usage error that argparse or gate reports, a misuse of the --from swebench input "
    "options, compare's --metric and --k given apart, or a value power --exact cannot use; 1 "
    "any other error: an input that cannot be read or used, and the other checks of option "
    "values (score and plan included)."
)
SUBCOMMANDS: dict[str, str] = {
    "compare": "paired comparison of two models on shared tasks",
    "power": "power and minimum detectable effect for an eval design",
    "rank": "rank-confidence sets for a leaderboard",
    "decompose": "variance components of eval outcomes",
    "report": "confidence report for a leaderboard",
    "score": "each model's score, pass@k, and pass^k with task-clustered intervals",
    "gate": "regression gate for CI: exit 0 pass, 3 fail, 1 data error, 2 usage error",
    "plan": "split a run budget between tasks and runs per task (exact paired t)",
}
# Input formats: a results table, or a harness's own output read by evalstats.adapters.
SOURCES = ("table", "inspect", "harbor", "swebench")
STATUS = "status"
# How runs with an ambiguous status are scored (the evalstats.bounds policies but "success").
POLICIES = ("as_scored", "exclude", "fail")
COMPARE_METHODS = sorted({*INTERVAL_METHODS, "mover_wilson"})
COMPARE_METRICS = ("score", *METRICS)
SCORE_METHODS = ("cluster_wilson", "cluster_t", "bootstrap", "bca")
RESAMPLING = ("bootstrap", "bca")
# The --method choices of each command: a library message's "prefer method='X'" becomes
# "prefer --method X", and "method='X' keeps a width floor" names --method X, only when the
# command accepts X.
METHOD_CHOICES: dict[str, tuple[str, ...]] = {
    "compare": tuple(COMPARE_METHODS),
    "rank": RANK_METHODS,
    "report": RANK_METHODS,
    "score": SCORE_METHODS,
    "gate": GATE_METHODS,
}
GATE_SCHEMA_VERSION = 1
EXACT_LABEL = "paired t (noncentral t)"
NORMAL_LABEL = "normal approximation"
SYNTHETIC_LINE = SYNTHETIC_NOTE.replace("**", "")  # as evalstats gate prints it

EXACT_NOTE = (
    "--exact: mde_t, the paired t test's exact MDE from evalstats.plan, is exploratory "
    "(DECISIONS.md D-055); mde, the normal approximation, stays the default because prereg/0004 "
    "uses it"
)
PLAN_NOTE = (
    "the run-budget planner (evalstats.plan) is exploratory: no preregistered analysis uses it "
    "(DECISIONS.md D-055)"
)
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
        "inspect log convert <log> --to json --output-dir <dir> and read <dir>"
    ),
}
VB_WARNING = (
    "statsmodels' variational-Bayes posterior intervals (vb_posterior) are approximate and have "
    "no coverage check; to fit with lme4 instead, install R with lme4 and then pip install "
    f'"evalstats[r] @ git+{REPOSITORY}" (the auto backend then uses lme4), or pass '
    "--no-intervals"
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
GATE_EPILOG = (
    "Exit codes: 0 pass; 3 fail (the data support a regression, or with --margin they do not "
    "show non-inferiority within it); 1 data error (an input that cannot be read or gated, or "
    "a --summary-md file that cannot be written); 2 usage error. A baseline task with no rows "
    "for a candidate, and each run it is short of the baseline's run count on a task, count as "
    "failures unless --missing says otherwise. Exploratory (DECISIONS.md D-055). In Python the "
    "gate is evalstats.gate.gate (the name evalstats.gate stays the module)."
)
SCORE_EPILOG = (
    "pass@k and pass^k need binary outcomes; a task with fewer than K runs is left out and "
    "counted, and K above every task's run count is refused. Their intervals are exploratory for "
    "K above 1 (no E0 coverage cell checks them)."
)


class _Note(UserWarning):
    """A note for stderr and the ``notes`` list of ``--json`` output (not a warning)."""


class UsageError(ValueError):
    """An option the command cannot run with (exit code 2, as for an argparse error)."""


class _HelpFormatter(argparse.HelpFormatter):
    """Help that names each option's default, unless the help already describes it (D-072).

    Flags, and options without a default (None) or with an empty one, have none to name. A list
    default is shown as it is typed, space-separated.
    """

    def _get_help_string(self, action: argparse.Action) -> str | None:
        default = action.default
        if (
            not action.option_strings
            or "default" in (action.help or "")
            or default is None
            or default is argparse.SUPPRESS
            or isinstance(default, bool)
            or default == []
        ):
            return action.help
        shown = " ".join(map(str, default)) if isinstance(default, list) else str(default)
        return f"{action.help or ''} (default: {shown.replace('%', '%%')})"


def _note(message: str) -> None:
    warnings.warn(message, _Note, stacklevel=2)


def _add_input(p: argparse.ArgumentParser, required: bool) -> None:
    p.add_argument(
        "input",
        nargs=None if required else "?",
        help="a CSV, TSV, or JSONL results table; with --from, an Inspect AI log file or "
        "directory, a Harbor job directory, or a SWE-bench report file or directory",
    )
    p.add_argument(
        "more_inputs",
        nargs="*",
        default=[],  # without a default, argparse names INPUT as required when nothing is given
        metavar="INPUT",
        help="with --from swebench: more submissions, one report file or directory each, "
        "listed together after the first",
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
    p.add_argument(
        "--instances",
        metavar="FILE",
        help="with --from swebench (required there): the full instance list, one id per line, "
        "a JSON list, or JSON Lines, so that an instance without results counts",
    )
    p.add_argument(
        "--label",
        action="append",
        metavar="NAME",
        help="with --from swebench: the model label of an input; give it once per input, in "
        "order (default: inferred from each path)",
    )
    p.add_argument(
        "--on-unknown",
        default="error",
        choices=["error", "drop"],
        help="with --from swebench: a result id outside the instance list stops the command "
        "(error, the default) or is left out (drop)",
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


def _add_design(p: argparse.ArgumentParser) -> None:
    """The variance inputs of power and plan: from an input file, or given."""
    _add_input(p, required=False)
    p.add_argument("--a", help="first model (estimate variances from input)")
    p.add_argument("--b", help="second model (estimate variances from input)")
    p.add_argument("--between-var", type=float, help="between-task variance of the difference")
    p.add_argument("--within-var", type=float, help="run-level variance of A plus B")
    p.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="two-sided significance level (default: %(default)s)",
    )
    p.add_argument("--power", type=float, default=0.8, help="target power (default: %(default)s)")
    _add_statuses(p, policy=True)


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a whole number, not {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {value}")
    return value


def build_parser() -> argparse.ArgumentParser:  # noqa: PLR0915 - one block per command
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="evalstats", description=DESCRIPTION, epilog=EPILOG, formatter_class=_HelpFormatter
    )
    parser.add_argument("--version", action="version", version=f"evalstats {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    seed_help = "bootstrap seed (fixed, so reruns match)"
    rank_method_help = (
        "critical value of the rank intervals: fixed-se (the default, rank_confidence, the "
        "preregistered method) or studentized (rank_confidence_studentized, exploratory: no E0 "
        "cell checks it; DECISIONS.md D-051)"
    )
    for name, help_text in SUBCOMMANDS.items():
        epilog = {"gate": GATE_EPILOG, "score": SCORE_EPILOG}.get(name)
        p = sub.add_parser(
            name,
            help=help_text,
            description=help_text,
            epilog=epilog,
            formatter_class=_HelpFormatter,
        )
        if name == "compare":
            _add_input(p, required=True)
            p.add_argument("--a", required=True, help="first model")
            p.add_argument("--b", required=True, help="second model")
            p.add_argument(
                "--method",
                default="cluster_t",
                choices=COMPARE_METHODS,
                help="paired interval method (default: %(default)s)",
            )
            p.add_argument(
                "--metric",
                default="score",
                choices=COMPARE_METRICS,
                help="compare scores (the default), or pass@k or pass^k with --k (exploratory "
                "for k above 1: no E0 cell checks those intervals)",
            )
            p.add_argument(
                "--k", type=_positive_int, help="with --metric pass@k or pass^k: runs per draw"
            )
            p.add_argument(
                "--level", type=float, default=0.95, help="confidence level (default: %(default)s)"
            )
            p.add_argument(
                "--n-boot",
                type=_positive_int,
                default=10_000,
                help="bootstrap replicates, for the bootstrap methods (default: %(default)s)",
            )
            p.add_argument("--seed", type=int, default=0, help=seed_help)
            _add_statuses(p, policy=True)
        elif name == "power":
            _add_design(p)
            p.add_argument(
                "--tasks",
                type=int,
                nargs="+",
                default=[50, 100, 200, 500],
                help="task counts for the MDE table",
            )
            p.add_argument(
                "--runs",
                type=int,
                nargs="+",
                default=[1, 3, 5],
                help="runs per task for the MDE table",
            )
            p.add_argument("--effect", type=float, help="also report tasks needed for this effect")
            p.add_argument(
                "--exact",
                action="store_true",
                help="also give the paired t test's exact MDE (noncentral t, evalstats.plan) "
                "beside the normal approximation, which stays the default (prereg/0004 uses it)",
            )
        elif name == "rank":
            _add_input(p, required=True)
            p.add_argument(
                "--level", type=float, default=0.95, help="confidence level (default: %(default)s)"
            )
            p.add_argument(
                "--marginal",
                action="store_true",
                help="marginal rank intervals instead of simultaneous ones (with --method "
                "fixed-se, known issue N2: an entry's best rank uses other entries' critical "
                "values; see docs/REVIEW_LOG.md in the repository)",
            )
            p.add_argument(
                "--method", default="fixed-se", choices=RANK_METHODS, help=rank_method_help
            )
            p.add_argument(
                "--n-boot",
                type=_positive_int,
                default=2000,
                help="task-bootstrap replicates (default: %(default)s)",
            )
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
            p.add_argument(
                "--backend",
                default="auto",
                choices=["auto", "lme4", "statsmodels"],
                help="auto (the default) uses lme4 when rpy2 imports and R has lme4, and "
                "statsmodels otherwise",
            )
            p.add_argument(
                "--level", type=float, default=0.95, help="confidence level (default: %(default)s)"
            )
            p.add_argument("--no-intervals", action="store_true", help="skip profile intervals")
        elif name == "report":
            _add_input(p, required=True)
            p.add_argument("--title", default="leaderboard", help="report title")
            p.add_argument("--level", type=float, default=0.95, help="confidence level")
            p.add_argument(
                "--method", default="fixed-se", choices=RANK_METHODS, help=rank_method_help
            )
            p.add_argument(
                "--n-boot", type=_positive_int, default=2000, help="task-bootstrap replicates"
            )
            p.add_argument("--seed", type=int, default=0, help=seed_help)
            _add_statuses(p, policy=False)
        elif name == "score":
            _add_input(p, required=True)
            p.add_argument(
                "--model",
                action="append",
                metavar="MODEL",
                help="a model to score; repeat for several (default: every model)",
            )
            p.add_argument(
                "--method",
                default="cluster_wilson",
                choices=SCORE_METHODS,
                help="interval method (default: cluster_wilson, a Wilson interval at the "
                f"design-effect sample size; {PENDING_NOTE})",
            )
            p.add_argument(
                "--pass-at",
                action="append",
                type=_positive_int,
                metavar="K",
                help="also pass@k, the chance that at least one of K runs succeeds; repeat for "
                "several K",
            )
            p.add_argument(
                "--pass-hat",
                action="append",
                type=_positive_int,
                metavar="K",
                help="also pass^k, the chance that all K runs succeed; repeat for several K",
            )
            p.add_argument(
                "--level", type=float, default=0.95, help="confidence level (default: %(default)s)"
            )
            p.add_argument(
                "--n-boot",
                type=_positive_int,
                default=10_000,
                help="bootstrap replicates, for the bootstrap methods (default: %(default)s)",
            )
            p.add_argument("--seed", type=int, default=0, help=seed_help)
            _add_statuses(p, policy=True)
        elif name == "gate":
            _add_input(p, required=True)
            p.add_argument("--baseline", required=True, help="the reference model")
            p.add_argument(
                "--candidate",
                action="append",
                required=True,
                metavar="MODEL",
                help="a model gated against the baseline; repeat for several (Holm-adjusted)",
            )
            p.add_argument(
                "--margin",
                type=float,
                help="pass only candidates shown non-inferior within this margin, in (0, 1) on "
                "the outcome scale (two points is 0.02), instead of failing on a supported "
                "regression",
            )
            p.add_argument(
                "--missing",
                default="fail",
                choices=MISSING_POLICIES,
                help="a baseline task with no rows for a candidate (a crash, say), and each run "
                "a candidate is short of the baseline's run count on a task, counts as a "
                "failure (fail, the default), is left out (drop), or stops the gate (error)",
            )
            p.add_argument(
                "--method",
                default="cluster_t",
                choices=GATE_METHODS,
                help="paired interval method (bca is not offered: E0 has no paired bca cell)",
            )
            p.add_argument(
                "--level",
                type=float,
                default=0.95,
                help="two-sided level; the decision is one-sided at (1 - level) / 2",
            )
            p.add_argument(
                "--power",
                type=float,
                default=0.8,
                help="power, in [0.5, 1), at which the gate detects the regression it reports "
                "as the MDE (a smaller regression can pass)",
            )
            p.add_argument(
                "--n-boot",
                type=_positive_int,
                default=10_000,
                help="bootstrap replicates, for the bootstrap methods (default: %(default)s)",
            )
            p.add_argument("--seed", type=int, default=0, help=seed_help)
            p.add_argument(
                "--summary-md",
                metavar="PATH",
                help='also append a Markdown summary to PATH (for example "$GITHUB_STEP_SUMMARY")',
            )
            _add_statuses(p, policy=False)
        elif name == "plan":
            _add_design(p)
            p.add_argument(
                "--budget", type=float, required=True, help="total budget, in units of the costs"
            )
            p.add_argument("--cost-per-run", type=float, default=1.0, help="cost of one run")
            p.add_argument(
                "--cost-per-task",
                type=float,
                default=0.0,
                help="cost paid once per task, shared by the models (for example its setup)",
            )
            p.add_argument("--models", type=int, default=2, help="models that run every task")
            p.add_argument("--min-tasks", type=int, default=20, help="fewest tasks to consider")
            p.add_argument("--max-tasks", type=int, help="most tasks available (the task pool)")
            p.add_argument("--max-runs", type=int, default=50, help="most runs per task")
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
    if "the header is separated by" in message:
        return message  # the fix is the file's separator, not the column flags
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


def _paths(args: argparse.Namespace) -> list[str]:
    """Every input path, the first one included (none for power or plan without input)."""
    if not getattr(args, "input", None):
        return []
    return [args.input, *getattr(args, "more_inputs", [])]


def _read_swebench(args: argparse.Namespace, paths: Sequence[str]) -> EvalResults:
    """One SWE-bench submission per path, each read by read_swebench, combined by concat."""
    from evalstats.adapters import read_swebench  # noqa: PLC0415 - only when asked

    if not args.instances:
        raise UsageError(
            "--from swebench needs --instances FILE, the full instance list, so that an "
            "instance without results counts"
        )
    labels = args.label or []
    if labels and len(labels) != len(paths):
        raise UsageError(
            f"--label is given {len(labels)} times for {len(paths)} inputs; give one label per "
            "input, in input order"
        )
    parts = [
        read_swebench(
            path,
            args.instances,
            model=labels[i] if labels else None,
            on_unknown=args.on_unknown,
        )
        for i, path in enumerate(paths)
    ]
    first: dict[str, str] = {}
    for path, part in zip(paths, parts, strict=True):
        model = part.models[0]  # read_swebench gives every row of one input the same label
        if model in first:
            raise SchemaError(
                f"{first[model]} and {path} both read as model {model!r}: give each submission "
                "its own label with --label, once per input in order"
            )
        first[model] = path
    return concat(*parts)


def _load(args: argparse.Namespace) -> EvalResults:
    paths = _paths(args)
    if args.source == "swebench":
        return _read_swebench(args, paths)
    if len(paths) > 1:
        raise UsageError(
            f"{len(paths)} input paths: only --from swebench takes several (one report per "
            f"submission); --from {args.source} reads one"
        )
    if args.instances or args.label:
        raise UsageError("--instances and --label go with --from swebench")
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
            f"{args.input} is a directory: for Inspect AI logs pass --from inspect, for a "
            "Harbor job --from harbor, and for SWE-bench results --from swebench"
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
    """Where the outcomes come from: a column, a scorer, a reward key, or resolved instances."""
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
    if args.source == "swebench":
        return "1 for a resolved instance, 0 for any other listed instance"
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
    elif args.source == "swebench":
        info |= {
            "paths": _paths(args),
            "instances": args.instances,
            "labels": args.label,
            "on_unknown": args.on_unknown,
        }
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


def _check_ambiguous(args: argparse.Namespace, error: type[ValueError] = SchemaError) -> None:
    if OK in args.ambiguous:
        raise error(f"--ambiguous cannot list {OK!r}, the status of a normal run")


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
    _, scored, status = _scored_with_input(args, models)
    return scored, status


def _scored_with_input(
    args: argparse.Namespace, models: Sequence[str] | None = None
) -> tuple[EvalResults, EvalResults, dict[str, Any]]:
    """:func:`_scored`, with the loaded results (of ``models``) before --policy as well."""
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
        return results, results, {"policy": policy, "status_counts": None}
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
    return results, scored, {"policy": policy, "status_counts": counts}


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


def _labeled(results: EvalResults | None, payload: dict[str, Any], text: str) -> Result:
    """Add the synthetic-data label (brief rule 4) to a command's text and its JSON."""
    synthetic = results is not None and is_synthetic(results)
    return payload | {"synthetic": synthetic}, (f"{SYNTHETIC_LINE}\n{text}" if synthetic else text)


def _k_lines(res: KScore | KComparison) -> list[str]:
    """The flags of a pass@k or pass^k result, as the text shows them."""
    lines = []
    if res.exploratory:
        lines.append("exploratory: no coverage cell")
    if res.degenerate:
        lines.append("degenerate interval")
    return lines


def cmd_compare(args: argparse.Namespace) -> Result:
    """Run ``evalstats compare``; return its JSON payload and its text."""
    if args.a == args.b:
        raise SchemaError("--a and --b name the same model; compare two different models")
    if args.metric == "score" and args.k is not None:
        raise UsageError("--k goes with --metric pass@k or pass^k")
    if args.metric != "score" and args.k is None:
        raise UsageError(f"--metric {args.metric} needs --k, the number of runs per draw")
    results, status = _scored(args, [args.a, args.b])
    if args.metric != "score":
        return _compare_k(args, results, status)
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
    payload = (
        asdict(res)
        | {"supported": res.supported, "metric": "score", "input": _input(args, results)}
        | status
    )
    return _labeled(results, payload, text)


def _compare_k(args: argparse.Namespace, results: EvalResults, status: dict[str, Any]) -> Result:
    """``evalstats compare --metric pass@k|pass^k``: paired_k on the per-task estimates."""
    res = paired_k(
        results,
        args.a,
        args.b,
        args.k,
        metric=args.metric,
        method=args.method,
        level=args.level,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    if args.method in RESAMPLING and res.n_tasks < 2:
        raise SchemaError(
            f"--method {args.method} needs at least 2 shared tasks with {args.k} runs of each "
            f"model, and {args.a!r} and {args.b!r} have {res.n_tasks}"
        )
    d = res.difference
    lines = [
        f"{res.model_a} vs {res.model_b}, {res.label}, on {res.n_tasks} shared tasks with at "
        f"least {res.k} runs of each (unpaired: {res.unpaired_tasks_a} only in A, "
        f"{res.unpaired_tasks_b} only in B; fewer than {res.k} runs: {res.n_dropped_a} tasks of "
        f"A, {res.n_dropped_b} of B)",
        f"{res.label} A {res.score_a:.4f}, {res.label} B {res.score_b:.4f}",
        f"difference A - B {d.estimate:+.4f}, {100 * d.level:g}% CI "
        f"[{d.lo:+.4f}, {d.hi:+.4f}] ({d.method})",
        f"paired t {res.t_stat:.3f}, p = {res.p_value:.4g}; ordering "
        + ("supported" if res.supported else "not supported")
        + f" at {100 * d.level:g}%",
        *_k_lines(res),
    ]
    payload = (
        asdict(res)
        | {
            "supported": res.supported,
            "label": res.label,
            "exploratory": res.exploratory,
            "degenerate": res.degenerate,
            "input": _input(args, results),
        }
        | status
    )
    return _labeled(results, payload, "\n".join(lines))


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


def _design(
    args: argparse.Namespace,
) -> tuple[PairedDesign, str, EvalResults | None, dict[str, Any]]:
    """The design of power and plan: estimated from the input, or given; with its status."""
    if args.input:
        if not (args.a and args.b):
            raise SchemaError("--a and --b are required with an input file")
        if args.a == args.b:
            raise SchemaError("--a and --b name the same model; compare two different models")
        results, status = _scored(args, [args.a, args.b])
        design = _power_design(results, args.a, args.b)
        return design, f"estimated from {args.input} ({args.a} vs {args.b})", results, status
    if args.source != "table":
        raise SchemaError("--from needs an input path")
    if args.policy != "as_scored":
        raise SchemaError("--policy needs an input file")
    if args.between_var is not None and args.within_var is not None:
        design = PairedDesign(args.between_var, args.within_var)
        return design, "given", None, {"policy": None, "status_counts": None}
    raise SchemaError("give an input file with --a/--b, or --between-var and --within-var")


def _exact(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call an evalstats.plan function, its ValueErrors made usage errors.

    Those name an option the planner cannot use: fewer than 2 tasks, or power at or below alpha.
    """
    try:
        return fn(*args, **kwargs)
    except ValueError as exc:
        raise UsageError(f"--exact: {exc}") from exc


def cmd_power(args: argparse.Namespace) -> Result:
    """Run ``evalstats power``; return its JSON payload and its text."""
    design, source, results, status = _design(args)
    rows: list[dict[str, Any]] = [
        {"tasks": t, "runs": k, "mde": mde(design, t, k, alpha=args.alpha, power=args.power)}
        for t in args.tasks
        for k in args.runs
    ]
    methods = {"mde": NORMAL_LABEL}
    if args.exact:
        methods["mde_t"] = EXACT_LABEL
        for row in rows:
            row["mde_t"] = _exact(
                mde_t, design, row["tasks"], row["runs"], alpha=args.alpha, power=args.power
            )
    named = f"; mde: {NORMAL_LABEL}; mde_t: {EXACT_LABEL}" if args.exact else f" ({NORMAL_LABEL})"
    lines = [
        f"variances {source}: between {design.between_task_var:.5f}, "
        f"within {design.within_task_var:.5f}",
        f"MDE at alpha {args.alpha:g}, power {args.power:g}{named}",
    ]
    own: dict[str, Any] | None = None
    if results is not None:  # estimated from an input: its own size, before the grid
        tasks, runs, median = _input_size(results, args.a, args.b)
        own = {
            "tasks": tasks,
            "runs": runs,
            "median_runs": median,
            "mde": mde(design, tasks, runs, alpha=args.alpha, power=args.power),
        }
        value = f"{own['mde']:.4f}"
        if args.exact:
            own["mde_t"] = _exact(mde_t, design, tasks, runs, alpha=args.alpha, power=args.power)
            value = f"mde {own['mde']:.4f}, mde_t {own['mde_t']:.4f}"
        median_text = "the median" if runs == median else f"the median, {median:g}, rounded down"
        lines.append(
            f"at the input's size, {_count(tasks, 'shared task')} and {_count(runs, 'run')} per "
            f"entry and task ({median_text}): {value}"
        )
    if args.exact:
        lines += [
            f"{'tasks':>6} {'runs':>5} {'mde':>8} {'mde_t':>8}",
            *[f"{r['tasks']:>6} {r['runs']:>5} {r['mde']:>8.4f} {r['mde_t']:>8.4f}" for r in rows],
        ]
    else:
        lines += [
            f"{'tasks':>6} {'runs':>5} {'mde':>8}",
            *[f"{r['tasks']:>6} {r['runs']:>5} {r['mde']:>8.4f}" for r in rows],
        ]
    payload: dict[str, Any] = {
        "design": asdict(design),
        "source": source,
        "input_size": own,
        "rows": rows,
        "exact": args.exact,
        "mde_methods": methods,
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
            + ", ".join(f"{n} at {_count(int(k), 'run')}" for k, n in needed.items())
        )
        if args.exact:
            exact = {
                str(k): _exact(
                    tasks_needed_t, args.effect, design, k, alpha=args.alpha, power=args.power
                )
                for k in args.runs
            }
            payload["tasks_needed"]["by_runs_t"] = exact
            lines.append(
                f"tasks needed for effect {args.effect:g}, {EXACT_LABEL}: "
                + ", ".join(f"{n} at {_count(int(k), 'run')}" for k, n in exact.items())
            )
    if args.exact:
        payload["notes"] = [EXACT_NOTE]
        lines.append(f"note: {EXACT_NOTE}")
    return _labeled(results, payload, "\n".join(lines))


def cmd_plan(args: argparse.Namespace) -> Result:
    """Run ``evalstats plan``: evalstats.plan.allocate on the design; return payload and text."""
    design, source, results, status = _design(args)
    alloc = allocate(
        design,
        args.budget,
        cost_per_run=args.cost_per_run,
        cost_per_task=args.cost_per_task,
        models=args.models,
        min_tasks=args.min_tasks,
        max_tasks=args.max_tasks,
        max_runs=args.max_runs,
        alpha=args.alpha,
        power=args.power,
    )
    k_star = (
        "none (it needs a positive cost per task and both variances positive)"
        if alloc.k_star is None
        else f"{alloc.k_star:.2f}"
    )
    synthetic = results is not None and is_synthetic(results)
    notes = [PLAN_NOTE]
    if results is not None and args.max_tasks is None:
        have = len(results.paired(args.a, args.b).tasks)
        if alloc.tasks > have:
            notes.append(
                f"the input has {_count(have, 'shared task')} and this plan assumes more can be "
                f"added; pass --max-tasks {have} to stay within them"
            )
    lines = [
        *([SYNTHETIC_LINE] if synthetic else []),
        f"variances {source}: between {design.between_task_var:.5f}, "
        f"within {design.within_task_var:.5f}",
        f"budget {args.budget:g} for {args.models} models (a run costs {args.cost_per_run:g}, a "
        f"task {args.cost_per_task:g}): {_count(alloc.tasks, 'task')} x "
        f"{_count(alloc.runs, 'run')} per model and task, cost {alloc.cost:g}",
        f"MDE at alpha {args.alpha:g}, power {args.power:g}: {alloc.mde_t:.4f} {EXACT_LABEL}, "
        f"{alloc.mde_normal:.4f} {NORMAL_LABEL}",
        f"paired t power at the normal-approximation MDE: {alloc.power_t:.3f}",
        f"continuous optimum of runs per task ({NORMAL_LABEL}, ignoring whole numbers and "
        f"caps): {k_star}",
        *[f"note: {note}" for note in notes],
    ]
    payload: dict[str, Any] = {
        "allocation": asdict(alloc),
        "design": asdict(design),
        "source": source,
        "budget": args.budget,
        "costs": {"per_run": args.cost_per_run, "per_task": args.cost_per_task},
        "models": args.models,
        "limits": {
            "min_tasks": args.min_tasks,
            "max_tasks": args.max_tasks,
            "max_runs": args.max_runs,
        },
        "alpha": args.alpha,
        "power": args.power,
        "synthetic": synthetic,
        "notes": notes,
        "input": _input(args, results),
    } | status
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
    return _labeled(results, payload, "\n".join(lines))


def _rank_payload(rc: RankConfidence, method: str = "fixed-se") -> dict[str, Any]:
    """A rank result for JSON, with the verdicts its properties hold (asdict skips them)."""
    data = asdict(rc)
    for item, interval in zip(data["intervals"], rc.intervals, strict=True):
        item["could_be_best"] = interval.could_be_best
    return data | {
        "share_adjacent_supported": rc.share_adjacent_supported,
        "top_set": list(rc.top_set),
        "method": method,
        "exploratory": method == "studentized",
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
    loaded, results, status = _scored_with_input(args)
    ranker = rank_confidence_studentized if args.method == "studentized" else rank_confidence
    try:
        rc = ranker(
            results,
            level=args.level,
            simultaneous=not args.marginal,
            n_boot=args.n_boot,
            seed=args.seed,
        )
    except SchemaError as exc:  # rank.py says "attempted"; a run --policy exclude left out is not
        if str(exc) != "need at least 2 tasks attempted by every model":
            raise
        raise SchemaError("need at least 2 tasks on which every model has a scored run") from exc
    # Tasks on which --policy exclude left out every run are gone before rank counts its drops.
    gone = len(loaded.tasks) - len(results.tasks)
    if args.marginal and args.method == "fixed-se":  # studentized uses each entry's own value
        warnings.warn(MARGINAL_WARNING, stacklevel=1)
    cautions = rank_cautions(rc)
    notes = rank_notes(rc, args.method)  # design_note's for fixed-se, by the kind of intervals
    kind = "simultaneous" if rc.simultaneous else "marginal"
    method = f"method {args.method}" + (", exploratory" if args.method == "studentized" else "")
    width = max(len(r.model) for r in rc.intervals)
    lines = [
        f"{len(rc.intervals)} models on {rc.n_tasks} shared tasks "
        f"({rc.dropped_tasks} tasks dropped: some model has no scored run on them"
        + (f"; {gone} more: --policy exclude left out every run on them" if gone else "")
        + ")",
        f"{100 * rc.level:g}% {kind} rank intervals ({rc.n_boot} task resamples; {method})",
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
        _rank_payload(rc, args.method)
        | {"cautions": cautions, "notes": notes, "input": _input(args, results)}
        | status
    )
    return _labeled(results, payload, "\n".join(lines))


def _score_payload(score: ScoreInterval | KScore) -> dict[str, Any]:
    """A score for JSON: the interval as shown (cut to [0, 1]) and as computed (``uncut``)."""
    data = asdict(score)
    iv = score.interval
    data["interval"] |= {"lo": max(0.0, iv.lo), "hi": min(1.0, iv.hi)}
    data["uncut"] = {"lo": iv.lo, "hi": iv.hi}
    if isinstance(score, KScore):
        data |= {
            "estimate": score.estimate,
            "label": score.label,
            "exploratory": score.exploratory,
            "degenerate": score.degenerate,
        }
    return data


def _score_line(model: str, width: int, label: str, iv: Interval, *, tasks: int, extra: str) -> str:
    lo, hi = max(0.0, iv.lo), min(1.0, iv.hi)
    flags = [extra] if extra else []
    if (lo, hi) != (iv.lo, iv.hi):
        flags.append("cut to [0, 1]")
    return f"{model:<{width}}  {label:<8} {iv.estimate:8.3f}  [{lo:.3f}, {hi:.3f}]  {tasks:>5}" + (
        "  " + "; ".join(flags) if flags else ""
    )


def cmd_score(args: argparse.Namespace) -> Result:
    """Run ``evalstats score``: score_interval, pass@k, and pass^k per model."""
    chosen = list(dict.fromkeys(args.model)) if args.model else None
    results, status = _scored(args, chosen)
    models = chosen or results.models
    measures = (
        ("pass_at_k", "--pass-at", pass_at_k, list(dict.fromkeys(args.pass_at or []))),
        ("pass_hat_k", "--pass-hat", pass_hat_k, list(dict.fromkeys(args.pass_hat or []))),
    )
    options = {"method": args.method, "level": args.level, "n_boot": args.n_boot, "seed": args.seed}
    width = max(5, *(len(m) for m in models))
    pct = f"{100 * args.level:g}%"
    synthetic = is_synthetic(results)
    lines = [
        *([SYNTHETIC_LINE] if synthetic else []),
        f"{_count(len(models), 'model')}; {pct} intervals ({args.method}); a score averages each "
        "task's mean outcome over the model's tasks",
        f"{'model':<{width}}  {'measure':<8} {'estimate':>8}  {'interval':<14}  {'tasks':>5}",
    ]
    entries = []
    for model in models:
        score = score_interval(results, model, **options)
        lines.append(
            _score_line(model, width, "score", score.interval, tasks=score.n_tasks, extra="")
        )
        entry: dict[str, Any] = {"model": model, "score": _score_payload(score)}
        for key, flag, fn, ks in measures:
            entry[key] = []
            for k in ks:
                try:
                    res = fn(results, model, k, **options)
                except SchemaError as exc:
                    raise SchemaError(f"{flag} {k}: {exc}") from exc
                if res.n_dropped:
                    _note(
                        f"{model}: {res.label} leaves out {_count(res.n_dropped, 'task')} with "
                        f"fewer than {k} runs; if runs went missing for reasons tied to success, "
                        "that can bias it"
                    )
                extra = "; ".join(_k_lines(res))
                lines.append(
                    _score_line(
                        model, width, res.label, res.interval, tasks=res.n_tasks, extra=extra
                    )
                )
                entry[key].append(_score_payload(res))
        entries.append(entry)
    notes = []
    if args.method == "cluster_wilson":
        notes.append(f"method cluster_wilson: {PENDING_NOTE}")
    if any(k > 1 for *_, ks in measures for k in ks):
        notes.append(
            "pass@k and pass^k for k above 1 are exploratory: no E0 cell checks their intervals"
        )
    lines += [f"note: {n}" for n in notes]
    payload = {
        "method": args.method,
        "level": args.level,
        "models": entries,
        "synthetic": synthetic,
        "notes": notes,
        "input": _input(args, results),
    } | status
    return payload, "\n".join(lines)


def _sha256(path: Path) -> str:
    """SHA-256 of a file's bytes; for a directory, of each file's relative path and digest.

    The walk does not enter symlinked directories, so a link loop cannot stall it.
    """
    if path.is_dir():
        digest = hashlib.sha256()
        files = sorted(Path(root, name) for root, _, names in os.walk(path) for name in names)
        for file in (f for f in files if f.is_file()):
            digest.update(f"{file.relative_to(path).as_posix()}\0{_sha256(file)}\n".encode())
        return digest.hexdigest()
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _gate_payload(result: GateResult) -> dict[str, Any]:
    """Every field of a gate result for JSON, with the verdicts its properties hold."""
    data = asdict(result) | {"passed": result.passed}
    for item, row in zip(data["rows"], result.rows, strict=True):
        item["failed"] = row.failed
        item["comparison"]["supported"] = row.comparison.supported
    return data


def cmd_gate(args: argparse.Namespace) -> Result:
    """Run ``evalstats gate``; its payload carries the exit code (0 pass, 3 fail)."""
    _check_ambiguous(args, UsageError)
    results = _load(args)
    result = gate(  # checks names and options (exit 2) before the models (exit 1)
        results,
        args.baseline,
        args.candidate,
        margin=args.margin,
        missing=args.missing,
        method=args.method,
        level=args.level,
        power=args.power,
        n_boot=args.n_boot,
        seed=args.seed,
        status_col=_status_col(args, results) or STATUS,
        ambiguous=args.ambiguous,
    )
    if args.summary_md:
        summary = Path(args.summary_md)
        lead = "\n" if summary.is_file() and summary.stat().st_size else ""
        try:
            with summary.open("a", encoding="utf-8") as fh:
                fh.write(f"{lead}{render_gate(result, markdown=True)}\n")
        except OSError as exc:
            raise OSError(f"cannot write --summary-md {args.summary_md}: {exc}") from exc
    payload = _gate_payload(result) | {
        "schema_version": GATE_SCHEMA_VERSION,
        "input": _input(args, results),
    }
    if args.json:  # only JSON prints the digests; a log or job directory is read in full
        files = [*_paths(args), *([args.instances] if args.source == "swebench" else [])]
        payload["input_sha256"] = {path: _sha256(Path(path)) for path in files}
    return payload, render_gate(result)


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
        rank_method=args.method,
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
        "ranks": None if ranks is None else _rank_payload(ranks, parts.rank_method),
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
    "score": cmd_score,
    "gate": cmd_gate,
    "plan": cmd_plan,
}


# Library messages name keyword arguments ("pass run_key='eval_epoch'"); here they are flags.
_KEYWORD = re.compile(
    r"\bpass (run_key|reward_key|value_key|model_label|on_unknown)(?:='([^']*)')?"
)
# Method advice: "prefer method='X'" (validity warnings and gate refusals) and "method='X' keeps
# a width floor" (evalstats.passk's NearBoundaryWarning).
_METHOD_ADVICE = (
    re.compile(r"(?<=\bprefer )method='([^']*)'"),
    re.compile(r"\bmethod='([^']*)'(?= keeps a width floor)"),
)
_MISSING = re.compile(r"\bmissing='([^']*)'")  # evalstats.gate's policy for missing tasks
# The keyword arguments of evalstats.plan.allocate that the options of plan stand for.
_PLAN_KEYWORDS = re.compile(r"\b(cost_per_run|cost_per_task|min_tasks|max_tasks|max_runs)\b")


def _flags(message: str, command: str | None = None) -> str:
    """A library message with ``command``'s flags in place of keyword arguments.

    ``prefer method='X'`` and ``method='X' keeps a width floor`` name ``--method X`` only when
    ``X`` is one of the command's ``--method`` choices (:data:`METHOD_CHOICES`), and
    ``missing='X'`` names ``--missing X`` only in ``gate``, the command with that option;
    elsewhere the advice keeps its Python form. In ``plan``, the keyword names of
    :func:`evalstats.plan.allocate` become its options.
    """
    methods = METHOD_CHOICES.get(command or "", ())
    missing: tuple[str, ...] = MISSING_POLICIES if command == "gate" else ()

    def flag(m: re.Match[str]) -> str:
        value = f" {m.group(2)}" if m.group(2) else ""
        return f"pass --{m.group(1).replace('_', '-')}{value}"

    def method(m: re.Match[str]) -> str:
        return f"--method {m.group(1)}" if m.group(1) in methods else m.group(0)

    def policy(m: re.Match[str]) -> str:
        return f"--missing {m.group(1)}" if m.group(1) in missing else m.group(0)

    message = message.replace(
        "pass value_map", "map such values with read_inspect(value_map=...) in Python"
    )
    message = message.replace(
        "pass categories= to map them", "map them with read_swebench(categories=...) in Python"
    )
    for pattern in _METHOD_ADVICE:
        message = pattern.sub(method, message)
    message = _MISSING.sub(policy, message)
    if command == "plan":
        message = _PLAN_KEYWORDS.sub(lambda m: "--" + m.group(1).replace("_", "-"), message)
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
    exit_code = 0

    def show(  # noqa: PLR0917 - the signature of warnings.showwarning
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: TextIO | None = None,
        line: str | None = None,
    ) -> None:
        kind = "note" if issubclass(category, _Note) else "warning"
        text = _flags(str(message), args.command)
        captured[kind].append(text)
        _to_stderr(f"{prefix}: {kind}: {text}")

    def fail(message: str, code: int = 1) -> int:
        _to_stderr(f"{prefix}: error: {_one_line(message)}")
        return code

    with warnings.catch_warnings():
        warnings.showwarning = show
        warnings.simplefilter("always", _Note)
        try:
            payload, text = COMMANDS[args.command](args)
            if args.command == "gate":
                exit_code = int(payload["exit_code"])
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
            # 2 for a usage error (the gate's own included), 1 for data that cannot be used.
            code = EXIT_USAGE_ERROR if isinstance(exc, UsageError) else exit_code_for(exc)
            return fail(_flags(str(exc), args.command), code)
        except Exception as exc:
            if type(exc).__name__ != "RRuntimeError":  # rpy2's, which subclasses Exception
                raise
            return fail(f"R: {exc}")
    try:
        _emit(text)
    except BrokenPipeError:  # the reader went away (for example `| head`): stop quietly
        _quiet(sys.stdout)  # and keep the exit code: a gate's decision still sets it
    except KeyboardInterrupt:
        return 130
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
