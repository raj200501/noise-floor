# evalstats

Statistics for eval results: paired and task-clustered comparisons, intervals, power and minimum
detectable effects, simultaneous rank-confidence sets, variance components, and bounds over the
ways of scoring ambiguous runs. evalstats is the typed Python library of the
[noise-floor](https://github.com/raj200501/noise-floor) project, which studies how much of a
leaderboard gap an eval's design can resolve. Its only required dependencies are NumPy, SciPy,
and pandas. This page describes the library; the project's results are in its
[README](https://github.com/raj200501/noise-floor/blob/main/README.md) and
[technical report](https://github.com/raj200501/noise-floor/blob/main/docs/REPORT.md).

## Install

Install evalstats from the repository. The name evalstats on PyPI belongs to a different
project, so installing that name from PyPI gets another library with the same import name.
Install into a virtual environment: system Pythons marked as externally managed, such as those
of recent Debian and Ubuntu releases and Homebrew's, refuse `pip install` outside one.

```bash
pip install "git+https://github.com/raj200501/noise-floor"
```

`decompose` also needs a GLMM backend: the `glmm` extra installs statsmodels, and the `r` extra
installs the Python bridge to R for lme4, which needs R with the lme4 package as well.

```bash
pip install "evalstats[glmm] @ git+https://github.com/raj200501/noise-floor"
pip install "evalstats[r] @ git+https://github.com/raj200501/noise-floor"
```

There is no tagged release yet, and the version number stays fixed while the project's
preregistered study pins its analysis code, so the version does not identify a state of the
library. For a reproducible install, pin a commit:

```bash
pip install "git+https://github.com/raj200501/noise-floor@<commit>"
```

## Quickstart

Give it one row per run, with the columns model, task, run, and outcome (a score between zero and
one):

```python
from evalstats import paired_difference, rank_confidence, read_results

results = read_results("my_runs.csv")  # CSV, TSV, or JSON Lines

cmp = paired_difference(results, "agent-a", "agent-b")  # paired by task, clustered on tasks
d = cmp.difference  # an Interval: estimate, lo, hi, level, method
print(f"A - B = {d.estimate:+g}, interval [{d.lo:+g}, {d.hi:+g}]")
print("ordering supported:", cmp.supported)

ranks = rank_confidence(results)  # simultaneous rank intervals for every entry
print("could rank first:", ranks.top_set)
```

`rank_confidence` draws a fresh random seed for its bootstrap unless you pass `seed=` (any
integer), so its intervals, and the entries that could rank first, can change slightly between
runs on the same data; pass a seed when reruns must match. `confidence_report`,
`evalstats.gate.gate`, and the command line fix their seeds by default.

The same analyses run from the shell:

```bash
evalstats compare my_runs.csv --a agent-a --b agent-b
evalstats rank my_runs.csv
evalstats power my_runs.csv --a agent-a --b agent-b
evalstats report my_runs.csv > report.md
```

`compare` prints the paired difference and its interval, `rank` the simultaneous rank
intervals, `power` the minimum detectable effects, and `report` a Markdown confidence report,
which the last line saves to report.md. With `--from inspect` or `--from harbor`, a command reads
a harness's own output instead of a table; `evalstats <command> --help` lists every option.

## What it computes

- Paired comparisons on the tasks two models share, with task-clustered intervals
  (`paired_difference`), differences of two contrasts (`contrast_difference`), and one model's
  score with its interval (`score_interval`).
- Intervals for a mean over tasks: a task-clustered t interval and task-bootstrap intervals
  (percentile and BCa), plus Wilson score intervals for success rates near the ends of their
  range (`cluster_wilson_interval`, `mover_wilson_interval`).
- Power and minimum detectable effects for a paired design, with the variance inputs estimated
  from your own results or implied by a fitted logit model (`mde`, `power_at`, `tasks_needed`).
- Simultaneous or marginal rank intervals for every entry, the entries that could rank first,
  and support for each adjacent ordering (`rank_confidence`). The simultaneous intervals are
  designed to hold for every entry at once, but an exploratory check found that their joint
  coverage can fall below the nominal level when entries tie.
- Variance components of the outcomes from a logit mixed model (GLMM), fitted with lme4 or
  statsmodels (`decompose`).
- Bounds on each score over every way of scoring runs whose outcome is ambiguous, such as
  infrastructure errors and timeouts, and the adjacent orderings that hold under all of them
  (`policy_bounds`).
- A Markdown confidence report for a leaderboard (`confidence_report`, `evalstats report`).

Readers: `read_csv`, `read_jsonl`, and `read_results` take CSV, TSV, or JSON Lines tables, and
`evalstats.readers.concat` combines tables and refuses a run that appears twice. For rows already
in a pandas DataFrame, use `EvalResults.from_frame(df)`, whose `model=`, `task=`, `run=`, and
`outcome=` options name your columns; it runs the readers' checks (each outcome between zero and
one, each run once), which the plain constructor `EvalResults(df)` skips.
`evalstats.adapters` reads Inspect AI logs (`read_inspect`), Harbor job directories
(`read_harbor`), and SWE-bench reports (`read_swebench`) without importing those packages, and
records each run's status for the bounds. Recent Inspect versions compress `.eval` logs with
zstd: unless your Python's standard library reads zstd, also run `pip install zstandard`
(inspect-ai depends on it, so an environment with Inspect installed has it already), or convert
the logs with `inspect log convert <log> --to json --output-dir <dir>`.

## Exploratory additions

These modules are new and exploratory: no preregistered analysis uses them, and each module's
documentation states its limits.

- `evalstats.gate`: a regression gate for CI. `gate` compares candidates with a baseline on the
  baseline's tasks, counts a crashed or missing task or run as a failure by default, and maps the
  decision to an exit code. In the default regression mode, a pass states the regression the
  gate detects with the requested power, and that a smaller one can pass.
- `evalstats.passk`: pass@k and pass^k with task-clustered intervals and a paired comparison.
- `evalstats.plan`: a run-budget planner that splits a budget between tasks and runs per task
  to minimize the paired t test's detectable effect, computed from the noncentral t
  distribution.
- `evalstats.rank_studentized`: rank confidence sets with a studentized critical value, beside
  the unchanged `rank_confidence`.

## Checked intervals

The library ships a record of the designs at which an interval method failed the project's
coverage simulations. Using a method with no more tasks than a design where it failed emits
`UnsupportedDesignWarning`, which names the failing design and what to prefer instead. A method
or design that no simulation covered raises no warning, so the absence of a warning is not
evidence of coverage. The simulations and their results are in the technical report.

## More

- [API reference](https://github.com/raj200501/noise-floor/blob/main/docs/api/evalstats.md),
  generated from the docstrings
- [Runnable examples](https://github.com/raj200501/noise-floor/tree/main/docs/examples), all on
  synthetic or mock data
- [Changelog](https://github.com/raj200501/noise-floor/blob/main/CHANGELOG.md)
- [Contributing](https://github.com/raj200501/noise-floor/blob/main/CONTRIBUTING.md) and
  [issues](https://github.com/raj200501/noise-floor/issues)

MIT licensed ([LICENSE](https://github.com/raj200501/noise-floor/blob/main/LICENSE)).
