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

Install evalstats from the repository. The name evalstats on PyPI belongs to an unrelated
project, so installing that name from PyPI gets a different library with the same import name.

```bash
pip install "git+https://github.com/raj200501/noise-floor"
pip install "evalstats[glmm] @ git+https://github.com/raj200501/noise-floor"  # statsmodels GLMM backend
pip install "evalstats[r] @ git+https://github.com/raj200501/noise-floor"     # lme4 backend; needs R and lme4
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
from evalstats import paired_difference, rank_confidence, read_csv

results = read_csv("my_runs.csv")

cmp = paired_difference(results, "agent-a", "agent-b")  # paired by task, clustered on tasks
print(cmp.difference, "ordering supported:", cmp.supported)

ranks = rank_confidence(results)  # simultaneous rank intervals for every entry
print("could rank first:", ranks.top_set)
```

The same analyses run from the shell:

```bash
evalstats compare my_runs.csv --a agent-a --b agent-b  # paired difference and its interval
evalstats rank my_runs.csv                             # simultaneous rank intervals
evalstats power my_runs.csv --a agent-a --b agent-b    # minimum detectable effects
evalstats report my_runs.csv > report.md               # Markdown confidence report
```

With `--from inspect` or `--from harbor`, a command reads a harness's own output instead of a
table; `evalstats <command> --help` lists every option.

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
  and support for each adjacent ordering (`rank_confidence`).
- Variance components of the outcomes from a logit mixed model (GLMM), fitted with lme4 or
  statsmodels (`decompose`).
- Bounds on each score over every way of scoring runs whose outcome is ambiguous, such as
  infrastructure errors and timeouts, and the adjacent orderings that hold under all of them
  (`policy_bounds`).
- A Markdown confidence report for a leaderboard (`confidence_report`, `evalstats report`).

Readers: `read_csv`, `read_jsonl`, and `read_results` take CSV, TSV, or JSON Lines tables.
`evalstats.adapters` reads Inspect AI logs (`read_inspect`), Harbor job directories
(`read_harbor`), and SWE-bench reports (`read_swebench`) without importing those packages, and
records each run's status for the bounds.

## Checked intervals

Interval methods that the project's coverage simulations checked carry a validity record: using
a method at a design at least as small as one where it failed its check emits
`UnsupportedDesignWarning`, which names the failing design and an alternative. The simulations
and their results are in the technical report.

## More

- [API reference](https://github.com/raj200501/noise-floor/blob/main/docs/api/evalstats.md),
  generated from the docstrings
- [Runnable examples](https://github.com/raj200501/noise-floor/tree/main/docs/examples), all on
  synthetic or mock data
- [Changelog](https://github.com/raj200501/noise-floor/blob/main/CHANGELOG.md)
- [Contributing](https://github.com/raj200501/noise-floor/blob/main/CONTRIBUTING.md) and
  [issues](https://github.com/raj200501/noise-floor/issues)

MIT licensed ([LICENSE](https://github.com/raj200501/noise-floor/blob/main/LICENSE)).
