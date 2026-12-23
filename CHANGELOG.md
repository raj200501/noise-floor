# Changelog

Changes to evalstats, the library in `src/evalstats` that the package ships, newest first. The
study code in `src/noisefloor` is not part of the library and is not listed here; its changes
are recorded in DECISIONS.md and docs/LOG.md, and changed or withdrawn claims in CORRECTIONS.md.

evalstats has no tagged release and is not published on PyPI; the PyPI project named evalstats
is a different project (DECISIONS.md D-058). The version stays 0.0.1 because it is recorded in `uv.lock`,
which the analysis-code pin covers (CONTRIBUTING.md): changing it changes the pinned hash, which
the preregistered E1 analysis and its `--verify` refuse unless a frozen amendment of
`prereg/0004-e1-factorial.md` allows it. So the version does not identify a state of the
library; a commit does. To install a fixed commit:

```bash
pip install "git+https://github.com/raj200501/noise-floor@<commit>"
pip install "evalstats[glmm] @ git+https://github.com/raj200501/noise-floor@<commit>"  # with statsmodels
```

## Unreleased

### Added

- `python -m evalstats` runs the command line, as the `evalstats` script does.
- Every command that reads rows labels synthetic input: when a `synthetic` column marks a row
  it analyzes, its text carries a synthetic-data note and its JSON sets `synthetic`.
- `evalstats.gate`: a regression gate for CI. It compares candidates with a baseline on paired
  tasks, counts a missing task, and each run a candidate is short of the baseline's run count on a
  task, as a failure by default (`GateRow.n_missing_runs`, D-065), applies Holm's correction across
  candidates, and maps the decision to an exit code. On a pass it states the largest regression the
  candidate's interval allows and, as a power statement, the regression the run would detect (a
  smaller one can pass). At designs where E0's paired bootstrap cell failed its coverage check, the
  bootstrap is refused; other methods run with the library's warning (DECISIONS.md D-055, D-059,
  D-060). Exported at top level: `GateResult`, `GateRow`, `GateUsageError`, `MissingTasksWarning`,
  `exit_code_for`, `render_gate`, and `holm` (Holm's step-down adjustment, from
  `evalstats.multiplicity`). The function itself is `evalstats.gate.gate`: exporting it would rebind
  the name `evalstats.gate` from the module to the function.
- `evalstats.plan`: a run-budget planner. `allocate` splits a budget between tasks and runs
  per task to minimize the paired t test's exact detectable effect (noncentral t); `mde_t`,
  `power_t`, and `tasks_needed_t` give the exact values beside the normal approximations of
  `mde` and `tasks_needed`; `simulate_power` checks a design by simulation (exploratory).
  These and their results, `Allocation` and `SimulatedPower`, are exported at top level.
- `evalstats.passk`: pass@k and pass^k with task-clustered intervals and a paired comparison;
  exploratory for k above 1 until a coverage check is preregistered. Exported at top level:
  `pass_at_k`, `pass_hat_k`, `paired_k`, `task_estimates`, `task_pass_at_k`,
  `task_pass_hat_k`, `KScore`, `KComparison`, `TaskEstimates`, and `NearBoundaryWarning`.
- `evalstats.rank_studentized`: rank confidence sets with a studentized critical value
  (exploratory, D-051), exported at top level as `rank_confidence_studentized`;
  `rank_confidence` is unchanged.
- `evalstats.readers.concat`: combines result tables and refuses a run that appears twice;
  exported at top level as `concat`.
- Command line: `score` gives each model's score with a task-clustered interval
  (`cluster_wilson` by default), and pass@k and pass^k with `--pass-at K` and `--pass-hat K`;
  `gate` runs the regression gate (exit 0 pass, 3 fail, 1 data error, 2 usage error;
  `--summary-md PATH` appends a Markdown summary, and `--json` carries every field); `plan`
  splits a run budget with `allocate`. `--from swebench` reads one SWE-bench report file or
  directory per submission (`--instances`, `--label`, `--on-unknown`) and combines them with
  `concat`. `rank` and `report` take `--method fixed-se|studentized` (studentized is
  exploratory, D-051); `power --exact` adds the paired t test's exact MDE (`mde_t`) beside
  the normal approximation, which stays the default; `compare --metric pass@k|pass^k --k K`
  compares pass@k or pass^k with `paired_k`. `score` and `plan` say when the rows are marked
  synthetic, and `plan` and `power --exact` say that the planner is exploratory. `report` names
  the rank method it used.
- `FitFailedError`, exported at top level: raised when no optimizer fits a mixed model.

### Changed

- Readers: model, task, and run ids stay text (an id such as `NA` is not a missing value);
  tables may be gzipped and may start with `#` comment lines; JSON Lines are read as UTF-8;
  a URL is refused with a clear error instead of being fetched; a missing-column error names
  the file's columns and the flags or keywords that name them.
- Packaging: the source distribution contains only the library (`src/evalstats`) and the files
  the build backend adds (`pyproject.toml`, the package page, `LICENSE`, `.gitignore`); before,
  it packed the whole repository, tests, data snapshots, and artifacts included, under the
  library's MIT label. The wheel still contains only the evalstats package.
- Command line (D-055): `report` takes `--status-col` and `--ambiguous` and names the statuses
  its bounds do not cover; `compare`, `rank`, and `power` count runs that are not ok and take
  `--policy`; bootstrap seeds default to 0, so reruns match; `--json` carries the verdicts,
  warnings, notes, evalstats version, and a description of the input. Exit codes: 0 when a
  command finishes (for `gate`, a pass) and 3 when `gate` fails; 2 for a usage error that
  argparse or `gate` reports, a misuse of the `--from swebench` input options, the `--metric`
  and `--k` of `compare` given apart, or a value `power --exact` cannot use; 1 for any other
  error, an input that cannot be read or used included. The other checks of option values keep
  exit 1 in `compare`, `rank`, `power`, and `report`, and `score` and `plan` follow them (for
  example `--ambiguous ok`, a level outside (0, 1), or a budget too small to plan). A library
  message that advises a keyword argument shows the command's flag instead, but only where the
  command has that flag and accepts the value: in `prefer method='X'` and in the advice that
  `method='X'` keeps a width floor, `method='X'` becomes `--method X`; `gate` shows
  `--missing`; and `plan` shows its options in place of the keywords of `allocate`. `decompose`
  warns that statsmodels' variational-Bayes intervals are approximate and have no coverage
  check, and suggests R with lme4 or `--no-intervals`. Under `--policy exclude`, `rank`'s
  summary line counts the tasks on which the policy left out every run beside its dropped tasks
  (the `--json` field `dropped_tasks` still leaves them out), and its error for too few tasks
  asks for tasks on which every model has a scored run (D-070).
- Readers and command line: a header separated by tabs or semicolons gets a hint that names the
  fix (`read_results` reads a `.tsv` file as tab-separated), and the error for a compressed
  Inspect log gives the conversion Inspect accepts, `inspect log convert <log> --to json
  --output-dir <dir>`; on the command line, every option has help text that names its default, if
  it has one, and a command run without an input names the missing input once (D-071, D-072).
- Package metadata: project URLs, keywords, and classifiers; the deprecated license classifier
  is dropped (the license is the SPDX expression MIT); the package page is docs/evalstats.md,
  which describes the library alone, instead of the research project's README.

## 0.0.1 (not tagged)

The version of every commit since the first (2026-10-23). This section describes the library as
it stood when the audit round of 2026-12-23 began; later changes are listed under Unreleased.

### Added

- Results data: `EvalResults`, one row per model, task, run, and outcome with optional
  covariates; `PairedScores`; and `SchemaError` for input that does not fit.
- Table readers: `read_csv`, `read_jsonl`, and `read_results` (CSV, TSV, or JSON Lines, chosen
  by file extension).
- Harness readers in `evalstats.adapters`: `read_inspect` (Inspect AI `.eval` and `.json` logs),
  `read_harbor` (Harbor job directories), and `read_swebench` (SWE-bench reports). They parse
  the files directly, without importing the harness packages, and give each run a status, one
  of `STATUSES`.
- Comparisons: `paired_difference` (paired by task, clustered on tasks), `contrast_difference`
  (the difference of two contrasts, from 2026-11-04), and `score_interval`, returning
  `PairedComparison`, `ContrastDifference`, and `ScoreInterval`.
- Intervals, each returning an `Interval`: `interval_for_mean`, `t_interval`,
  `cluster_robust_mean`, `percentile_interval`, `bca_interval`, and the Wilson score intervals
  `cluster_wilson_interval` and `mover_wilson_interval` (from 2026-11-04).
- Power and minimum detectable effects: `PairedDesign`, `design_from_results`,
  `design_from_logit` (from 2026-11-04), `mde`, `power_at`, and `tasks_needed`.
- Rank confidence: `rank_confidence`, simultaneous or marginal rank intervals with support for
  each adjacent ordering, returning `RankConfidence`, `RankInterval`, and `AdjacentPair`.
- Variance components: `decompose`, a logit GLMM fitted with lme4 through rpy2 (the `r` extra,
  with R and lme4 installed) or with statsmodels (the `glmm` extra), returning `Decomposition`
  and `VarianceComponent`.
- Policy-sensitivity bounds: `policy_bounds`, bounds on each score over every way of scoring
  ambiguous runs, returning `PolicyReport`, `BoundedScore`, and `BoundedPair`.
- Reports: `confidence_report` and `render_report`, a Markdown confidence report (from
  2026-11-25).
- Validity warnings: `UnsupportedDesignWarning` (in `evalstats.validity`, from 2026-11-04),
  emitted when an interval method is used at a design at least as small as one where it failed
  its coverage check in the E0 simulations; the failing designs are listed in
  `src/evalstats/data/validity.json`, which the package ships.
- Command line: `evalstats` with the commands `compare`, `power`, `rank`, `decompose`, and
  `report`. `report` works from 2026-11-25 (it was listed before and exited as not
  implemented), and from the same day `--from inspect` and `--from harbor` let every command
  read a harness's own output.

### Changed

- 2026-11-11: `policy_bounds` cuts the interval of a success rate to the range of a success
  rate (CORRECTIONS.md).
