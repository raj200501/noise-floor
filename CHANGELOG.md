# Changelog

Changes to evalstats, the library in `src/evalstats` that the package ships, newest first. The
study code in `src/noisefloor` is not part of the library and is not listed here; its changes
are recorded in DECISIONS.md and docs/LOG.md, and changed or withdrawn claims in CORRECTIONS.md.

evalstats has no tagged release and is not published on PyPI; the PyPI project named evalstats
is unrelated (DECISIONS.md D-058). The version stays 0.0.1 because it is recorded in `uv.lock`,
which the analysis-code pin covers (CONTRIBUTING.md): changing it changes the pinned hash, which
the preregistered E1 analysis and its `--verify` refuse unless a frozen amendment of
`prereg/0004-e1-factorial.md` allows it. So the version does not identify a state of the
library; a commit does. To install a fixed commit:

```bash
pip install "git+https://github.com/raj200501/noise-floor@<commit>"
pip install "evalstats[glmm] @ git+https://github.com/raj200501/noise-floor@<commit>"  # with statsmodels
```

## Unreleased

### Changed

- Packaging: the source distribution contains only the library (`src/evalstats`) and the files
  the build backend adds (`pyproject.toml`, the package page, `LICENSE`, `.gitignore`); before,
  it packed the whole repository, tests, data snapshots, and artifacts included, under the
  library's MIT label. The wheel still contains only the evalstats package.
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
