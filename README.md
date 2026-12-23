# noise-floor

[![ci](https://github.com/raj200501/noise-floor/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/raj200501/noise-floor/actions/workflows/ci.yml)
[![Python versions tested in CI](docs/badges/python.svg)](pyproject.toml)
[![MIT license](docs/badges/license.svg)](LICENSE)
[![analysis plans preregistered](docs/badges/preregistered.svg)](prereg)
[![result numbers traced to artifacts](docs/badges/claims.svg)](docs/INTEGRITY.md)

**How much of a leaderboard gap is the model, and how much is noise?**

noise-floor finds which differences between AI agents on a benchmark the data can resolve. Its
library, **evalstats**, compares agents task by task with paired intervals, puts an interval on
every rank, says how many tasks a target gap needs, and reads Inspect AI, Harbor, and SWE-bench
output directly. Here it reanalyzes public agent leaderboards under a preregistered plan and
bounds how far their rankings move when ambiguous runs such as timeouts are scored differently.
A preregistered factorial study of how much of agent success comes from the model is a frozen
design with no results yet.

**On the public Terminal-Bench 2.0 leaderboard, the data separate only <!-- claim:e2.tb2.adjacent.supported -->2 of <!-- claim:e2.tb2.adjacent.pairs -->65
adjacent pairs, both at the bottom of the board, and <!-- claim:e2.tb2.first -->15 of its <!-- claim:e2.tb2.entries -->66 entries could rank first.** A
pair (two entries next to each other in the ranking) is separated, and its ordering supported,
when its own paired 95% interval excludes zero; an
entry could rank first when its simultaneous 95% rank interval, built to hold for all entries at
once, includes first place. The top two differ by <!-- claim:e2.tb2.top.diff -->+0.018 in task success rate (95% paired CI
[<!-- claim:e2.tb2.top.lo -->-0.041, <!-- claim:e2.tb2.top.hi -->+0.077]), so their order is not statistically supported.

[![Terminal-Bench 2.0 gaps between adjacent entries with their paired intervals; gray rows cross zero, orange rows are the separated pairs](docs/figures/e2-tb2-gaps-compact.svg)](docs/figures/e2-tb2-gaps.svg)

Gray rows cross zero, so the data do not support that ordering; orange rows are the separated
pairs. The [full figure](docs/figures/e2-tb2-gaps.svg) labels every pair.

Where a pair's own interval excludes zero, the analysis says so: on Epoch AI's SWE-bench Verified
runs, <!-- claim:e2.epoch.adjacent.supported -->3 of <!-- claim:e2.epoch.adjacent.pairs -->31
adjacent pairs are separated, among them the leader's margin over second (<!-- claim:e2.epoch.top.diff -->+0.041, 95% paired
CI [<!-- claim:e2.epoch.top.lo -->+0.010, <!-- claim:e2.epoch.top.hi -->+0.073]). That is a per-pair reading; the simultaneous rank intervals still
leave <!-- claim:e2.epoch.first -->4 entries that could rank first.

| Board (confidence report) | Separated pairs | Could rank first | Median rank width |
|---|---:|---:|---:|
| [Terminal-Bench 2.0](docs/leaderboards/tb2.md): <!-- claim:e2.tb2.entries -->66 entries, <!-- claim:e2.tb2.tasks -->89 tasks | <!-- claim:e2.tb2.adjacent.supported -->2 of <!-- claim:e2.tb2.adjacent.pairs -->65 | <!-- claim:e2.tb2.first -->15 | <!-- claim:e2.tb2.rankwidth -->35 ranks |
| [SWE-bench Verified (Epoch AI)](docs/leaderboards/epoch-swebench.md): <!-- claim:e2.epoch.entries -->32 entries, <!-- claim:e2.epoch.tasks -->454 tasks | <!-- claim:e2.epoch.adjacent.supported -->3 of <!-- claim:e2.epoch.adjacent.pairs -->31 | <!-- claim:e2.epoch.first -->4 | <!-- claim:e2.epoch.rankwidth -->21 ranks |

Pairs are separated when their paired, task-clustered 95% interval excludes zero; rank intervals
are simultaneous 95% intervals from a task bootstrap on the tasks where every entry has a scored
run (the task counts above). Both boards are snapshots retrieved 2026-11-04 and pinned by hash
([docs/DATA.md](docs/DATA.md)). Every column follows a plan frozen before any interval, ordering test, or rank set was
computed ([`prereg/0001`](prereg/0001-e2-leaderboard-reanalysis.md), amended for SWE-bench
Verified by [`prereg/0002`](prereg/0002-e2-amend-epoch-reference-rule.md)); [Key
results](#key-results) adds exploratory columns, among them the smallest gap each board's design
can detect beside its typical gap between neighbors.

**Why it matters.** Choices of model and agent ride on leaderboard gaps, and on these boards the
data resolve few of the adjacent ones. Each entry is one configuration of model, harness, and
settings, so these results concern entries as run, and scores move with more than the model:
[Segato (Anthropic)](https://www.anthropic.com/research/infrastructure-noise) reports that
container resource settings moved Terminal-Bench 2.0 scores by several percentage points for
Claude models. evalstats makes the paired, task-level analysis the default, so the same check
takes a few lines on your own evals.

**Who it is for.** Eval and agent teams comparing models or harnesses, benchmark maintainers, and
anyone reading a leaderboard to make a decision.

### Quickstart

Run evalstats on a synthetic fixture with planted effects. It makes no model calls and needs no
network after the install (Python 3.11 or later; about a minute):

```bash
git clone https://github.com/raj200501/noise-floor && cd noise-floor
python3 -m venv .venv && . .venv/bin/activate
pip install .
evalstats report fixtures/demo/synthetic_results.csv
```

The report gives each entry's simultaneous rank interval and tests every adjacent ordering on the
tasks every entry has. Part of what it prints:

```text from=artifacts/demo/readme-excerpt.txt
**Synthetic data.** The rows are marked synthetic; these are not model results.

| Rank | Entry | Score | Rank interval | Could rank first |
|---:|---|---:|:---:|:---:|
| 1 | synth-beta | 0.658 | 1 to 3 | yes |
| 2 | synth-alpha | 0.636 | 1 to 3 | yes |
| 3 | synth-gamma | 0.633 | 1 to 3 | yes |
| 4 | synth-delta | 0.461 | 4 to 4 | no |

1 of 3 adjacent orderings are supported: their paired 95% interval excludes zero.

| Higher | Lower | Gap | Interval | Supported |
|---|---|---:|:---:|:---:|
| synth-beta | synth-alpha | +0.022 | [-0.044, +0.089] | no |
| synth-alpha | synth-gamma | +0.003 | [-0.067, +0.072] | no |
| synth-gamma | synth-delta | +0.172 | [+0.101, +0.243] | yes |
```

The fixture plants a known ranking: in its one synthetic draw the observed top two come out
reversed, the paired interval supports neither order, and `make demo` prints this beside the
planted truth. In the Quickstart's venv, `PYTHONPATH=src python -m noisefloor.demo` prints the
same; `make demo` needs uv and, like `make setup`, syncs `.venv` to the lock file, which can
replace the Quickstart's environment with one that has no pip ([Reproduce](#reproduce)).

To use the library from any directory, install it from this repository. It is not on PyPI: the
PyPI project named evalstats is a different one with the same import name.

```bash
pip install "git+https://github.com/raj200501/noise-floor"
```

## Key results

The technical report, [docs/REPORT.md](docs/REPORT.md), gives the methods, every result with
its interval, the E1 design, and the limitations in full.

| Result | Finding | Artifact | Plan |
|---|---|---|---|
| Terminal-Bench 2.0 reanalysis ([scores](docs/figures/e2-tb2-scores.svg)) | <!-- claim:e2.tb2.adjacent.supported -->2 of <!-- claim:e2.tb2.adjacent.pairs -->65 adjacent pairs separated; median rank interval <!-- claim:e2.tb2.rankwidth -->35 ranks wide | [results.json](artifacts/e2/tb2/results.json) | [`prereg/0001`](prereg/0001-e2-leaderboard-reanalysis.md) |
| SWE-bench Verified reanalysis ([scores](docs/figures/e2-epoch-swebench-scores.svg), [gaps](docs/figures/e2-epoch-swebench-gaps.svg)) | <!-- claim:e2.epoch.adjacent.supported -->3 of <!-- claim:e2.epoch.adjacent.pairs -->31 adjacent pairs separated; the leader's margin over second is <!-- claim:e2.epoch.top.diff -->+0.041 (CI <!-- claim:e2.epoch.top.lo -->+0.010 to <!-- claim:e2.epoch.top.hi -->+0.073), a per-pair reading: <!-- claim:e2.epoch.first -->4 entries could still rank first | [results.json](artifacts/e2/epoch-swebench/results.json) | [`prereg/0001`](prereg/0001-e2-leaderboard-reanalysis.md), [`prereg/0002`](prereg/0002-e2-amend-epoch-reference-rule.md) |
| Policy sensitivity (E3) | Adjacent orderings whose gap stays above zero under every scoring of ambiguous runs, before sampling error: <!-- claim:e3.tb2.identified -->1 of <!-- claim:e2.tb2.adjacent.pairs -->65 on Terminal-Bench (<!-- claim:e3.tb2.robust -->0 once sampling error is added), <!-- claim:e3.epoch.identified -->19 of <!-- claim:e2.epoch.adjacent.pairs -->31 on SWE-bench Verified (<!-- claim:e3.epoch.robust -->3 once sampling error is added); on SWE-bench Verified many of these hold only because neither entry has an ambiguous run, so the bounds equal the observed gap; the sampling-error counts rest on an interval that has no coverage cell of its own | [bounds.json](artifacts/e3/bounds.json) | [`prereg/0001`](prereg/0001-e2-leaderboard-reanalysis.md), [`prereg/0002`](prereg/0002-e2-amend-epoch-reference-rule.md) |
| Library validity (E0's first part, synthetic) | <!-- claim:e0.cells -->22 coverage cells simulated; the cell that fails the coverage rule (the small-sample paired-difference bootstrap) is flagged as unsupported and makes the library warn; <!-- claim:e0.crosschecks -->22 cross-checks against statsmodels, SciPy, and R agree within tolerance | [coverage.json](artifacts/e0/coverage.json) | [`prereg/0003`](prereg/0003-e0-coverage-grid-part1.md) |
| Factorial study (E1) | Preregistered and frozen; no results until both of its arms have ended. The Claude slice has not run; as preregistered, it cannot reach the run count G7 requires before its end date, so G7 passes only if a dated amendment moves that date ([E1](#e1-the-preregistered-factorial-study)) | n/a | [`prereg/0004`](prereg/0004-e1-factorial.md), [`prereg/0005`](prereg/0005-e0-glmm-cells.md), [`prereg/0006`](prereg/0006-g6-recovery.md) |

**Exploratory, not preregistered: the noise floor of each board's own design**
([script](tools/noise_floor.py), [artifact](artifacts/e2/noise_floor.json)). A pair's detectable
gap, its minimum detectable effect (MDE), is the smallest true difference in success rate that
its design detects with 80% power at two-sided alpha 0.05 (normal approximation).

| Leaderboard | Median detectable gap | Median adjacent gap | Pairs whose gap reaches their detectable gap |
|---|---:|---:|---:|
| Terminal-Bench 2.0 | <!-- claim:nf.tb2.mde -->0.097 | <!-- claim:nf.tb2.gap -->0.007 | <!-- claim:nf.tb2.atleast -->1 of <!-- claim:e2.tb2.adjacent.pairs -->65 |
| SWE-bench Verified | <!-- claim:nf.epoch.mde -->0.048 | <!-- claim:nf.epoch.gap -->0.004 | <!-- claim:nf.epoch.atleast -->2 of <!-- claim:e2.epoch.adjacent.pairs -->31 |

The medians are over adjacent pairs. This restates the unresolved orderings on the scale of the
gap rather than adding evidence, and a gap below its detectable gap does not show that the true
gap is small.

## Use it on your own benchmark or agent

Give evalstats one row per run: a CSV, TSV, or JSONL table with model, task, run, and outcome
columns.

```python
from evalstats import paired_difference, rank_confidence, read_results
from evalstats import design_from_results, tasks_needed

results = read_results("my_runs.csv")  # CSV, TSV, or JSONL: model, task, run, outcome in [0, 1]

cmp = paired_difference(results, "agent-a", "agent-b")  # paired by task, clustered on tasks
d = cmp.difference  # the estimate and its 95% CI
print(f"A - B = {d.estimate:+.3f} [{d.lo:+.3f}, {d.hi:+.3f}], separated: {cmp.supported}")

ranks = rank_confidence(results, seed=0)  # simultaneous 95% rank intervals for every entry
print("could rank first:", ranks.top_set)

design = design_from_results(results, "agent-a", "agent-b")  # needs tasks with 2+ runs each
print("tasks for a 0.03 gap at 3 runs each:", tasks_needed(0.03, design, runs_per_task=3))
```

<details>
<summary>Missing tasks, crashed runs, and power at small task counts</summary>

A comparison leaves out tasks that only one of its two entries has (`cmp.unpaired_tasks_a` and
`cmp.unpaired_tasks_b` count them), and the rank intervals leave out tasks that some entry lacks
(`ranks.dropped_tasks`). If a crash left no rows for a task, add a row for it that scores zero,
with status `infra_error`, as the Inspect and Harbor readers do, so that the crash counts against
the entry. A score of an Inspect log can therefore differ from the accuracy in the log's own
header, which leaves out samples without a score; from the shell, `--policy exclude` leaves out
the runs whose status `--ambiguous` lists instead.

`mde` gives the smallest gap a design detects at a chosen power (its minimum detectable effect,
MDE), and `tasks_needed` the number of tasks a target gap requires. Both use the normal
approximation, which is optimistic at small task counts; `evalstats.plan.mde_t` and
`tasks_needed_t` give the paired t test's values (exploratory; `evalstats power --exact` from the
shell), and `evalstats.plan.allocate` splits a budget between tasks and runs.
`design_from_results` needs shared tasks on which both models have two or more runs. From the
shell, `power` and `plan` fall back when no task has them, and with mixed run counts they note
that their MDEs err on the large side.

</details>

evalstats also reads a harness's own output files, without importing the harness's package:

```python
from evalstats import paired_difference, policy_bounds
from evalstats.adapters import read_inspect  # also read_harbor and read_swebench

results = read_inspect("logs/")  # Inspect AI .eval or .json logs: one row per sample and epoch
print("models:", results.models)  # names as recorded in the logs
cmp = paired_difference(results, "model-a", "model-b")
print(f"model-a - model-b = {cmp.difference.estimate:+.3f}, separated: {cmp.supported}")

# Errored, limit-hit, and invalidated samples get a status. Bound each score over every way of
# scoring them. An adjacent ordering is identified if it holds under all of them, and robust if
# its interval, which adds sampling error, also excludes zero.
report = policy_bounds(results)
for m in report.models:
    print(f"{m.model}: score between {m.lower:.3f} and {m.upper:.3f}")
for p in report.adjacent:  # p.higher and p.lower name the two entries
    print(p.higher, ">", p.lower, "identified:", p.identified, "robust:", p.robust)
```

The same analyses run from the shell (in the Quickstart's activated venv as they are; with uv
instead, prefix `uv run`):

```bash
# paired difference and CI
evalstats compare my_runs.csv --a agent-a --b agent-b
# simultaneous rank intervals
evalstats rank my_runs.csv
# MDE and tasks needed
evalstats power my_runs.csv --a agent-a --b agent-b --effect 0.03
# GLMM variance components (needs a GLMM backend; can take a minute)
evalstats decompose my_runs.csv
# scores, pass@k, and pass^k
evalstats score my_runs.csv --pass-at 3 --pass-hat 3
# regression gate for CI
evalstats gate my_runs.csv --baseline agent-b --candidate agent-a
# tasks and runs for a budget
evalstats plan my_runs.csv --a agent-a --b agent-b --budget 2000
# Markdown confidence report, from a table, Inspect AI logs, or a Harbor job directory
evalstats report my_runs.csv > report.md
evalstats report logs/ --from inspect
evalstats report jobs/my-job --from harbor
```

In zsh, run `setopt interactivecomments` first, or paste the commands without the comment lines.

<details>
<summary>Reader options, pass@k, the rank method, GLMM backends, and compressed Inspect logs</summary>

The readers' options are flags too (`--scorer` and `--run-key` for Inspect, `--reward-key` and
`--model-label` for Harbor, `--instances` and `--label` for SWE-bench); `evalstats <command> --help`
lists them all. `score` adds pass@k, the chance that at least one of k runs succeeds, and
pass^k, the chance that all k succeed, with task-clustered intervals (exploratory). `rank` and
`report` take `--method studentized`, an exploratory critical value for the rank intervals that
no coverage cell has checked (`D-051`); the default, `fixed-se`, is the preregistered one.

- `decompose` needs a GLMM backend. lme4 through rpy2, with R and lme4 installed
  (`pip install "evalstats[r] @ git+https://github.com/raj200501/noise-floor"`), gives
  profile-likelihood intervals. Without R, the statsmodels fallback
  (`pip install "evalstats[glmm] @ git+https://github.com/raj200501/noise-floor"`) gives
  approximate variational-Bayes intervals that have no coverage check and can be far narrower
  than lme4's profile intervals, so use R with lme4 when the intervals matter.
- Inspect AI 0.3.206 and later write zstd-compressed `.eval` logs, which need Python 3.14 or, on
  Python 3.11 to 3.13, the zstandard package (`pip install zstandard`); or convert the logs first
  with `inspect log convert <log or directory> --to json --output-dir <dir>` and read `<dir>`.
- `rank --marginal` gives marginal rank intervals, which with the default `fixed-se` method have
  a known issue (N2, under [Limitations](#limitations-and-threats-to-validity)).
- `score` defaults to `cluster_wilson`, whose coverage check is pending (E0 part 2), while
  `score_interval` in Python and `report` use `cluster_t`; pass `--method cluster_t` to match them.
- `plan` assumes more tasks can be added; pass `--max-tasks` with the number your benchmark has
  to keep its plan within them.

</details>

**In CI.** `evalstats gate` checks candidates against a baseline on the same tasks and, in a
GitHub Actions step, writes a Markdown summary to the job page:

```bash
evalstats gate my_runs.csv --baseline agent-b --candidate agent-a \
  --summary-md "$GITHUB_STEP_SUMMARY"
```

It exits nonzero, failing the step, when the data support a regression (or, with `--margin`, do not
show non-inferiority within the margin), and on unreadable data or a usage error, each with its own
code (`evalstats gate --help`). A baseline task with no rows for a candidate, and each run a
candidate is short of the baseline's run count on a task, count as failures by default, so a crash
cannot pass as a tie. A pass is not evidence of no regression: the gate prints the regression it
detects at the power set by `--power`, and a smaller one can pass. With `--margin M`, pick M no
smaller than the paired t test's MDE, which `evalstats power --exact` reports for your task sample.
Even then, a candidate that changes nothing fails about as often as that test would miss a real
effect of size M (more often at the smaller default MDE when the tasks are few); with a smaller
margin it fails more often, and well below the MDE it usually fails. `--from inspect` and
`--from harbor` name entries by model, so to gate two versions of one model, write a table whose
model column names each arm. The gate is exploratory; a draft workflow is in
[docs/examples/ci-gate.yml](docs/examples/ci-gate.yml).

Runnable examples, all on synthetic or mock data, are in [docs/examples](docs/examples):
comparing two models, power and MDE, rank confidence, variance decomposition (which needs a GLMM
backend: the `glmm` extra, or R with lme4 and the `r` extra), policy bounds from Inspect logs, a
CI regression gate, pass@k and pass^k, and splitting a run budget between tasks and runs.
The API reference is [docs/api/evalstats.md](docs/api/evalstats.md), and
[CHANGELOG.md](CHANGELOG.md) lists changes; to pin the library to a commit, append `@<commit>`
to the install URL.

## Why these numbers hold up

Each safeguard below comes with the command or the record that shows it:

- *Plans before results.* Every confirmatory analysis follows a preregistration that was frozen,
  hashed, and committed before any of its results were banked; `make prereg-verify` checks that
  each plan predates the artifacts that cite it. The leaderboards' data were public before their
  plan: [`prereg/0001`](prereg/0001-e2-leaderboard-reanalysis.md) discloses a scouting pass that
  read their formats, counts, and aggregate scores, and states that the plan was frozen before any
  interval, ordering test, rank set, or bound was computed.
- *No hand-typed numbers.* Each result number on this page carries a
  [hidden marker](docs/INTEGRITY.md) that ties it to a [banked artifact](artifacts/claims.json):
  in the source, the top two's gap above is preceded by `<!-- claim:e2.tb2.top.diff -->`, and the
  registry maps that id to `/sets/primary/q1/pairs/0/difference` in
  [`artifacts/e2/tb2/results.json`](artifacts/e2/tb2/results.json). `make claimcheck` and
  `make freshness` fail if any number
  drifts from its artifact.
- *Intervals tested before use.* The score, paired, and rank intervals behind the leaderboard
  reanalysis (E2) and the per-entry bounds of the scoring-policy analysis (E3) were checked for
  coverage by simulation at both boards' designs (E0, the coverage study; its first part, on
  synthetic data: <!-- claim:e0.cells -->22 cells, in [coverage.json](artifacts/e0/coverage.json)),
  and <!-- claim:e0.crosschecks -->22 cross-checks against statsmodels, SciPy, and R agree within
  tolerance (`make crosscheck`). Not tested: the rank cells' true scores were far apart, so they
  check rank coverage but not the rank intervals' critical value; no preregistered cell checks
  the joint coverage of the pairwise intervals; and the interval behind E3's counts that also
  allow for sampling error has no coverage cell of its own, and those counts say so.
- *Failures change the library.* The one cell of E0's first part that failed, the paired task
  bootstrap at <!-- claim:report.e0.fail.tasks -->20 tasks with <!-- claim:report.e0.fail.runs -->1 run per task, had coverage <!-- claim:report.e0.fail.cov -->0.908 at nominal 0.95,
  below the preregistered pass point. evalstats now warns on designs that small and names the fix:

  > UnsupportedDesignWarning: paired_difference(method='bootstrap') under-covered in simulation with <!-- claim:report.e0.fail.tasks -->20 tasks (E0 cell P-small-boot: coverage <!-- claim:report.e0.fail.cov -->0.908 at nominal 0.95); prefer method='cluster_t'

  The default method, `cluster_t`, passed at that design with coverage <!-- claim:report.e0.psmallt.cov -->0.944. To make the
  warning an error in a pipeline, import it from the package:
  `warnings.filterwarnings("error", category=evalstats.UnsupportedDesignWarning)`.
- *Results recomputed from pinned data.* `make reproduce` re-derives each board's E2 results, E3's
  bounds included, from hash-pinned snapshots and fails if any result, figure, or report differs
  (byte for byte where it was checked; [Reproduce](#reproduce) gives the one platform caveat).
- *Unflattering findings published too.* Every failing coverage cell, every review finding and
  what was done about it, and every changed claim are on record
  ([docs/REVIEW_LOG.md](docs/REVIEW_LOG.md), [CORRECTIONS.md](CORRECTIONS.md)).

`make verify` runs these offline checks in one command (see [Reproduce](#reproduce)).

## What it is

- **evalstats**, a typed Python library (MIT licensed; its only dependencies are NumPy, SciPy, and
  pandas) that makes the right analysis of eval results the default: paired and task-clustered
  comparisons, Wilson and cluster-robust intervals, bootstrap and mixed-model (GLMM) variance
  components, power and minimum detectable effects, simultaneous rank-confidence sets, and
  policy-sensitivity bounds for runs whose outcome is ambiguous (timeouts, infrastructure errors).
  It reads Inspect AI, Harbor, and SWE-bench outputs as well as plain tables. It ships the list of
  designs where an interval method failed its E0 coverage check and emits
  `UnsupportedDesignWarning` on any design at least that small; a method or design that no banked
  cell covers raises no warning, so no warning is not evidence of coverage. The cells for the GLMM
  and Wilson intervals (E0's second part) have run part way, with nothing banked yet, and the
  interval behind E3's sampling-error counts has no coverage cell of its own.
- **Confidence reports for public leaderboards** (experiments E2 and E3): each submission's score
  with an interval, every adjacent ordering tested on shared tasks, simultaneous rank intervals,
  and how the ranking moves when ambiguous runs are scored differently.
- **A preregistered factorial study of agent success** (E1), frozen with its validation plan
  before any confirmatory data: how the variance in task success splits among model, harness,
  run settings, and time, on procedurally generated mock tasks, with local open-weight models and
  a Claude slice ([design](#e1-the-preregistered-factorial-study)).
- **Integrity tooling that checks this repository's own claims**: a hash chain of frozen
  preregistrations, a claim check that ties every result number in this README and the report
  to the artifact it came from, and a ship-check of fourteen gates (G1 to G14, defined in
  [docs/GATES.md](docs/GATES.md)) run on a fresh clone.

What it is not: a new benchmark, a ranking of anyone's agent, or a statement about why any
submission scored as it did. It measures how much of an observed gap a given eval design can
resolve.

### What it adds

Relative to the work under [Related work](#related-work), evalstats and this repository add:

- **Rank sets for agent leaderboards.** Simultaneous rank intervals, after Mogstad and others,
  computed from per-task results with a task bootstrap, say which entries could rank first.
- **Bounds over scoring rules.** Each score is bounded over every way of scoring ambiguous runs,
  and each ordering is checked under all of them.
- **Warnings tied to simulated coverage.** A method used on a design as small as one where it
  failed its preregistered coverage check warns and names the failing cell.
- **Readers for harness output.** Inspect AI logs, Harbor job directories, and SWE-bench reports
  load directly, without importing the harness.
- **Claim-checked documents.** A script traces every result number in this README and the
  technical report to a banked artifact, and a hash chain fixes each analysis plan before the
  artifacts that cite it.

## How this was built

Raj Kashikar built this with Claude Code working as an autonomous research engineer from a
written brief ([docs/BUILD_BRIEF.md](docs/BUILD_BRIEF.md), the kickoff prompt and the repository's
first README, kept unedited and hash-pinned), under
rules the repository enforces on itself: no hand-typed result numbers, preregistration before
confirmatory data, failures published beside successes, and no paid compute. Some of its
integrity tooling is adapted from the author's earlier raise-v1 repository
([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). The agent's working files are public on
purpose; the [Repository map](#repository-map) says what each holds, and [STATUS.md](STATUS.md#gates)
has progress and open items. Decision ids in backticks, such as `D-057`, name entries in
[DECISIONS.md](DECISIONS.md).

## How it works

```mermaid
flowchart TD
  logs["Per-task run logs"] --> lib["evalstats: paired intervals,<br/>rank sets, bounds"]
  sim["E0 coverage simulations"] -->|"failing designs warn"| lib
  lib --> rep["Confidence reports"]
  pre["Frozen preregistrations"] --> rep
  rep --> gate["claimcheck: every number<br/>traced to an artifact"]
```

The unit of inference is the task. Two agents scored on the same tasks are compared task by
task, and the interval is clustered on tasks, because tasks, not runs, are the scarce sample:
repeated runs of one task are correlated, and treating them as independent overstates
precision. A gap counts as separated only when that paired interval excludes zero. Rank intervals
come from a task bootstrap of the largest deviation over all pairwise gaps, each divided by its
standard error in the original sample; they are built to hold for every entry at once. Because
every resample reuses those standard errors, the critical value leaves out their sampling error,
and E0's rank cells do not test it. The report's
[Rank-confidence sets](docs/REPORT.md#rank-confidence-sets) gives the construction.

## E1: the preregistered factorial study

E1 asks how much of the variance in agent success comes from the model and how much from
everything else a leaderboard holds fixed or ignores. Its plan was frozen on 2026-11-11 in
[`prereg/0004`](prereg/0004-e1-factorial.md), with its validation in
[`prereg/0005`](prereg/0005-e0-glmm-cells.md) and [`prereg/0006`](prereg/0006-g6-recovery.md),
each hashed into the chain in [`prereg/CHAIN.jsonl`](prereg/CHAIN.jsonl). Before any
confirmatory data existed, it fixed:

- the local sample, set by its power analysis: three local open-weight models on 85 mock tasks, each
  task run 18 times per model (4,590 local runs over four UTC days and two time-of-day blocks),
  plus a Claude slice of three tiers on 30 tasks, sized by the usage caps, not by power;
- a half-fraction factorial over harness, timeout, step budget, temperature, and concurrency,
  crossed with model, day, and time-of-day block, with replicate runs to measure run-to-run
  sampling directly;
- a logit GLMM decomposition with parametric-bootstrap and task-jackknife intervals, whose
  coverage is checked first on synthetic data shaped like E1 (E0's second part and the
  planted-component recovery study, G6);
- Holm-adjusted contrast tests within each of six families, with power computed for the Holm
  reading (the eight fixed-factor readings are unadjusted), and the labels a reader needs
  (underpowered families, intervals outside their validated range);
- operational rules: pinned model files and server build, run-code checks before every batch,
  stop rules for infrastructure failures, and local runs sandboxed with no external network.

**Validation runs first.** The local arm starts only after E0's second part (coverage of the GLMM
and Wilson intervals at E1's design, gate G5) and G6 (recovery of planted variance components)
both pass; [Status and roadmap](#status-and-roadmap) says where they stand.

**The Claude slice has not run.** Its runs happen only on the author's own machine, following the
[runbook in docs/PLAN.md](docs/PLAN.md#claude-arm-on-rajs-machine-g7), because the hosted
environment where this repository is built blocks paid model calls by design. The slice starts no
run after its preregistered end, 2026-12-26 04:21:42 UTC, and no cap the brief allows can reach the
Claude-tier run count that G7, the factorial-study gate, requires before then (`D-057`). Only a
dated amendment of `prereg/0004` that moves the end date could, and it would be reported as a
deviation; otherwise G7 will be reported as failing.

**No results yet.** As preregistered, E1 is analyzed only after both arms end; until then it has
no results, and nothing here presents any.

## Status and roadmap

Status as of 2026-12-23.

**Shipped.** evalstats, as a library with readers for Inspect AI, Harbor, and SWE-bench outputs
and a CLI that reads results tables and all three; confidence reports for both reanalyzed
leaderboards ([docs/leaderboards](docs/leaderboards)); and the first part of the E0 coverage
study, whose failing cell (the small-sample paired-difference bootstrap) makes the library warn.
In the latest full ship-check recorded in [STATUS.md](STATUS.md#gates), run on 2026-11-12 and so
before several newer parts of the library (among them the `gate` and `plan` commands and
pass@k), the gates for build and tests, static quality, CI parity, the offline demo, the wheel,
claim and preregistration integrity, documentation, and hygiene passed (hygiene fails at the
latest commit; see below). CI runs `make ci` (lint, type checks, tests, the demo,
the secrets scan, and the claim, freshness, and preregistration checks) on every push to main.

**Next.**

1. *The library.* A distribution name that does not clash on PyPI (`D-058`; renaming changes the
   pinned lock file, so it waits for E1), and the fix for known issue N2 after E1's analysis.
2. *Validation of E1's analysis.* E0's second part (coverage of the GLMM and Wilson intervals at
   E1's design) has resumed and is part way through; the G6 planted-component recovery study has
   all its rows. Every finished raw row is committed, and neither study is banked or reported until
   E0's second part finishes.
3. *The E1 factorial study.* Its local arm starts once both validation studies pass, on the pinned
   llama-server build (or under a frozen amendment of [`prereg/0004`](prereg/0004-e1-factorial.md)
   that replaces the pin, reported as a deviation). Its Claude slice runs on Raj's machine, and G7
   can pass only through a dated amendment that moves the slice's end date
   ([E1](#e1-the-preregistered-factorial-study)). E1 has no results until both arms end.

The gates that depend on this work (G5 and G6 for the validity of E1's analysis, G7 for the
factorial study, and G8 for the E3 bounds on it) fail until it is done, and the independent
review (G12) is repeated on the finished work. Two gates also fail at the latest commit for
other reasons: G12, because the latest review returned BLOCK on issues that have since been
fixed, and it passes only once a later review of the fixed code returns SHIP; and G14 (hygiene),
because the reviewer agent ran more often on one day than its daily cap allows (`D-068`), an
overrun that `make budget` reports; whether to accept it as a recorded deviation is still open.
[STATUS.md](STATUS.md#gates) has the live table of the fourteen gates that `make ship-check`
checks on a fresh clone: which fail at the latest commit and why, and the latest review's
verdict. [docs/GATES.md](docs/GATES.md) defines them.

## Reproduce

```bash
make setup
make verify
```

`make setup` installs the locked environment with uv, which the Makefile needs, and replaces any
`.venv`, the Quickstart's included. In a git clone with full history, `make verify` then runs every
offline check an outsider can run: the checks under [Why these numbers hold
up](#why-these-numbers-hold-up) (the E0 cross-checks report SKIPPED where R or a reference package
is missing), the citation check, and a secrets scan. It runs every step even after one fails, ends
with a pass or the names of the failed steps, needs no network, and calls no model. Run `make` with
no target to list every target.

`make reproduce` re-derives each board's E2 results, E3's bounds included, from the snapshots
pinned by URL, retrieval date, and hash in [docs/DATA.md](docs/DATA.md), and checks the figures,
the leaderboard reports, the derived summaries, the reference list, and the quickstart excerpt
above without rewriting them. It does not rerun the E0 coverage simulations or E1; the ship-check
recounts E0's coverage from its committed raw rows instead. Byte-identical reproduction was checked
on x86 Linux with NumPy's bundled OpenBLAS running more than one thread. With one thread, the last
digits of one SWE-bench Verified bootstrap critical value differ; no reported number changes, and
the failed check names that value by its JSON pointer (`D-052`). The Terminal-Bench snapshot also
holds submissions that the preregistered rules exclude: `make reproduce` applies those
exclusions, and `evalstats report` on the raw snapshot does not.

From a source archive, `make demo`, `make reproduce`, `make claimcheck`, `make freshness`, and
`make citecheck` work; `make prereg-verify` and `make secrets-scan` read git history, so they need
a clone with full history. `uv sync --locked --no-dev` is enough for the demo and reproduce.
Maintainers also run `make ship-check`, all fourteen gates on a fresh clone;
[Status and roadmap](#status-and-roadmap) says which of them fail at the latest commit and why.

## Limitations and threats to validity

- The reanalysis takes each board's published per-task results as given. Entries differ in runs
  per task, and the boards score ambiguous runs in their own ways; E3 shows how far that moves
  the ranking. Its bounds use no information about ambiguous runs and treat timeouts as ambiguous
  even where a board counts them as failures, so they are a sensitivity analysis, not a verdict
  on any board's rule.
- Intervals describe uncertainty about a population of tasks like the benchmark's, not about the
  fixed tasks themselves. Adjacent-pair intervals are per comparison and unadjusted, so a
  multiplicity-adjusted reading would separate no more pairs, and possibly fewer; only the rank
  intervals are simultaneous.
- Intervals treat tasks as independent draws, but tasks that share a source, such as SWE-bench
  Verified tasks from the same repository, can be correlated. Intervals clustered at that level
  can be wider, so a supported ordering could become unsupported; `cluster_robust_mean` takes
  such clusters, and the preregistered E2 analysis does not use them.
- Coverage is validated by simulation at designs like these (for E3, on per-entry bounds only),
  not guaranteed elsewhere; each failing cell (in E0's first part, the small-sample
  paired-difference bootstrap) makes the library warn. The rank intervals' critical value treats
  each pairwise standard error as known, so when entries are truly tied their joint coverage can
  fall below the nominal level (`D-051`); the rank cells had scores far apart and do not test it.
- Known issue N2 ([docs/REVIEW_LOG.md](docs/REVIEW_LOG.md)): with the default `fixed-se` method,
  marginal rank intervals (`rank --marginal`, `simultaneous=False`) test an entry against another
  entry's critical value on the best-rank side. They back no reported number; the rank code is
  pinned analysis code, so the fix waits until E1's analysis is banked. The module docstring says
  that every pairwise interval holds at once with probability about the level; that statement
  was withdrawn from docs/REPORT.md and this README ([CORRECTIONS.md](CORRECTIONS.md)), and the
  docstring keeps it until that fix.
- The design and code were reviewed by adversarial reviewer agents
  ([docs/REVIEW_LOG.md](docs/REVIEW_LOG.md)), not yet by independent human statisticians.
- E1 has no results yet. Its tasks are procedurally generated mock tasks, so its results, once
  banked, will be results on those tasks, not on real-world work.

## Repository map

| Path | What it holds |
|---|---|
| [src/evalstats](src/evalstats) | the evalstats library and its command-line interface |
| [src/noisefloor](src/noisefloor) | the study code: E0 simulations, the E1 runner, mock tasks, and sandbox, and the E2 and E3 reanalysis |
| [prereg](prereg) | frozen preregistrations and the hash chain that orders them |
| [artifacts](artifacts) | banked results with provenance; `claims.json` registers every reported number |
| [data/snapshots](data/snapshots) | the pinned leaderboard snapshots |
| [docs](docs) | the technical report, leaderboard reports, figures, API reference, examples, and gate contracts ([index](docs/README.md)) |
| [tools](tools) | integrity and build scripts: claimcheck, freshness, citecheck, ship-check, and more ([index](tools/README.md)) |
| [tests](tests) | the test suite, with mutation cases for the integrity tools |
| [fixtures](fixtures) | the synthetic demo fixture |
| [outbound](outbound) | drafts for Raj to review and send; nothing is sent from here |
| [.claude](.claude) | the build agent's loop prompt and its reviewer and citation-checker subagents, which write `artifacts/review/latest.json` and `artifacts/citecheck.json` |
| [STATUS.md](STATUS.md#gates) | the live gate table, open items, and next actions |
| [DECISIONS.md](DECISIONS.md) | every assumption and interpretation, recorded before acting on it |
| [CORRECTIONS.md](CORRECTIONS.md) | a dated entry for every changed or withdrawn claim |
| [CLAUDE.md](CLAUDE.md) | the working rules for the agent that builds this repository |
| [budget.toml](budget.toml) | usage caps; the model client refuses calls over them, and `make budget` checks the usage ledger against them (`D-068` records an overrun) |
| [Makefile](Makefile) | every command: setup, tests, demo, verify, reproduce, ship-check |

[CONTRIBUTING.md](CONTRIBUTING.md) covers development, [SECURITY.md](SECURITY.md) the sandbox and
how to report a problem, and [CHANGELOG.md](CHANGELOG.md) the changes to the library.

## Responsible reporting

This project reports statistical resolution only. It does not assess any submission's
correctness, never speculates about why an entry scored as it did, and states for every ordering
whether it is or is not statistically supported. The data are used under their licenses
(Apache-2.0 and CC-BY-4.0; see [docs/DATA.md](docs/DATA.md)).

## Related work

Every reference below was opened and checked (title, authors, year, URL) and is recorded in
[artifacts/citecheck.json](artifacts/citecheck.json); [docs/REFERENCES.md](docs/REFERENCES.md)
lists them with their retrieval dates.

- [Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640) (Miller): treats eval questions as draws from a super-population and gives clustered standard errors, paired differences, and power analysis; evalstats makes this view the default and extends it to rank sets, partial identification, and variance partitions
- [How to Run Statistics over LLM Judges and Trust the Results: Calibrated Inference for Small-Sample AI Evaluation with evalstats](https://arxiv.org/abs/2609.35815) (Arawjo): guidance for statistics on LLM-judge scores and small-sample evaluations, with a different library that is also named evalstats and is on PyPI (calibrated confidence intervals, hypothesis tests, and judge-bias corrections by prediction-powered inference); the evalstats here installs from GitHub until its distribution name is settled (`D-058`)

<details>
<summary>More references: significance testing, power, benchmark noise, ranking, partial identification, pass@k, and the benchmarks</summary>

- [The Hitchhiker’s Guide to Testing Statistical Significance in Natural Language Processing](https://aclanthology.org/P18-1128/) (Dror and others): a protocol for choosing a significance test in NLP, and a survey finding significance testing often ignored or misused
- [With Little Power Comes Great Responsibility](https://aclanthology.org/2020.emnlp-main.745/) (Card and others): estimates the statistical power of typical NLP experiments and concludes that underpowered comparisons are common
- [Position: Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints](https://arxiv.org/abs/2503.01747) (Bowyer and others): argues that error bars from the central limit theorem are usually too small on small, specialized benchmarks
- [Signal and Noise: A Framework for Reducing Uncertainty in Language Model Evaluation](https://arxiv.org/abs/2508.13144) (Heineman and others): defines benchmark signal and noise, where noise is variability between training checkpoints rather than between runs
- [Quantifying Variance in Evaluation Benchmarks](https://arxiv.org/abs/2406.10229) (Madaan and others): measures variance across initialization seeds and monotonicity during training for benchmarks over many models
- [Measuring what Matters: Construct Validity in Large Language Model Benchmarks](https://arxiv.org/abs/2511.04703) (Bean and others): recommends power-justified sample sizes and uncertainty estimates for primary scores
- [Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference](https://arxiv.org/abs/2403.04132) (Chiang and others): ranks models from crowdsourced pairwise votes with Bradley-Terry coefficients, with confidence intervals on them and an approximate ranking from a simultaneous confidence set
- [Quantifying infrastructure noise in agentic coding evals](https://www.anthropic.com/research/infrastructure-noise) (Segato, Anthropic): ran Terminal-Bench 2.0 with Claude models under several container resource configurations
- [Clarifying limitations of time horizon](https://metr.org/notes/2026-01-22-time-horizon-limitations/) (Kwa, METR): wide intervals for time-horizon estimates and their sensitivity to modeling and human-baseline choices
- [Inference for Ranks with Applications to Mobility across Neighbourhoods and Academic Achievement across Countries](https://doi.org/10.1093/restud/rdad006) (Mogstad and others): simultaneous confidence sets for ranks, which the rank intervals of evalstats follow
- [Confidence Intervals for Partially Identified Parameters](https://doi.org/10.1111/j.1468-0262.2004.00555.x) (Imbens and Manski): the intervals that evalstats uses for bounded scores
- [tinyBenchmarks: evaluating LLMs with fewer examples](https://arxiv.org/abs/2402.14992) (Polo and others): picks small evaluation sets for static benchmarks by item response theory
- [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374) (Chen and others): an unbiased estimator of pass@k, the chance that at least one of k samples passes a problem's unit tests, from n samples per problem with n at least k (the paper credits the metric to earlier work by Kulal and others)
- [τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045) (Yao and others): proposes pass^k, a measure of reliability over repeated trials of the same task, with a benchmark of tool-using agents in simulated user conversations
- [Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces](https://arxiv.org/abs/2601.11868) and [SWE-bench](https://arxiv.org/abs/2310.06770), the papers behind the two boards reanalyzed here

</details>

## Citation and license

Cite with [CITATION.cff](CITATION.cff), giving the commit you used. Code under the
[MIT License](LICENSE), except the integrity tools adapted from raise-v1 under Apache-2.0
([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)); the evalstats package is MIT throughout.
Leaderboard data are under their own licenses ([docs/DATA.md](docs/DATA.md)).
