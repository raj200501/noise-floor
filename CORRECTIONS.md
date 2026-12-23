# Corrections

Dated entries for every changed or withdrawn claim, newest first.

## 2026-12-23

- Changed (a second check of the D-069 fixes, D-070): src/evalstats/gate.py's module docstring
  and docs/api/evalstats.md said that with no true difference a candidate shows non-inferiority
  with probability about `power` when the margin equals the gate's own `mde`. That `mde` uses the
  normal approximation, so with few tasks the rate is lower; it is about `power` at the paired t
  test's MDE (`evalstats.mde_t`, or `evalstats power --exact`), as README.md says since the D-069
  entry below. Both now say so. No banked number changed.
- Changed (D-070): under `--policy exclude`, `evalstats rank` left the tasks on which the policy
  left out every run out of its dropped-task count, and its error for too few tasks said "need
  at least 2 tasks attempted by every model" though the models had attempted them. The summary
  line now adds those tasks ("N more: --policy exclude left out every run on them"), and the
  error says "need at least 2 tasks on which every model has a scored run". The rank module's
  docstring, in the analysis-code pin, still says "attempted". No banked number changed.
- Corrected (D-070): the D-069 entry below says that a command that narrows the rows labels
  synthetic data by the rows it analyzes. It labels by the rows its model and `--policy` options
  keep, which include the rows it analyzes, so a synthetic row it keeps but leaves out of the
  analysis (in `compare`, a task only one of the two models ran) also sets the label. The
  CHANGELOG.md line holds as written: a command labels its output when a row it analyzes is
  synthetic.
- Corrected (N40, entry added under D-070): until 1b925a9, README.md and docs/examples/ci-gate.yml
  said that with a margin smaller than the MDE "most candidates that change nothing fail", which
  overstated how often they fail just below the MDE. 1b925a9 replaced it with how often such a
  candidate fails at the MDE and that it fails more often below it (narrowed again in the D-069
  entry below). That change had no entry here.
- Corrected (N41, entry added under D-070): until 1b925a9, README.md said that CORRECTIONS.md
  withdraws the rank module docstring's statement that the simultaneous intervals hold at once
  with probability about the level. The withdrawal is of that statement in docs/REPORT.md and
  the README; the pinned docstring keeps it until the fix. 1b925a9 changed the README to say so,
  without an entry here.
- Corrected (a check of the fixes for the 87ced15 review, D-069): after the B7 entry below,
  docs/REPORT.md's Method section still said that `cluster_t` gives a difference on the tasks both
  entries attempted; it now says the tasks where both entries have a scored run, as the entry
  below says of the pairs. No number changed.
- Corrected (D-069): README.md's license line said all code is under the MIT License until
  c41fca8, which added that the integrity tools adapted from raise-v1 are under Apache-2.0, as
  THIRD_PARTY_NOTICES.md already said. That change had no entry here.
- Changed (D-069): README.md and docs/examples/ci-gate.yml said that at a margin no smaller than
  the MDE, a candidate that changes nothing fails as often as the power analysis would miss an
  effect of the margin's size. That holds for the paired t test's MDE (`evalstats power --exact`);
  at the default normal-approximation MDE it fails more often when the tasks are few. Both now say
  "about" and name the t test's MDE. CHANGELOG.md said that every command labels synthetic input
  when a `synthetic` column marks any row; a command that narrows the rows (`--model`, `--a` and
  `--b`, or `--policy exclude`) labels by the rows it analyzes, and the line now says so. `evalstats
  rank` said that a dropped task was not attempted by every model; under `--policy exclude` a task
  also drops when a model's only runs on it are excluded, and the message now says that some model
  has no scored run on it. No banked number changed.
- Corrected (B7 and N38, release review of 87ced15): README.md and docs/REPORT.md said that the
  SWE-bench Verified rank intervals use the tasks every entry attempted, and docs/REPORT.md, both
  leaderboard reports, and the gap figures' descriptions said that each pair's interval is paired
  on the tasks both entries attempted. Every entry attempted every task. Under Epoch's rule
  (`prereg/0002`) an errored sample leaves the denominator, so a task on which an entry has only
  errored samples drops out of the rank intervals' task set and out of each pair that includes
  that entry. The documents now say the tasks where every entry, or both entries, have a scored
  run (README.md and docs/REPORT.md changed the rank wording in c41fca8, before this entry). No
  task count or banked number changed.
- Corrected (D-065, first-visit audit): README.md and docs/examples/ci-gate.yml said that the
  gate counts a baseline task with no rows for a candidate as a failure, "so a crash cannot pass
  as a tie". That held for whole tasks only: a crashed run that left no row inside a task the
  candidate has was not counted, so dropping a candidate's failing runs raised its score. The
  gate now counts each run a candidate is short of the baseline's run count as missing, under
  the same `--missing` policy, and the documents say so. ci-gate.yml's suggested `--margin 0.02`
  is replaced by advice to pick a margin no smaller than the design's MDE. No banked number
  changed.
- Corrected (first-visit audit): README.md, docs/evalstats.md, CONTRIBUTING.md, CHANGELOG.md,
  docs/REPORT.md, an example, and the API reference called the PyPI project named evalstats
  unrelated; it is a different project that also concerns comparing AI models, and the documents now
  say only that the PyPI project of that name is a different one. docs/REPORT.md's abstract now says
  that the rank cells do not test the rank critical value, as its validity section does, and
  README.md adds the tie caveat that docs/evalstats.md and the leaderboard reports state. No banked
  number changed.
- Withdrawn (D-051, STATS-1, STATS-2): docs/REPORT.md said that at the E0 part 1 designs the
  rank intervals are conservative (they "over-covered"), so the reported rank widths are likely
  wider than an exact-coverage method would give. The rank cells used spread-out true scores, at
  which a rank interval misses only through a sign error, so they check rank coverage there but
  do not test the critical value, and no preregistered cell checks the joint coverage of the
  pairwise intervals. docs/REPORT.md's method section also said that the intervals
  `d_jk +/- c * se_jk` hold at once with about the nominal probability. Because c reuses each
  pair's original standard error, it leaves out their sampling error, and the audit's
  exploratory simulations, which are not banked, found joint coverage below nominal, for
  instance when entries tie; the section now says only that the intervals are built to hold at
  once and that c leaves out the standard errors' sampling error. An exploratory studentized
  method and a calibration script now exist, and the calibration is not banked yet. E2's rank
  results stay as preregistered, and no banked number changed.
- Withdrawn (D-057, DOCS-01): README.md said that reaching G7's Claude-tier run count needs Raj
  to raise the slice's usage cap or move its end date, and docs/REPORT.md gave the slice's
  planned size as the G7 floor with a margin without saying it cannot be reached in time. No cap
  the brief allows reaches 150 Claude-tier runs before the slice's preregistered end; only a
  dated amendment of prereg/0004 that moves the end date can, reported as a deviation, and
  otherwise G7 is reported as failing. No banked number changed.
- Corrected (N26): docs/REPORT.md said that Chen et al. introduce pass@k; the paper gives an
  unbiased estimator of pass@k and credits the metric to Kulal et al., and REPORT now says so, as
  README.md does. docs/REPORT.md said that, when a cross-check backend is missing, `make verify`
  passes that step; since 9d22095 its last line names the skip instead of a bare pass, and REPORT
  says so. No banked number changed.
- Changed (D-051, STATS-1, STATS-2, D-052, REPRO-3, ENG-01): README.md said that rank
  intervals come from a task bootstrap of the largest studentized deviation over all pairwise
  gaps, so they hold for every entry at once; it now says that each gap is divided by its
  standard error in the original sample and that the intervals are built to hold at once, and
  its safeguards add that the E0 rank cells check rank coverage but not the critical value.
  README.md said that `make reproduce` rebuilds every E2 and E3 result; it now says that
  reproduce re-derives each board's E2 results with their E3 bounds, does not rerun the E0
  coverage simulations or E1, and names the configuration where byte equality was checked.
  README.md offered the glmm extra or R with lme4 as interchangeable GLMM backends; it now says
  that the statsmodels fallback gives approximate variational-Bayes intervals with no coverage
  check, which can be far narrower than lme4's profile intervals. README.md's headline on
  SWE-bench Verified now says that the leader's margin is a per-pair reading. No banked number
  changed.
- Corrected (D-010, D-019, D-049, D-059 item 4): SECURITY.md said that agents run in Docker with
  `--network none` when available, otherwise in an OS sandbox that blocks network access and
  confines writes to the workspace. There is no Docker path (D-010), and Claude Code subject runs
  are host processes with network access in a disposable workspace (D-019). Before D-049 the OS
  sandbox did not confine writes as stated: the sandboxed command kept its namespace
  capabilities, so it could remount the read-only binds, and it could signal host processes.
  `noisefloor/sandbox.py` now drops every capability, runs the command in its own PID and IPC
  namespaces, and makes the binds read-only recursively, and SECURITY.md describes what the
  sandbox does and does not confine. No banked number changed.
- Corrected (D-019, D-050, D-059 item 3): docs/REPORT.md's safeguards paragraph said that Claude
  Code children get only their file tools, confined to a disposable workspace, and that a single
  client refuses any billed login, and its ethics section said that Claude Code's file tools are
  confined to a disposable workspace. Nothing in the code checked that confinement before the
  smoke run's canary (D-050), and "refuses any billed login" named an outcome, not the checks the
  client makes. Both sections now say that Claude Code subject runs are host processes in a
  disposable workspace and that the smoke run's canary checks whether their file tools stay
  inside it. The safeguards paragraph adds that the runs are launched with `--restricted` and
  only the file tools, and that the client refuses to launch Claude children while a
  billing-guard name is set in the environment or in a settings `env` block, or while a
  credential helper is configured, and stops any child whose init event does not report
  `apiKeySource` `none`. No banked number changed.
- Corrected (DOCS-04): artifacts/README.md said that banked results carry provenance including a
  git SHA, config hash, environment, and exact command lines. The E2, E3, and E0 part 1 files
  record no git SHA, code hash, or environment, and the file now says what each kind of artifact
  records.
- Changed (D-052, REPRO-1, REPRO-3, REPRO-5): docs/REPORT.md's reproducibility section said that
  the listed checks run on a fresh clone, that `make reproduce` requires byte-identical JSON,
  redraws the figures, and checks the noise-floor file, and that
  `python -m noisefloor.e0_crosscheck` reruns the cross-checks and
  `python -m noisefloor.method_pilots` recomputes the pilot summary. It now says that reproduce
  re-derives each board's E2 results with their E3 bounds and checks the figures, reports,
  summary files, and reference list without rewriting them; that it does not rerun the E0
  coverage simulations or E1; that byte-identical results were checked on x86 Linux with NumPy's
  bundled OpenBLAS on more than one thread, while with one BLAS thread the last digits of one
  SWE-bench Verified critical value differ and no reported number changes; that
  `make crosscheck` and `python -m noisefloor.method_pilots --check` compare with the banked
  files without writing, and that `make crosscheck` prints SKIPPED and exits successfully,
  running no check, where statsmodels, R with lme4, or rpy2 is missing; and that
  `make prereg-verify` and `make secrets-scan`, and so `make verify`, need a git clone with full
  history, while the other checks also work from a source archive. No banked number changed.

## 2026-11-25

- Changed (D-045 item 8): docs/REPORT.md's limitations said that the `evalstats report`
  subcommand is not implemented. It is now implemented (`evalstats.confidence_report`), and
  every CLI command reads Inspect AI logs and Harbor jobs with `--from`; the leaderboard
  confidence reports still come from `python -m noisefloor.reanalysis report`. No banked
  number and no reading changed.

## 2026-11-11

- Changed (D-035): the Imbens and Manski interval of a model's success rate under the policy
  bounds (E3, `evalstats.policy_bounds`) is now cut to [0, 1], the range of a success rate. On
  Terminal-Bench 2.0 the leading entry's upper end changed from 1.001 to 1.000
  (`artifacts/e2/tb2/results.json`, `artifacts/e3/bounds.json`,
  `docs/leaderboards/tb2.md`); no other banked number and no reading changed. Cutting an interval
  to the parameter space never lowers its coverage. Found by the pre-release review.

## 2026-11-04

- Withdrawn (D-033 item 1): D-032 item 2 said the local E1 design was the largest that fits the
  7-day window at the dry run's wall times. That was wrong: at those rates the runs needed about
  a day. The preregistered power analysis now sets the local sample.
- Changed (D-034 item 1): D-033 item 1 said the sizing rule gives 16 tasks per family. That
  holds only for normal test statistics; with the t statistics of the tests E1 runs, the rule
  gives 17 tasks per family (85 tasks), which the design now uses.
- Corrected (D-034 item 10): commit f4a1046 and D-033 item 13 said the sandboxed runner dies with
  the process that launched it and that a relaunch never runs beside a live runner of the same
  arm. Neither held: `unshare --fork` blocked the parent-death SIGTERM, and the relaunch check
  looked only at the planned batch being started. The sandbox now uses SIGKILL, and no batch
  starts beside any live runner.
- Corrected (D-034 item 9): D-033 item 11 said the frozen llama-server pin is its binary's
  SHA-256. The code pins and checks the digest of the binary and the shared libraries beside it.
