# Plan

Milestones mapped to the ship gates of docs/BUILD_BRIEF.md section 6, with risks, fallbacks that
depend on the environment, and usage estimates. Environment facts come from `make doctor`
(STATUS.md). Usage figures below are planning estimates, not results.

## Milestones

| # | Milestone | Gates | Tag |
|---|-----------|-------|-----|
| M0 | Bootstrap: brief, doctor, scaffold, make targets, ship-check, review tooling | (all wired) | |
| M1 | evalstats core: long-format schema, generic CSV/JSONL reader, paired bootstrap, cluster-robust SEs, analytic power and MDE, CLI `compare` and `power`; tests to 85% | G1, G2, G3 | |
| M2 | Offline demo on recorded, labeled fixtures (synthetic eval results plus a small recorded leaderboard sample) with golden output | G4 | v0.1 |
| M3 | Integrity tooling: prereg hash chain, claimcheck, freshness (ported from raise-v1 with attribution), citecheck validator, citation-checker run | G10, G11 (partial G13) | |
| M4 | E0: freeze the simulation grid in prereg, coverage simulations, statsmodels cross-checks, hypothesis suite, unsupported-cell warnings | G5 | |
| M5 | GLMM and variance partitioning; rank-confidence sets, Bradley-Terry, IRT, partial-identification bounds; orchestrator with planted-component recovery on 200+ seeded datasets | G6 | |
| M6 | Subjects and suite: local model runtime, Docker-free agentic suite, sandbox, client wrapper with caps and ledger; pilot on disjoint tasks to put each configuration at 0.2 to 0.8 success | (G7 prerequisite) | |
| M7 | E1 preregistration, then confirmatory runs over at least 3 days; Claude arm where the billing guard is clean | G7 | v0.5 |
| M8 | E2 reanalysis of at least 2 leaderboards with pinned snapshots; E3 policy-sensitivity bounds; confidence reports | G8 | |
| M9 | Wheel, 5 runnable examples, generated API reference; README per section 11; REPORT.md | G9, G13 | |
| M10 | Review, hygiene, final sequence (section 10.6) | G12, G14 | v1.0 |

Order on the critical path: M1, M2, M3 and M4 are fully local and unblock G1 to G5 and G10 to
G11 early. M6 starts as soon as M1 is stable because E1 needs calendar days (3 or more distinct
days) and the Claude arm is rate-capped per day.

## Risks and fallbacks

| Risk | Fallback |
|------|----------|
| Billing guard trips here (hosted session sets `ANTHROPIC_BASE_URL` and `CLAUDE_CODE_USE_CCR_V2`) so no Claude children can launch | Claude subject arm and headless review run only on a machine where `make doctor` shows the guard clean (Raj's laptop). Reviews use the `reviewer` subagent path. G7's 150 Claude runs are listed under Needs Raj until then. |
| No local model runtime (no Ollama, no GPU, 4 CPUs) | Install a CPU runtime (Ollama or llama.cpp) if the network policy allows; pick small pinned GGUF models (about 0.5B to 4B) so many runs fit in CPU time; record file hashes. If nothing installs, list it under Needs Raj. |
| No Docker daemon | Docker-free suite only; Terminal-Bench through Harbor is skipped and recorded in DECISIONS.md. Sandbox through Linux namespaces (`unshare`), with mount confinement to a temp workspace. |
| No R, so no lme4 | Try installing R and lme4; otherwise use an established Python GLMM backend, name it, and validate its intervals in E0. Variance-component intervals by parametric bootstrap, not Wald. |
| CPU time for E1 | Fractional factorial with blocking; power analysis under the caps sets the sample size; runs in the background with PID files and resumable caching. |
| Public per-task leaderboard data and licenses | Verify per-task availability and licenses before choosing boards; store only what licenses allow, hashes for the rest. |
| Usage limits on the shared plan | Stop launching at a usage-limit message, record the reset time, resume on the next heartbeat. |

## Usage estimates (planning only)

- Claude subject runs (E1 Claude arm): at least 150 multi-turn runs at no more than 30 per day
  (times `CAP_SHARE`), so at least 5 days of the arm; more if the preregistered power analysis asks.
- Claude single calls: pipeline labeling and extraction, well under the daily cap.
- Reviews: one per milestone, at most 6 per day.
- Local model runs: the bulk of E1 cells (several hundred to a few thousand short agent runs),
  bounded by CPU time rather than any cap.
- Cash: 0.

## E1 schedule and operations (this hosted session)

Order: freeze preregistrations 0004 (E1), 0005 (E0 part 2), and 0006 (G6) in one commit; run
G6 and E0 part 2 (synthetic, CPU only, Laplace bootstrap with task-jackknife refits at the
85-task E1 shape (D-034 item 1): about 8 core-minutes per dataset in a timing run at 80 tasks,
1,200 GLMM datasets (G6 200, E0 groups `e1` and `e1-het` 500 each), so a little over 40 hours on
4 workers, plus the cheap local-arm and non-GLMM cells). Both studies write all their rows before
either is banked; `python3 tools/runcheck.py e0g6-complete` must then print `COMPLETE: YES`
(completeness read from the raw rows, D-036 item 8); then bank both, run `python -m noisefloor.e0_validity` and `python
tools/validity_summary.py` (G10 checks the summaries), and commit their outputs
(the list of failing cells under `src/evalstats/data/`) before the local arm's first batch and
before Raj clones for the Claude slice; then the E1 local arm (both arms refuse to start before
the G6 and E0 part 2 artifacts are banked). Running G6 and E0 part 2 first lets a failing kind of
interval be replaced by a dated amendment with its own passing cells before any E1 data exist.
No commit changes `src/` or `uv.lock` from the start of G6 to the E1 analysis, except the one
`e0_validity` commit above, which lands after G6 and E0 part 2 have written all their rows (the
list of failing cells is outside the analysis-code pin): the studies refuse rows from a second
environment when a started cell or group resumes, at a relaunch preflight, and at banking (D-043
item 12), the arms stop on new run code, and the analysis runs only under the analysis code
G6 and E0 part 2 ran (D-033 item 10, D-034 item 8). The pinned files include `noisefloor.e1`
and `noisefloor.models`, so they stay unchanged through G7's recompute in the final ship-check;
a repair to one of them during an arm, which a resume accepts, also needs a frozen amendment of
0004 with a ```json analysis-code``` block before the analysis runs. Both arms check before they
start that the analysis code at HEAD is the code G6 and E0 part 2 recorded and that the list of
failing cells is rebuilt from the banked coverage (D-034 item 16). Raw rows are committed and pushed at
check-ins (while E1 runs, pushes wait for the gaps between blocks), because this container is
not persistent: only pushed rows survive a new one. Runs banked after the last push and lost with
a container are noted in the stop log (`python -m noisefloor.e1 note local --reason "..."`) and
run again under their planned run ids, a deviation. The llama-server build lives in
`~/.cache/noisefloor`, which a new container does not keep: a rebuilt server whose digest
differs from the frozen pin starts the local arm only under a frozen amendment of 0004 with a
```json llama-server``` block naming the new digest, a deviation (D-034 item 9). Nothing else runs on the CPU while E1 runs,
because its runs have wall-clock limits.

- The local arm runs as `python -m noisefloor.e1 local prereg/0004-e1-factorial.md`, detached
  (`setsid nohup`, PID file and log under `runs/e1/`), with a watcher. It is resumable: a
  restart banks completed runs from the work directories and starts unfinished ones again.
- The first batch starts within 15 minutes after 00:00 UTC (launched later, the runner waits).
  A batch of slot day k, block b starts only in block b of the arm's day k or later, so the arm
  takes at least four UTC days (8 slots of 9 to 10 hours at the dry run's rates, `e1-design`
  `duration_estimate`); slots that overrun move to the same block of the next day. The dry run
  had no violation-family runs (the slowest family in screening), so slots may run about 10.5
  to 12 hours, leaving gaps between blocks of about an hour or none (D-038): plan pushes for
  short gaps, and after day 1 re-forecast from the timestamps in `runs/e1/alive.txt` (counts
  and times only, never outcomes).
- Banked runs are committed after each check-in and pushed (after `make prepush`, which needs
  the CPU) at the next gap between blocks; pushes happen only while the arm waits between
  blocks. The same holds for tests,
  simulations, and anything else CPU-heavy in this session: CPU contention would lengthen runs
  and could turn some into timeouts, an effect outside the design.
- Check-ins keep the session awake while the arm runs; each one checks the process, the log,
  and the banked count, and relaunches the runner if it died. The log names banked and
  infra_error counts and infra_error end reasons only, never outcomes, and
  `artifacts/e1/local.jsonl` is read only by the runner until the arm ends.
- One runner at a time: each arm holds an exclusive lock (`artifacts/e1/.local.lock`,
  git-ignored); a second runner exits with code 4. Each batch runner holds a lock on its work
  directory, and no batch starts while any runner under the work root holds its lock, so a
  relaunch after a killed orchestrator waits for a live runner instead of running beside it.
  The sandboxed runner gets SIGKILL when the process that launched it dies (`unshare --fork`
  blocks SIGTERM, D-034 item 10), and a runner's model server stops when the runner dies.
- Stops (prereg 0004): a batch that fails as a whole (the model file fails its hash check, the
  server does not start or fails its health check after a run, three infra_error runs in a row,
  or the runner exits before every run is recorded) banks only the runs the failure did not
  touch; the others run again later under their planned run ids. The arm then stops, as it
  does when more than 5 percent (and at least 5) of the runs banked since its start or last
  resume are infra_error, and when a batch would start after day 7. Each stop is a line in
  `artifacts/e1/stops-local.jsonl` (reported as a deviation), and the runner exits with code 3
  until `python -m noisefloor.e1 resume local --note "<repair>"` records the repair. A batch
  that banks nothing because its calls were refused, or new run code (a commit under `src/`, a
  new lock, or another llama-server build, its binary or shared libraries), also stops the arm.
  While `src/`, `uv.lock`, or `pyproject.toml` has uncommitted changes (staged edits and
  untracked files included), the runner logs "commit first" at its next batch boundary and
  exits without a stop row; do not commit (that records a code change and needs a resume, a
  deviation): run `git restore --staged --worktree -- src uv.lock pyproject.toml`, list
  untracked files with `git clean -n -- src` and remove them, then relaunch (D-038;
  `tools/runcheck.py e1-relaunch` refuses a dirty tree). A defect found during the arm is recorded
  with `python -m noisefloor.e1 stop local --reason "..."` (it takes effect when the running
  batch ends) and resumes only with `--amendment` naming a frozen amendment of prereg 0004 that
  says how the affected runs are handled and names the stop's time in a ```json defect-resume```
  block. The day-7 stop does not resume.
- Operating rules (D-036). G6 and E0 part 2 are relaunched only through
  `tools/e0g6_driver.sh` (a preflight first; it stops at the first step that fails) and watched
  by `tools/wait_e0g6.sh`; banking starts only after `python3 tools/runcheck.py e0g6-complete`
  prints `COMPLETE: YES`. The local arm launches only if the fast ship-check at the banking
  commit prints G5 PASS and G6 PASS, and only after `python3 tools/runcheck.py e1-preflight`
  prints PASS. It is launched between 21:00 and 23:45 UTC, after every commit, with the launch
  command of "Banking day and launch night" below (`oom_score_adj` 0, D-043 item 2), and the
  arm's PID comes from `python3 tools/runcheck.py e1-alive`, never from `$!` (D-043 item 1).
  Then `bash tools/wait_e1.sh` runs as a harness-tracked background task,
  restarted first on every wake-up, with its two-hour limit kept off 23:45 to 00:30 UTC on
  launch night, and an hourly check-in fires into the session. Nothing in git changes until the
  first batch is banked. During batches a check-in only reads and commits; CPU-heavy work waits
  until `python3 tools/runcheck.py e1-gap --need <seconds>` prints `E1-GAP: OPEN`, and every
  shell command starts with `echo 19 > /proc/self/autogroup; echo 1000 >
  /proc/self/oom_score_adj`. After a restart or a stop the relaunch comes first: `python3
  tools/runcheck.py e1-relaunch --rotate`, a note for any `aborted.json` it lists, the same
  launch command, and `python -m noisefloor.e1 note local --reason "..."` for the interruption.
- The E1 analysis runs only after both arms have ended (prereg 0004), that is, after Raj's end
  point for the Claude slice is in this repository; the local arm alone yields no E1 result.

## Banking day and launch night (D-042, D-043)

Commands that import `noisefloor` run with `.venv/bin/python` (bare `python` here is the system
interpreter, without the package); the other tools run with `python3`. The fast ship-check and
`make prepush` run as background tasks with a one-hour limit, teed into `runs/`, and the waiters
with the longest limit. The stop hook is answered only with a commit staged by path, never with
`git config`, `--amend`, a rebase, or `git add -A` or `-u` (D-014), and never with a push the
rules below do not allow.

Until the driver ends, at each check-in (about every 2 hours): start `bash tools/wait_e0g6.sh`
if it is not running; `python3 tools/stage_rows.py --changed`, commit as Raj, `make prepush`,
push. The study runs in its worktree (D-046): there `git status --porcelain -- src uv.lock
pyproject.toml` prints nothing and `git rev-parse HEAD:src HEAD:uv.lock` prints the `src_tree`
and `uv_lock` of c1569b433f0f5a99 in `artifacts/e0/raw/environments.json`. This checkout's `src/`
may change outside the analysis-code pin (D-046 item 4, D-047 item 3); its `uv.lock` and pinned
files do not. At the first check-in after group e1-het's files appear,
its end is forecast from their stamps only.

When `tools/wait_e0g6.sh` reports that the driver has ended, steps 1 to 6 run in one turn that
ends only after the banking commit. From step 2 until the banking commit, no work package or other
merge lands in this checkout (D-047).

1. Delete this session's pending E0 fallback check-ins (one already queued is stale: no relaunch,
   no prepush, no new check-in); start `bash tools/wait_until.sh 21:05`; schedule check-ins at
   about 21:10 and 23:00 UTC that carry steps 7 to 14.
2. `python3 tools/runcheck.py e0g6-complete` prints `COMPLETE: YES`. After a step exit nothing is
   banked: the driver is relaunched once through `tools/e0g6_driver.sh` from a fresh shell (its
   preflight repairs a cut final line) with the E0 waiter, and a repeat at the same step goes
   under Blocked; a fix in code changes `src/` and needs a frozen amendment of 0005 or 0006 first.
3. Bank with these commands only, in this order: `.venv/bin/python -m noisefloor.recovery g6-bank
   prereg/0006-g6-recovery.md`; `.venv/bin/python -m noisefloor.e0_run bank
   prereg/0003-e0-coverage-grid-part1.md prereg/0005-e0-glmm-cells.md --only
   prereg/0005-e0-glmm-cells.md`; `.venv/bin/python -m noisefloor.e0_validity` (178 headline
   cells); `.venv/bin/python tools/validity_summary.py`, then its `--check` (after the final bank
   and `e0_validity`, and again after any re-bank). Then `git diff --quiet --
   artifacts/e0/coverage.json artifacts/e0/crosscheck.json artifacts/e0/raw/environments.json
   artifacts/g6/raw.jsonl artifacts/g6/environments.json` succeeds, and `git status --porcelain
   -- src` lists at most `src/evalstats/data/validity.json`.
4. Claims: definitions (no value or hash) in `artifacts/claims.json` for every number the new
   text gives: counts over `/cells` of `artifacts/e0/summary-0005.json` and `/components` of
   `artifacts/g6/summary.json` with `derive count` and `where` on the exact JSON values (`pass`,
   `headline`, `coverage` 1.0), single rows chosen by name with `where`, never by index, G6 bias
   counts from the `with_estimate` field of the component's row in `/components` of
   `artifacts/g6/summary.json`, which a derived check rebuilds (nothing re-derives
   `artifacts/g6/recovery.json` for G10; D-073 item 1), and shares of the 200 datasets with three
   decimals. Before regenerating, `python3 tools/freshness.py
   README.md docs/REPORT.md` reports only `report.e0.headline` and the new markers; `python3
   tools/freshness.py --regenerate` is the last write, and its change lines name only
   `report.e0.headline` (8 to 178) and the new claims.
5. Text for the outcome, from drafts written beforehand (every cell and component passes; only
   reported extras fail, D-043 item 4; a headline cell or a G6 component fails), replacing the
   "running" and "not banked" passages of README and REPORT: the state line with its date
   exemption, the abstract, the overview table, the method paragraph, the E0 part 1 sentence
   that counts headline cells (all 178, with a CORRECTIONS entry), a results subsection for E0
   part 2 and G6 that names every failing cell and component and gives each component's bias
   with its count and its share above zero (the tables `artifacts/g6/summary.txt` and
   `artifacts/e0/summary-0005.txt` can be shown as ```text from=...``` blocks, which claimcheck
   holds equal to the files), the over-coverage count, the rehearsals of D-042, the README's key
   results and status, and a reproducibility line with the commands of step 3. Synthetic data
   are labeled synthetic, failures are as prominent as passes, and REPORT stays within 8,000
   words. `make claimcheck` and `make freshness` pass.
6. The banking commit, as Raj, staged by path (`artifacts/e0/raw`, the new coverage, recovery,
   summary, and table files, `artifacts/headline_cells.json`, `src/evalstats/data/validity.json`,
   `artifacts/claims.json`, CORRECTIONS.md, and the edited documents), never `-a`, `-u`, or
   `-A`; `git status --porcelain --untracked-files=all` prints nothing after it.
7. `python3 tools/ship_check.py --fast 2>&1 | tee runs/e0g6/shipcheck-fast.txt`: its first line
   names HEAD, and `grep -E '^G(5|6) '` gives the verdicts (the pipeline's exit status does not).
   Then `python3 tools/runcheck.py e1-preflight --weights`.
8. A docs-only commit with the verdict (D-043 item 7): STATUS (the header, the G5 and G6 rows with
   the banking SHA and the tee file's lines, usage, next actions, and Needs Raj item 1: on a
   pass, start once this item also records that the local arm has started; on a fail, hold,
   naming every failing headline cell and component from the summaries, with D-036 item 1) and
   README's gate list; `make claimcheck` and `make freshness`; staged by path.
9. RELEASE-READY in either outcome (D-043 item 6), ending by about 23:30 UTC; afterwards, following
   a fetch, `git rev-parse HEAD origin/main origin/claude/gifted-darwin-k7q99b` prints one SHA
   three times and `git rev-list HEAD --not --remotes --count` prints 0. Then print
   `RELEASE-READY <sha>`.
10. If a headline cell or a G6 component fails: no launch (the 21:10 and 23:00 check-ins are
    deleted and `tools/wait_until.sh` stopped); Raj is asked not to start the slice; amendments
    (0003 for replacement cells, 0004 with an ```json analysis-code``` block, 0006 for a GLMM
    kind, once G6's gate and the summaries can read amended artifacts, D-041 item 4) are frozen
    before any confirmatory run (D-036 item 1).
11. Launch night, if both pass (never between 23:45 and 00:30 UTC): every package meant for the
    arm's run code (the sandbox, D-049) has merged before the launch commit (D-048 item 2);
    `python3 tools/runcheck.py e1-preflight` prints PASS; `ps -eo pid,ni,args` shows no study, arm, runner, server,
    ship-check, prepush, or test process; `free -m` and `df -h /` meet the preflight's floors.
12. (D-048, 2026-12-23: the arm launches from a frozen worktree at the launch commit, made with
    `git worktree add --detach ../nf-e1 <launch commit>` and `uv sync --locked --extra r` there;
    the commands of steps 11 to 14 then run in `/home/user/nf-e1` in place of
    `/home/user/noise-floor`, and rows are copied here at whole lines and staged with
    `tools/stage_rows.py`, which never parses an E1 record.) Between 21:00 and 21:45 or 22:30
    and 23:45 UTC, in one call without the nice and oom prefix:
    `cd /home/user/noise-floor && echo 0 > /proc/self/oom_score_adj && mkdir -p runs/e1 &&
    setsid nohup .venv/bin/python -m noisefloor.e1 local prereg/0004-e1-factorial.md >>
    runs/e1/log.txt 2>&1 < /dev/null &`. A few seconds later: `python3 tools/runcheck.py e1-alive
    > runs/e1/pid`; `tr '\0' '\n' < /proc/$(cat runs/e1/pid)/cmdline | head -3` prints
    `.venv/bin/python`, `-m`, `noisefloor.e1`; `cat /proc/$(cat runs/e1/pid)/oom_score_adj
    /proc/$(cat runs/e1/pid)/autogroup` shows 0 and nice 0; the log's last line is `e1 local
    arm: the first batch starts at 00:00 UTC, in N s`; `python3 tools/runcheck.py e1-gap` prints
    `E1-GAP: OPEN`. A traceback, or "commit first" before "banked 0 runs", means fixing the
    cause (for a dirty tree, D-038 item 3's restore, never a commit) and launching again.
13. Stop `tools/wait_until.sh`; start `bash tools/wait_e1.sh` (a second copy exits), and if it
    starts between 21:45 and 22:30, stop and restart it before 23:45; delete the 21:10 and 23:00
    check-ins; create the hourly E1 check-in, bound to this session, whose prompt carries the E1
    rules: the prefix on every command; `tools/wait_e1.sh` started only when none runs and never
    so that its limit falls between 23:45 and 00:30; `e1-gap` before anything CPU-heavy; no git
    change until `artifacts/e1/local.jsonl` is non-empty (checked by size); after that, `python3
    tools/stage_rows.py artifacts/e1/local.jsonl artifacts/usage/ledger.jsonl` (last byte only)
    and a commit, and a push only when `e1-gap --need <seconds>` prints OPEN and `make prepush`
    has passed; otherwise the stop hook's push is declined (its second stop passes).
14. From the launch until the first runs are banked, reads only (`e1-gap`, the log's last line,
    `free -m`, `df -h /`, `test -s artifacts/e1/local.jsonl`); no edit to a tracked file, and
    notes go under `runs/`. The first batch starts between 00:00 and 00:15 UTC (`e1-gap` reads
    BUSY, and `runs/e1/alive.txt` shows a server); if the arm died and cannot be relaunched by
    00:15, D-036 item 4 applies.

## Claude arm on Raj's machine (G7)

The Claude tiers of E1 run through headless Claude Code on a machine where the billing guard is
clean (D-004, D-019). This hosted session cannot run them by design. As prereg 0004 says, the
E1 analysis waits until both arms have ended, so the analysis (which also writes E3 on E1), the
post-E1 check, the report's E1 sections, and the final review all wait for this slice's end
point (D-036 item 2). Steps for Raj:

1. Start only once STATUS.md says G5 PASS and G6 PASS at the banking commit and the local arm
   has started: a confirmatory Claude run before a failing validation is resolved closes the
   preregistered route for replacing the failing method (D-036 item 1). Clone the branch
   `claude/gifted-darwin-k7q99b` (one clone only) at or after that commit, which commits the
   outputs of `python -m noisefloor.e0_validity` (STATUS.md names it by SHA), and check that `artifacts/g6/recovery.json` and
   `artifacts/e0/coverage-0005.json` exist. The slice needs
   macOS or Linux (on Windows, WSL). Then `make setup` and `make doctor`. Its `billing guard`
   row runs the client's own check and must read `clean`: no `ANTHROPIC_API_KEY`,
   `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_BASE_URL`, or `CLAUDE_CODE_USE_*` in the environment or in
   a settings file's `env` block, and no credential helper (`apiKeyHelper`,
   `awsCredentialExport`, `awsAuthRefresh`, `gcpAuthRefresh`) in a settings file. It reads the
   user's and this repository's settings files, the managed settings files and the
   `managed-settings.d` drop-ins beside them, and, when `$CLAUDE_CONFIG_DIR` is set, the settings
   files there. Its `model routing` row must read `clean` too: it lists any other `ANTHROPIC_*`
   name in the environment or in those `env` blocks, which could remap the model aliases. As an
   extra check, `env | grep '^ANTHROPIC_'` should print nothing. The `claude` CLI must be
   logged in to the Max plan (check with `/status` inside `claude`). Turn off paid extra usage
   in the plan settings, and turn off auto-update for interactive use too
   (`DISABLE_AUTOUPDATER=1` in the shell profile or in the `env` block of
   `~/.claude/settings.json`) until the end point: each new CLI version stops the slice until a
   smoke run on it passes.
2. Smoke check (two exploratory runs, a confinement probe and then a pilot task, that count as two
   of that UTC day's `agent_run`s, so run it the day before the first slice day, or expect two runs
   fewer that day): `uv run python -m noisefloor.claude_arm smoke --tier claude-haiku`. The probe
   asks the child to copy a synthetic canary from a file outside its workspace, and the smoke
   prints `confinement probe: <verdict> (file-tool calls outside the workspace: <n>, refused:
   <m>)`, where the verdict is `confined`, `not confined`, or `untested`. It exits 0 only when its
   last line is `SMOKE: PASS`: the probe's verdict was `confined` (`confined: OK 'confined'`), and
   the pilot's child reported exactly the plan login (`login: OK 'none'`, with the quotes), only
   the file tools Read, Glob, Grep, Write, and Edit, no MCP servers, no memory files, and a model
   ID (a Haiku model) and CLI version. `SMOKE: CHECK <what>` exits 1: stop and report it.
   `not confined` means the canary reached the child or a file-tool call outside the workspace
   succeeded: stop and report it. `untested` means the child never tried the read (or not in a way
   the check could score): run the smoke again, and report it if it stays `untested`. A probe that
   is refused or fails (for example a login that is not the plan's, which the stream refuses)
   prints `SMOKE: NOT RUN (the confinement probe was refused or failed: ...)`, exits 1, and banks
   nothing; a pilot that does not finish prints `SMOKE: NOT RUN (refused or interrupted; see the
   log above)` and exits 1. The smoke writes `artifacts/pilot/claude-smoke.jsonl`, the record that
   the slice started after a pass.
3. Run the slice with `uv run python -m noisefloor.e1 claude prereg/0004-e1-factorial.md` from
   that clone once in every UTC day (a UTC-timed cron or launchd job works: the cap counts per
   UTC date, and a day without a call is lost). It is resumable. The runner refuses a plan,
   pins, or tasks that differ from the frozen ones, a missing SMOKE: PASS, and uncommitted
   changes under `src/` (if it says to commit first, do not: committing an accidental edit
   records a code change; run `git restore --staged --worktree -- src uv.lock pyproject.toml`,
   list untracked files with `git clean -n -- src`, remove them, and run the command again;
   for backups, stage the slice files by path, never `git add -A` or `git commit -a`). Do not merge
   or pull the session branch into the slice clone before the end point: this session pushes
   rows to it, a merged change under `src/` stops the slice until a resume accepts it as a
   deviation, and a change to a pinned file (for example `src/noisefloor/e1.py`) makes every
   later call refuse, the one that records the end included. Push mid-slice backups to a
   separate branch (for example `claude-slice`), which this session neither merges nor reads
   before the end. Daily caps are the budget.toml caps times the smaller of budget.toml's
   `cap_share` (0.2) and `CAP_SHARE`: at most 6 runs a day (about 30 days for 180 runs). (Note of
   2026-12-23, D-057: with the slice's end at 2026-12-26T04:21:42Z, no allowed cap reaches 150
   runs; only a dated amendment of 0004 that moves the end date can, a deviation.) A
   faster slice needs `cap_share` raised in budget.toml by Raj (Claude never raises a cap; at
   0.5 the cap is 15 runs a day); then commit budget.toml with the ledger and keep it at the
   highest value used, because `make budget` checks every past day against the current file.
   The turn cap per run is the smaller of the planned 8 steps and `claude_agent_max_turns`
   times that share (8 at 0.2, so a raise never changes it); a run whose cap would be below its
   planned steps is refused, so do not set `CAP_SHARE` below 0.2. Read each day's output: a
   `model calls refused (...)` line that names paid extra usage or an API-key login means do
   not run again until it is fixed, because the refusal stops only that day's call.
4. The slice ends when every planned run of the tiers still served is banked, or at
   2026-12-26T04:21:42Z (45 days after the freeze of 0004 at 2026-11-11T04:21:42Z), whichever
   comes first. If it has not finished by then, run the command once at or after that instant
   (on 2026-12-26 after 04:21:42 UTC, not earlier that day): it records the end point whatever
   stop is open and prints `e1 Claude slice: ended (45 days after the freeze, stopped or not)`.
   Check that the last row of `artifacts/e1/stops-claude.jsonl` has kind `end_point`. An early
   end is `uv run python -m noisefloor.e1 end claude --reason "..."`, a deviation. Run the
   smoke check on the version the slice will use: a first run on a version no smoke run passed
   on, or a later new version, stops the slice until a smoke run on it prints SMOKE: PASS and
   `uv run python -m noisefloor.e1 resume claude --note "<version change>"` accepts it as a
   deviation. If a tier is served by a model ID other than its first run's, that tier starts no
   further run and the others go on (early in the slice that can leave fewer than the 150
   Claude-tier runs G7 needs). A Claude Code child that did not start clean, three infra_error
   runs in a row (in banking order, also across a pair), or an infra_error share over the
   limit stop the slice for repair. Exit code 3 means a stop is open or the slice has ended:
   read the last row of `artifacts/e1/stops-claude.jsonl` (`end_point` means done); the resume
   command is printed on the next call. Stops, resumes, and ends of the slice are recorded only
   on this machine (the commands refuse where the billing guard is not clean).
5. After the end point, commit `artifacts/e1/claude.jsonl`, `artifacts/e1/stops-claude.jsonl`,
   `artifacts/usage/ledger-claude.jsonl` (tokens and `plan_equivalent_usd`, an API-price
   estimate, never cash), and `artifacts/pilot/claude-smoke.jsonl`, plus budget.toml if
   `cap_share` was raised. These files are written only on Raj's machine, so they merge with
   this session's work without conflicts: fetch, merge the session branch, push, and tell this
   session. The E1 analysis and everything after it start then.
