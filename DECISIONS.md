# Decisions

Assumptions, substitutions, and interpretations, each recorded before acting on it.

## D-001 2026-10-23 Packaging
One `pyproject.toml` builds the `evalstats` distribution, whose wheel contains only
`src/evalstats`. The study package `src/noisefloor` sits beside it and is importable in the dev
environment through hatchling `dev-mode-dirs = ["src"]` in the editable install, but it is not
shipped in the wheel. Reason: the brief asks for `src/evalstats/` and `src/noisefloor/` and for a
pip-installable evalstats wheel (G9); this gives both without a second project file.

## D-002 2026-10-23 Python versions
Dev environment pinned to 3.12 (`.python-version`); CI runs 3.11 and 3.12 (G3); stdlib-only tools
(`tools/*.py`) need Python 3.11+ for `tomllib` and run through `uv run --no-project`.

## D-003 2026-10-23 Pushing from this cloud session (superseded by D-007)
Before the goal message arrived, `ALLOW_PUSH` was unset and pushes to the session branch were
justified by the session's own branch instruction. D-007 records Raj's explicit launch setting,
which replaces this interpretation.

## D-004 2026-10-23 Billing guard in the hosted environment
`make doctor` finds `ANTHROPIC_BASE_URL` and `CLAUDE_CODE_USE_CCR_V2` set by the hosting
environment, so the Claude backend is unusable here by the section 8 rule. No Claude child is
launched from this environment. `make review` uses the `reviewer` subagent path. The Claude
subject arm of E1 must run where the guard is clean.

## D-005 2026-10-23 Ship-check interpretations
Recorded in docs/GATES.md. In short: G1 core modules are all of both packages minus omissions
that have recorded-fixture contract tests, and line coverage is covered lines over statements;
G4 isolates the network with a network namespace when the OS allows it and says `env-only`
otherwise; G5 uses the observed coverage in the Monte Carlo standard error; G11 needs at least
one preregistration (no vacuous pass); G13 requires every external URL in README.md and
docs/REPORT.md, other than this repository, to be verified in `artifacts/citecheck.json`; G14
compares caps with the toml block in section 8 of the brief (`disk_floor_gb` may only rise). In
fast mode G3 infers `make ci` from its components and G7, G8, G13 skip recomputation; fast output
never counts.

## D-006 2026-10-23 Sandbox (pending)
No Docker daemon and no bubblewrap here; `unshare -rn` (user and network namespaces) works.
Network isolation is available; write confinement to a temporary workspace will be built with
mount namespaces before any subject agent or third-party code runs. Until a sandbox meeting
section 8 is verified, only this project's own generated tasks run.

## D-007 2026-10-23 Raj's launch settings for this web session
The `/goal` message sets, for this Claude Code on the web session, `ALLOW_PUSH=1` and
`CAP_SHARE=0.2` (five projects share one Max plan); the environment variables themselves are not
present in the container, so they are treated as set:
- Push every commit to the session's working branch `claude/gifted-darwin-k7q99b` on `origin`.
  Never force-push, never push tags, never change repository settings or visibility.
- `cap_share = 0.2` is recorded in budget.toml, so it does not depend on the shell. The effective
  share is the smaller of `cap_share` and the `CAP_SHARE` environment variable. Every `claude_*`
  cap is multiplied by it and rounded down: agent runs 6 per day, 8 turns per run (or per subtask
  message in resumed sessions), single calls 60 per day, review runs 1 per day. Applied literally
  to `claude_agent_max_turns` too; the E1 Claude arm will be designed within 8 turns per message.
- Reviews by the `reviewer` subagent count against `claude_review_runs_per_day` like headless
  reviews, so at most one `make review` per day.

## D-008 2026-10-23 R and lme4 in this container
`apt-get install r-base-core r-base-dev r-cran-lme4` works here (Ubuntu 24.04 archive). It is not
persistent: a new container needs it again, and Raj's environment setup script can add it. The
library keeps a named Python fallback so it works without R; `make doctor` reports which is
present, and every GLMM artifact records the backend that produced it.

## D-009 2026-10-23 GLMM backends and variance-component intervals
- Primary backend: lme4 (`glmer`, Laplace approximation, bobyqa) through rpy2. rpy2 is pinned to
  `>=3.5.17,<3.6` as the optional extra `r`, because rpy2 3.6 needs R 4.5 and this container has
  R 4.3; `make setup` adds the extra when `Rscript` is on the PATH.
- Fallback when R is absent: statsmodels `BinomialBayesMixedGLM` (variational Bayes, extra
  `glmm`). Its intervals are approximate posterior intervals and are labeled `vb_posterior`;
  they are never used for a headline interval unless E0 shows they cover.
- Variance partition on the latent logit scale (Nakagawa and Schielzeth style): random-effect
  variances, the variance of each fixed factor's contribution to the linear predictor over the
  observed design, and the logistic residual variance pi^2/3.
- Intervals: profile likelihood from lme4 (`confint(method = "profile")`) for random-effect SDs
  and fixed coefficients, mapped to variances. For a two-level fixed factor the contribution is
  `p(1 - p) beta^2`, a monotone function of |beta|, so its interval is the image of the profile
  interval for beta. Factors with more levels get no interval from this path (reported as such),
  and the E1 design uses two-level factors. No Wald intervals for variance components.

## D-010 2026-10-23 Docker-free agentic suite for E1 (nf-tools)
No Docker daemon here, so the Terminal-Bench 2.0 arm through Harbor is skipped (recorded before
any data). The Docker-free suite is `nf-tools`, procedurally generated tool-use tasks over a mock
in-memory file system with mock tools (list, read, write, search, calculator, submit) and
deterministic graders. Reasons: it runs anywhere with no network, no code execution, and no
third-party task code; tasks are generated fresh from seeds, so no training-data contamination;
difficulty has explicit knobs, so the pilot can place every model configuration between 0.2
and 0.8 mean success (section 4); and grading is exact. Cost: less realistic than terminal
tasks; the report says so. Pilot and confirmatory tasks come from disjoint seed ranges fixed in
the preregistration.

## D-011 2026-10-23 Local subjects and harness factor
Local open-weight models (GGUF, 4-bit, pinned by repository revision and file SHA-256) are
served by llama-cpp-python's OpenAI-compatible server (CPU build). Both local harnesses talk to
the same server, so the harness factor changes only the scaffold: minimal-agent (this project's
scaffold, JSON tool calls) versus Inspect's basic agent (inspect_ai, OpenAI-compatible provider).
The Claude Code native harness cell is empty for local models and the Claude arm cannot run here
(D-004); the design stays valid with those cells empty, and any contrast that is not crossed is
labeled scaffold-confounded.

## D-012 2026-10-23 Sandbox for subject runs
Each run batch executes in a child process inside new user, network, and mount namespaces
(`unshare`): no external network (only loopback, for the local model server started inside the
same namespace), the repository mounted read-only, writes only to a temporary workspace, and an
environment with tokens, API keys, `SSH_AUTH_SOCK`, and cloud credentials removed, plus
`GIT_CONFIG_NOSYSTEM=1` and `GIT_CONFIG_GLOBAL=/dev/null`. nf-tools runs no model-generated code
(its tools are in-process mocks), so the sandbox mainly confines third-party harness code
(inspect_ai) and the model server. The sandbox is verified by tests before any data is collected.

## D-013 2026-10-23 Integrity tools (ported from raise-v1-public, Apache-2.0)
`tools/prereg.py`, `tools/claimcheck.py`, `tools/freshness.py` are adapted from raise-v1-public at
commit 9330c9d (git clone; see THIRD_PARTY_NOTICES.md). Interpretations, all stricter than the
brief's minimum:
- claimcheck checks untagged, `text`, and `console` code fences and digit-only inline code (only
  fences tagged with a programming or config language are skipped); result numbers must carry a
  `<!-- claim:<id> -->` marker resolving to `artifacts/claims.json` (artifact path, SHA-256, JSON
  pointer, optional derivation and format). Exemptions in docs/claims_exempt.toml are exact strings
  in context, scoped to named documents, each with a category from the brief's non-result list
  and a reason; an unused exemption fails.
- Preregistration numbers equal their chain position; amendments need `amends: NNNN` and `date:`
  front matter. A commit touches a file only if it differs from every parent. Both the prereg file
  and its chain entry must strictly predate every commit that introduced a confirmatory artifact;
  `"confirmatory": true` without a prereg fails. The brief and its hash file must each have exactly
  one committed version. prereg-verify needs full history (it fails on shallow clones).
- freshness re-derives every registered claim, used or not.
- Limits recorded in docs/INTEGRITY.md: numbers in words, in SVG figures, in HTML attributes, or in
  language-tagged code are not seen by claimcheck; results are kept out of those places.

## D-014 2026-10-23 Commit authorship (Raj's instruction)
Every commit from here on is authored as Raj Kashikar
<65059626+raj200501@users.noreply.github.com> (repo-local git config; `--author` if the
environment sets GIT_AUTHOR_*), keeping the Co-Authored-By and session trailers. Existing
commits are not rewritten.

## D-015 2026-10-23 GitHub Actions budget (Raj's instruction)
ci.yml runs only on pushes to main, pull requests into main, and workflow_dispatch (never on
claude/ branches or a schedule), with a cancel-in-progress concurrency group and
timeout-minutes 10; jobs stay lean (setup, make ci). No other workflows. `make ci` must pass
locally on a fresh clone before every push. (The stop-now commit that introduced this was pushed
without running make ci, on Raj's instruction.)

## D-016 2026-11-04 E1 pilot (exploratory)
The pilot (noisefloor.pilot, plan p1) crosses the four candidate local models, both local
harnesses (minimal-agent, Inspect basic agent), the five nf-tools families, and difficulties
1 to 5, one task seed each, at temperature 0, a 300 s wall-clock limit, 15 steps, 4 threads,
concurrency 1 (200 runs). Its task seeds come from 900000 to 900999; the confirmatory E1 seed
range will be disjoint and fixed in the E1 preregistration, and pilot data is never pooled with
confirmatory data. Pilot records go to artifacts/pilot/p1.jsonl with phase "pilot" and are
reported as exploratory. Purpose: choose models and a difficulty mix so that every model
configuration's mean success lies in [0.2, 0.8], measure run times to set the timeout levels,
and estimate variance inputs for the E1 power analysis. Batches run as split plots (one server
configuration per batch), so the E1 analysis will include a batch random effect.

## D-017 2026-11-04 E0 grid in two parts; bootstrap interval types
- E0 is frozen in two parts: prereg 0003 (score, paired, CR1, rank, and bounded-score cells,
  including cells shaped like the two E2 boards) now, and a dated amendment of 0003 (the logit
  GLMM variance-component cells, shaped like the E1 design) once the pilot fixes that design and
  before E0 part 2 or any E1 data. `artifacts/e0/coverage.json` cites 0003 as `prereg` and the
  amendment(s) under `amendments`; ship-check G5 checks the union of the base grid and its
  amendments' grids, and that each of those files is committed strictly before the artifact.
- The G5 rule allows 500 replicates "for bootstrap or GLMM intervals". BCa and the rank
  intervals (task bootstrap of the maximum studentized deviation) are bootstrap intervals, so
  their interval types (`bca`, `bootstrap_max_t`) get the 500-replicate floor, like `bootstrap`
  and the GLMM profile type.

## D-018 2026-11-04 Pilot p1 stopped early; second-round candidates; context window
- Pilot p1 (D-016) was stopped after 24 banked runs, all on Qwen2.5-1.5B: 2 of them solved their
  task, most ended at the 15-step limit (for example calling `list_dir` on a file path again and
  again despite the `not a directory` observation), and one ended when the conversation exceeded
  the server's 8,192-token context. That puts Qwen2.5-1.5B well under the 0.2 floor of section 4,
  and the two smaller first-round candidates are unlikely to do better. The 24 runs stay in
  artifacts/pilot/p1.jsonl as exploratory data.
- Context: llama-server now gives every parallel slot 32,768 tokens (fifteen steps of
  observations and replies can exceed 8,192). Earlier pilot runs used 8,192.
- Second-round candidates (all permissive licenses, pinned by revision and file SHA-256):
  Qwen3-1.7B (Q8_0, the only official GGUF), Qwen3-4B (Q4_K_M), Granite 4.0 micro (3B, Q4_K_M),
  SmolLM3-3B (Q4_K_M, ggml-org build), and Phi-4-mini-instruct (3.8B, Q4_K_M, unsloth build;
  MIT). Qwen3's thinking mode is turned off through the chat template
  (`enable_thinking: false`), because thinking tokens on CPU would multiply run times; this is a
  fixed part of each model configuration, recorded in provenance.
- A screening plan (s2) runs each candidate on a small task set with both harnesses to measure
  success and run time; the E1 models and difficulty mix are chosen from it and the pilot, then
  preregistered. All screening data is exploratory.

## D-019 2026-11-04 E1 Claude arm (runs only where the billing guard is clean)
- Two harnesses for Claude tiers: Claude Code native (`claude_code`) and minimal-agent with one
  headless `claude -p --restricted --tools ""` call per step (`minimal`), so model is crossed
  with scaffold for at least one Claude tier.
- Claude Code native: the task's mock files are written into a disposable workspace (a mock path
  `/etc/x` becomes `./etc/x`), Claude Code works on them with its file tools only
  (`--tools Read,Glob,Grep,Write,Edit`, no Bash, no web tools), `--restricted
  --strict-mcp-config --permission-mode dontAsk --no-session-persistence`, and writes its answer
  to `ANSWER.txt`; grading reads that file and the final workspace files with the suite's
  grader. Turns are counted from the stream-json output and the child is stopped at the cap.
- Caps: each run is one `agent_run` ledger entry against `claude_agent_runs_per_day`; minimal-
  agent steps are logged as `agent_step` entries (guarded, not separately capped). With
  `cap_share = 0.2` the per-run turn cap is 8 (D-007), so the Claude arm's step budget (8)
  differs from the local arms' (15); contrasts across arms are labeled step-budget-confounded.
- The arm needs a machine where `make doctor` shows the billing guard clean and the `claude` CLI
  logged in to the Max plan; in this hosted session it is refused by design (D-004). The
  instructions for Raj go in docs/PLAN.md with the E1 preregistration.
- Implementation details (src/noisefloor/claude_arm.py, client.py), settled before any Claude run:
  - Turn cap: the CLI's `--max-turns` option (present but hidden from `--help` in 2.1.318) is
    passed, and the stream reader also counts distinct assistant messages and stops the child
    past the cap, as section 8 asks when no max-turns option can be relied on.
  - $0 checks while the child runs: the init event's `apiKeySource` must be `none` (the plan
    login; `/login managed key` or an API key would bill API credits), and a `rate_limit_event`
    with status `rejected` or with paid extra usage in use (`isUsingOverage`, `overageInUse`)
    stops the child at once and stops the plan (`UsageLimitError`, reset time kept in
    `refused.json`). Refused runs are not banked and run again later.
  - Clean child: `CLAUDE_CODE_DISABLE_CLAUDE_MDS=1` and `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1` keep
    Raj's CLAUDE.md files and auto memory out; parent-session markers and other services'
    credentials are removed; the init event's model, tools, MCP servers, and memory paths are
    recorded per run (`claude.clean`). `python -m noisefloor.claude_arm smoke` runs one pilot
    task and prints this check; Raj runs it once before the arm starts.
  - Where it runs: the Claude Code process needs the network to reach the model, so Claude
    batches run as a host process, not in the network-less namespace sandbox. The subject has no
    tool that runs code or reaches the network, and `--restricted` confines its file tools to a
    temporary workspace outside the repository; minimal-agent tools are in-process mock tools.
  - Answer: `ANSWER.txt` as it stands when the child ends; writing it counts as submitting.
  - Minimal-agent with Claude: each step is one stateless call with the conversation so far as
    one role-tagged prompt, because the CLI cannot replay earlier assistant turns. Temperature
    and seed cannot be set through the CLI; they stay in the run spec and the cache key only.

## D-020 2026-11-04 SWE-bench reader tie-breaks; screening s2 stopped for suite fixes
- `read_swebench` now breaks ties between lists of equal status by a fixed table order (a
  specific list, then `applied`, then `with_logs`, then `generated`; other ties by the order of
  `RUN_REPORT_LISTS` or `RESULTS_CATEGORIES`), not by the file's JSON key order, and treats only
  an absent or null list as empty. This changes only `status_reason`; no banked artifact uses
  this reader. Open limitations, kept as they are and listed in the adapter's tests: patch-apply
  failures and missing predictions in a run report map to `infra_error`, and swebench's own
  "ambiguous" tier other than timeouts maps to `ok`.
- An adversarial review of the nf-tools suite and both harnesses (before the E1 preregistration)
  found defects that would bias E1 statuses and grading (D-021). The s2 screening was stopped
  after 11 runs (banked in `artifacts/pilot/s2.jsonl`, exploratory) so that screening and E1 use
  one suite version; a new screening plan runs on the fixed suite.

## D-021 2026-11-04 nf-tools suite v2 and harness parity (before any E1 data)
An adversarial review (D-020) found defects that would bias E1. Fixed before the E1
preregistration; suite version 2 (new golden manifest hash). Pilot p1 and screening s2 ran on
version 1: exploratory, never pooled with version 2 data.
- Grading: answers go through one extraction rule in every harness (`extract_answer`): code
  fences, a one-field JSON object, wrapping quotes, curly quotes, backticks, or markdown emphasis,
  a leading `The answer is` or `Answer:`, a one-word label with `=` or `:` (`port = X`, `id=X`),
  a trailing note in parentheses, trailing `. , ; : !`, and for numbers a currency sign or a
  trailing unit word. No expected answer contains any of these, so extraction can only accept a
  correct value. The strict comparison is kept as `outcome_strict` for a sensitivity analysis.
- Instructions: config asks for "only the value, exactly as written in the file, not the key
  name"; derive adds "Do not write a header line".
- End reasons in both local harnesses: a wall-clock expiry during a model call is `wall_clock`
  (status `timeout`), a context overflow is the new `context_limit` (status `timeout`: a limit of
  the run, caused by the episode), and other server failures stay `backend_error`
  (`infra_error`). The proxy returns llama-server's context error to Inspect as OpenAI's
  `context_length_exceeded`. Regression tests run both harnesses on a scripted server.
- Inspect: only submit calls that Inspect accepted count. With `max_attempts=1`, a submit that
  fails Inspect's argument validation (for example a number) ends the sample with no answer
  (`stopped`, `submit_rejected`); minimal-agent accepts numbers. This is a property of the
  harness and stays part of the harness contrast.
- Shared counts: `tool_calls` are calls that reached the episode's tools, without `submit`;
  `rejected_calls` are actions a harness rejected before any tool ran (minimal-agent: parse
  errors and unknown tools; Inspect: validation errors).
- minimal-agent parser: an action that names a known tool wins over other JSON in the reply;
  arguments may sit under `args`, `arguments`, `parameters`, or `input`, as a JSON string, in
  the OpenAI function wrapper, or flat beside the tool name.
- Tools: `read_file` and `write_file` reject a path ending in `/`; path arguments lose
  surrounding whitespace, backticks, and quotes; error messages name the tool to use; `calc`
  limits nesting, not the length of a flat sum; `ToolEnv.call` never raises.
- pointer: `old:` lines go on every note (difficulty 3 to 5) and `previous code:` on every note
  that holds a code (difficulty 5), so no line type marks the chain or its end. A search for
  `next:` still lists every link; tracing the chain from that listing is legitimate and costs
  reasoning rather than tool calls.
- derive: each distractor table holds at least one new sku of the asked category that passes the
  threshold, so reading it by mistake changes the output; the archive copy and the `.bak` are
  drawn independently. Derive episodes are graded on the final file whatever the end reason; E1
  will report how many timeout rows have outcome 1.
- csv_sum difficulty 4 and 5 are unchanged: they fit the 15-call budget only with search-based
  discovery (the test oracle now runs under that budget), which the E1 preregistration states.

## D-022 2026-11-04 E1 decomposition method and design, from exploratory simulation pilots
All evidence here is exploratory (method pilots on seeds 990000-990359, synthetic data only;
never pooled with the confirmatory G6 or E0 seeds).
- Profile-likelihood intervals are not usable for E1: one E1-sized fit took 8 minutes and every
  interval failed. Intervals use the parametric bootstrap instead (allowed by the brief), with
  `nAGQ = 0` fits and refits: point estimates matched Laplace closely (model:task variance 0.204
  against 0.197 and 0.422 against 0.417 on the same data) at about a tenth of the time.
- No batch random effect in the primary decomposition (supersedes D-018's plan): its variance was
  estimated about 40 percent low and its intervals covered at most 0.75 (pilot 1). Batches are
  randomized over slots, so whole-plot factors stay in the model; a decomposition with a batch
  term is reported as an exploratory sensitivity analysis.
- Day and time-of-day block enter as fixed factors: with 3 days, or 2 blocks, a random-effect
  variance cannot be estimated with valid intervals (a likelihood-ratio interval for 6 groups
  covers about 0.906, and less for fewer).
- 16 runs per (model, task) cell (the full half fraction): with 8 binary runs per cell the
  model:task variance was estimated about 20 percent low and no bootstrap rule reached nominal
  coverage (pilot 3, 60 datasets: percentile 0.72, basic 0.77, log-basic 0.77, bias-corrected
  0.85); with 16 the point bias fell to about 5 percent (20-seed scans).
- The model-by-harness question is answered by per-model paired harness contrasts (task-clustered
  t intervals), not by an interaction term in the decomposition, whose variance split would
  depend on the contrast coding.
- The interval rule for each kind of component, and the MDE interval, are chosen from pilot 4
  (the candidate E1 shape) before the E1, E0 part 2, and G6 preregistrations freeze them.

## D-023 2026-11-04 Laplace bootstrap for E1, and how its interval rules are chosen
Supersedes the nAGQ = 0 choice and the "chosen from pilot 4" step of D-022. Evidence is
exploratory and banked in `artifacts/method_pilots/` (synthetic data, seeds from
`PILOT_SEEDS`, never pooled with G6 or E0); `python -m noisefloor.method_pilots` recomputes
`summary.json` from the raw rows.
- Why: in pilots 4 and 5 (nAGQ = 0, the candidate E1 shape) the contribution boxes of the
  two-level factors covered below nominal under every box rule, with harness lowest, and the
  empirical spread of each coefficient exceeded the spread its intervals implied
  (`pools.nagq0-e1-shape`: `components.<factor>.coverage` and `sd_ratio`). nAGQ = 0 fixed
  effects were attenuated against Laplace on the same simulated tables, which narrows a
  bootstrap built from them. The studentized box (pilot 5) did not help.
- Change: the original fit and every bootstrap replicate use the Laplace approximation
  (`nAGQ = 1`). Replicates are fresh `glmer` fits that skip the final derivative pass (lme4's
  `refit` was slower for Laplace); convergence diagnostics come from the original fit.
- Shares of the total get their own interval rule (`share_interval`), and G6 and E0 part 2
  score every component's share, the residual's included, like the components. Candidates:
  the four variance rules on replicate shares, and `plugin`, each component's own interval
  (under the rule chosen for its kind) mapped through `v / (v + rest)` with the rest of the
  total at its estimate, the residual share taking its percentile interval. Added before pilot
  6 was read because a planted share of exactly 0 (a null factor) can never sit inside a
  percentile, bias-corrected, or log-scale interval of positive replicate shares; under
  `plugin` a contribution box that reaches 0 gives a share interval that reaches 0. Shares are
  chosen after the random and fixed rules.
- Pilot 6 (exploratory, nAGQ = 1, seeds 990500 to 990599, the pilot 4 design) scores every
  rule. The rule for each kind of result is fixed here before its results are read: random
  variances (task, model:task), fixed-factor contributions (every fixed factor), shares (every
  share), and MDE rows (the three pilot designs) each get the rule with the highest minimum
  coverage over that kind's components in pilot 6; rules within 0.01 of that minimum are
  broken by the smaller median interval width, summed over the kind's components with each
  component's width divided by its median planted value (1 when that is 0)
  (`noisefloor.method_pilots.choose_rule`, written before pilot 6 was read). If the
  best minimum for a kind is below 0.90, that kind's intervals do not become headline
  intervals (the E1 preregistration then reports them as estimates with unvalidated intervals),
  and the failure is recorded here.
- Score intervals use `cluster_wilson` (Wilson at the design-effect sample size): in an
  exploratory check the task-clustered t interval under-covered at high success rates with 2
  runs per task, the Claude slice's shape. E0 part 2 adds score cells across success levels
  for both arms, and a paired cell with 1 run against 4 for the Claude-versus-local
  comparisons.

## D-024 2026-11-04 CPU priority on this machine: autogroups, and s3's timing caveat
- Finding: the kernel's scheduler autogroups are on (`/proc/sys/kernel/sched_autogroup_enabled`
  is 1), and every detached job (`setsid`) gets its own autogroup, inside which `nice` applies;
  between autogroups `nice` has no effect. So the exploratory method pilots (launched with
  `nice`), timing checks, and test runs competed with the screening runs at equal weight. At
  08:50 UTC llama-server held about half the CPU it needs while two pilot processes ran.
- Consequence: screening s3 (exploratory) ran under varying CPU contention from 07:11 UTC on,
  so its wall-clock times are upper bounds and some of its timeouts may come from contention;
  phi-4-mini's first batch ran under the heaviest load. s3 serves only to choose E1's models
  by success rate, and its records are banked as they are, with this caveat.
- Rule from now on: a CPU job that runs beside model runs sets its autogroup to the lowest
  priority (`echo 19 > /proc/<pid>/autogroup`) as soon as it starts; with that, llama-server
  got its three threads back at once. While the E1 local arm runs, nothing CPU-heavy runs at all
  (docs/PLAN.md), whatever its priority.

## D-025 2026-11-04 E1 local models from screening s3, and s3 stopped early
- Rule (s3 is exploratory, D-021 suite version 2): an E1 local model needs an s3 success rate
  from 0.2 to 0.8 (the brief's pilot target) and runs that can finish inside E1's shorter
  wall-clock limit of 150 s, so its s3 median wall time must be under 150 s. Numbers:
  `python -m noisefloor.pilot s3 --summary` on `artifacts/pilot/s3.jsonl` (with the D-024
  contention caveat).
- Chosen: qwen3-1.7b and qwen3-4b (Qwen3) and granite-4.0-micro (Granite 4.0): three
  configurations over two families, as the brief requires (section 5). Excluded: smollm3-3b
  (success below 0.2, most runs timed out) and phi-4-mini.
- phi-4-mini: s3 was stopped at 08:55 UTC after phi's first 4 runs, all failures at a limit
  (three at the 300 s wall clock, one at the step limit). Its llama-server generated about 5
  tokens per second even once the CPU was free (granite-4.0-micro about 11), so a 15-step
  episode cannot finish in 150 s and would add about a day of CPU to E1 for runs that mostly
  time out. Its 4 completed runs were banked by the normal salvage path (`salvaged: true`);
  the run in flight at the stop was discarded. The other 16 planned phi runs were not run.
- With 3 local models the local arm is 3 x 30 tasks x 16 runs = 1,440 runs; with the Claude
  slice's 180, E1 plans 1,620 runs (G7 needs at least 1,000, at least 150 on Claude tiers).

## D-026 2026-11-04 Each E0 grid banks its own coverage artifact; G5 reads the chain
- Problem (prereg review, before E0 part 2 is frozen): `e0_run bank` wrote every grid into
  `artifacts/e0/coverage.json`, whose first commit is the part 1 bank, so listing amendment 0005
  there could never satisfy "the preregistration predates the artifact" (G5 and prereg-verify).
  And G5 took the grids to check, and the headline cells, from that artifact's own fields, so an
  artifact that left 0005 out would have skipped the E1 cells entirely.
- Change: each grid gets its own artifact citing its own preregistration
  (`coverage.json` for 0003, `coverage-NNNN.json` for each amendment), so every amendment's data
  is first committed after it. G5 now finds the grids in `prereg/CHAIN.jsonl` (every frozen file
  with an e0-grid block) and the headline cells in the frozen texts (0003's list and each
  amendment's headline block), and requires every one of them. D-017's rule is unchanged.

## D-027 2026-11-04 E1 day and block per batch; the arm starts in block 1; simulator batches
From the prereg review, before freezing E1:
- Day and block enter the E1 analysis per batch: the UTC date and time-of-day block of the
  batch's start (`batch_started_at`), so all runs of a batch share them as the plan and the
  simulator assume (a run that starts after 12:00 or 24:00 in a batch begun before stays in the
  batch's block). A salvaged batch keeps the start it recorded when it began (`.started` in its
  workspace), not the salvage time.
- The local arm's first batch starts in block 1 (00:00 to 12:00 UTC) and day 1 is the date it
  starts; with day gating (D-025 follow-up in `eligible_batches`) each slot then runs on its
  planned day unless a slot overruns its 12-hour block.
- The recovery simulator now deals each (model, concurrency) group's batches over the six slots
  round robin from a random offset, as `noisefloor.e1.local_plan` does, instead of one global
  permutation. Method pilots 1 to 6 ran with the earlier assignment (exploratory; noted in
  `artifacts/method_pilots/manifest.json`).

## D-028 2026-11-04 Response to the E1 preregistration review (before freezing)
Five reviewers and their verifiers read the drafts of 0004 to 0006 (workflow run
wf_c2d326f8-d6b). Gate and bookkeeping fixes are D-026 and D-027 and the commits around them;
the method decisions, written before acting and before any pilot 6 coverage was read:
1. Fixed-factor contributions get task-jackknife intervals: each coefficient's interval is
   its estimate plus or minus the t quantile on T - 1 degrees of freedom times its delete-one-
   task jackknife standard error (T refits), at the Bonferroni level for a factor's k - 1
   coefficients, and the contribution's interval is its range over that box. Reason: the
   parametric bootstrap simulates from the main-effects model, so it omits task-by-factor
   variation in the effects (the harness and step-budget effects plausibly depend on the task,
   D-021), and would then make the fixed-factor intervals too narrow; a task jackknife resamples
   whole tasks and keeps that variation. Random-effect variances, their shares, and the MDE rows
   keep the parametric bootstrap (pilot 6, D-023). Exploratory pilot 7 checks the jackknife with
   and without planted task-by-factor variation before E0 part 2 validates it.
2. D-023's headline rule, tightened before pilot 6 is read (review: the 0.90 floor sat below
   G5's pass point): a kind becomes headline when, under its chosen rule, its coverage pooled
   over its components and datasets is at least 0.935 and every component's is at least 0.90.
   Otherwise its intervals are reported as unvalidated estimates, its cells stay in E0 part 2 as
   non-headline cells, and failing ones are listed as unsupported.
3. Sampling: the logistic residual pi^2/3 is the latent scale's fixed observation-level
   variance, not a measurement of run-to-run sampling, and E1's half fraction repeats no
   configuration. E1 therefore adds two replicate runs to every (model, task) cell: a second run
   of the MDE reference configuration (minimal-agent, 300 s, 15 steps, temperature 0.0,
   concurrency 1) and a second run of the fraction's configuration minimal-agent, 300 s, 15
   steps, temperature 0.7, concurrency 2. Each pair gives a within-configuration variance; their
   means estimate run-to-run sampling at the two temperatures, and the temperature 0.0 one checks
   the MDE's assumption of independent runs. The replicates stay out of the decomposition.
4. A post-E1 check at the fitted values: 200 datasets (seeds fixed in 0004) simulated from the
   E1 fit, with the batch variance of the batch-term fit and task-by-factor variances from one
   auxiliary fit, analyzed by the unchanged primary analysis. A component whose coverage fails
   the G5 rule there is reported as resting on an unsupported method. If the batch-term fit's
   batch variance exceeds 0.05, the concurrency, day, and block intervals are also reported as
   not validated.
5. Planted values are design choices: task variance 4.0 (screening s3 showed many tasks with
   identical outcomes across all runs, which variance 2.0 makes unlikely), model:task 0.5, the
   factor effects as before. E0 part 2 adds a group with planted task-by-harness, task-by-steps,
   and task-by-timeout variances of 0.25 each, analyzed by the primary analysis, for the fixed
   contributions.
6. The scaffold question gets its own test: for each pair of local models, the difference of
   their harness contrasts, paired by task (one Holm family); and the Claude tiers are compared
   pairwise under each harness (one Holm family). "Supported" means a Holm-adjusted p below
   0.05 within its family everywhere.
7. Operations: a batch that fails as a whole (server start, model check, runner exit before a
   run) banks nothing, so its runs run later in their slot's block; the arm stops when a batch
   banks nothing or when infra_error runs exceed 5 percent of banked runs; primary fits fall
   back through a fixed optimizer sequence; a bootstrap kind with more than 10 percent failed
   replicates reports no interval. The Claude slice ends when its 180 runs are banked or 45 days
   after the freeze, whichever comes first, nothing about its outcomes is read before that, its
   plan runs complete (tier, task) pairs back to back, and a run whose turn cap would be below 8
   is refused. A dry run on pilot seeds at the E1 server settings precedes the arm.

## D-029 2026-11-04 Pilot 7 and the operational stop rules (before freezing)
1. Exploratory pilot 7 (banked in `artifacts/method_pilots/`, pools `pilot7a-jackknife` and
   `pilot7b-jackknife` of `summary.json`) scored only the task-jackknife boxes of D-028 item 1,
   at the E1 shape of D-025 (3 models, 30 tasks, task variance 4.0), without (7a) and with (7b)
   planted task-by-harness, task-by-steps, and task-by-timeout variation. Under the D-028
   headline rule the fixed kind passes in both, so the jackknife is the fixed-factor rule that
   E0 part 2 validates and E1 uses; the bootstrap box of pilot 6 stays an exploratory
   alternative. Pilot 7 ran 2 bootstrap replicates per dataset to save CPU, so its bootstrap
   columns are not interval estimates and are not read.
2. D-028 item 7 in detail, as the code now does it. A batch fails as a whole when the model
   file fails its hash check, the server does not start, the server fails its health check
   after a run that did not end `ok`, three runs in a row end `infra_error`, or the runner
   exits before every run is recorded. The runs the failure did not touch are banked; the
   failing runs and the runs that never started are not banked and run again later under their
   planned run ids. Any such failure stops the arm (stricter than "a batch that banks
   nothing"). The infra_error stop counts runs banked since the arm started or last resumed and
   needs at least 5 infra_error runs as well as more than 5 percent, because a single isolated
   error early in the arm would otherwise stop it with nothing to repair. Each stop is a line in
   the arm's stop log (`artifacts/e1/stops-local.jsonl`, `stops-claude.jsonl`), reported as a
   deviation; the arm starts nothing until `python -m noisefloor.e1 resume` records the repair.
   A defect found during the arm (`python -m noisefloor.e1 stop`) resumes only under a frozen
   amendment, and the day-7 stop of the local arm does not resume. One runner per arm holds a
   lock. During the arm the log names banked and infra_error counts and infra_error end reasons
   only. Records are appended one write each, a cut final record is removed before the next
   append, and a run id banked twice fails the analysis and G7.

## D-030 2026-11-04 Claude slice: model IDs, CLI version, turn cap, files (before freezing)
Written before acting, to settle review items ops-5, ops-6, ops-17, and stats-18 together with
D-028 item 7.
1. Tiers run by their CLI alias (haiku, sonnet, opus). Every run records the model ID the CLI
   reports. A tier's first banked run fixes its model ID for the slice: a run reporting another
   ID ends the slice (it starts no further run), and runs on another ID are left out of the
   analyses and counted. Reason: mixing two models in one tier would make the tier contrasts
   uninterpretable, and stopping is the only rule that keeps every analyzed tier one model.
2. Claude Code children run with `DISABLE_AUTOUPDATER=1`, and every run records the CLI version.
   A version other than the slice's first (or one a resumed stop already accepted) stops the
   slice until a resume accepts it; the change is reported as a deviation and the runs are
   analyzed by tier. The CLI does not change the model, so this stop can resume.
3. A run whose turn cap (`claude_agent_max_turns` times the cap share) would be below its
   planned step budget is refused before it starts, and the analysis leaves out any banked run
   whose recorded turn cap differs from its `steps` factor. The smoke run uses the E1 budget of 8.
4. The plan runs complete (tier, task) groups back to back, tasks in a fixed random order and
   tiers taking turns, so a slice that ends early leaves complete pairs balanced over tiers.
5. The slice starts no run 45 days or more after the freeze (D-028 item 7), and the E1 analysis
   refuses to run until both arms have ended (the local arm: every planned run banked or the
   day-7 stop; the slice: every planned run banked, its end point, or 45 days after the freeze),
   so no outcome is read early.
6. Claude usage on Raj's machine goes to `artifacts/usage/ledger-claude.jsonl` and the slice's
   stops to `artifacts/e1/stops-claude.jsonl`; `make budget` counts both ledgers. The two
   machines then never append to the same tracked file.
7. G7 counts only runs the primary analyses use (status other than infra_error and not left out).

## D-031 2026-11-04 How the D-028 additions are built and validated (before freezing)
1. Replicates (D-028 item 3): every (model, task) cell runs its two replicate configurations a
   second time (phase `e1-rep`, run id `<planned id>-rep`, own sampling seed), batched like any
   other run, so the local arm has 1,620 runs. Replicates stay out of the decomposition, the
   scores, the contrasts, and E3; the sampling table (`sampling.json`) pairs each with its planned
   run and reports, per configuration, the mean of `(y1 - y2)**2 / 2` (the within-configuration
   outcome variance, `E[p (1 - p)]` under independent runs) with half the task-clustered Wilson
   interval of the share of discordant pairs, and, for the MDE reference configuration, the
   per-model `E[p (1 - p)]` the MDE assumes there. That interval is a score interval on 30 tasks
   with 3 values per task, so E0 part 2 validates it with score cells of that shape rather than
   through G6.
2. Heterogeneity contrasts (D-028 item 6): `evalstats.contrast_difference` gives the per-task
   difference of two models' harness contrasts with a cluster t interval; the E1 analysis and the
   G6 local intervals (`hdiff:<a>-<b>`) call the same function, so E0 part 2's local group
   validates the E1 computation. Claude tier pairs under each harness use mover_wilson, the shape
   of the P-c-w cells.
3. The Claude harness contrasts are within one tier, and each task's pair also differs in
   timeout; E0 gets a within-model paired simulator with shared task and model-by-task effects
   and that timeout split (review stats-4). E0 GLMM groups may carry planted overrides, so the
   task-by-factor group of D-028 item 5 and local-arm groups at other intercepts (review
   writing-5) run from the same recovery-config.
4. The E1 analysis now passes `fixed_interval` and `jackknife_group` to `decompose`, as the G6
   recovery does; before this change E1 would have used the bootstrap box while G6 and E0
   validated the jackknife.
5. E3 on E1 is its own output, `artifacts/e1/e3_bounds.json`, citing the E1 preregistration; G8
   reads it beside `artifacts/e3/bounds.json` (E2 boards, prereg 0001). Every E1 output names the
   tasks as procedurally generated mock tasks, and every runs row carries `mock_tasks: true`.
6. Provenance (review ops-11): every G6 row, E0 raw line, and post-E1 check row carries a stamp
   (environment hash, commit, a dirty flag for `src/`, time); the environment is the tree hash
   of `src/`, the blob hash of `uv.lock`, and the Python, NumPy, SciPy, pandas, R, lme4, Matrix,
   BLAS, and LAPACK versions. Banking refuses rows from more than one environment or a dirty
   `src/`, so commits that leave `src/` and the lock alone may land while a study runs.
7. The post-E1 check (D-028 item 4) is `noisefloor.post_check`: seeds 980000 to 980199, planted
   values derived from the banked E1 fit (with the fitted fixed effects now in
   `variance_components.json`), the batch variance of the batch-term sensitivity fit (0 if that
   fit failed, recorded), and task-by-harness, task-by-steps, and task-by-timeout variances from
   one auxiliary point fit. Its configuration is written once before the first dataset runs.

## D-032 2026-11-04 Dry run, the power analysis, labels, and planted values (before freezing)
1. E1 dry run (exploratory; `python -m noisefloor.e1 dry-run`, banked in
   `artifacts/pilot/e1-dry.jsonl` and `e1-dry-batches.jsonl`): 48 runs on pilot seeds from
   900600, every E1 model at server threads 3 and 4 and concurrency 1 and 2, 32,768 tokens per
   slot. Every server started, no batch failed, and no run ended `infra_error`; at every model
   and concurrency level the median wall time was lower at 4 threads than at 3, and the lowest
   available memory, for qwen3-4b at concurrency 2, still left several GB free. Its summary
   (`--summary`) is read for infrastructure only: server start, infra_error counts, wall times,
   load, and memory; no outcome enters any decision. E1 keeps 4 server threads and 32,768 tokens
   per slot at both concurrency levels, so concurrency does not change the context limit
   (D-018).
2. Brief section 5 asks for sample sizes from a preregistered power analysis under the section 8
   caps. No section 8 cap binds the local arm, whose runs are bounded by CPU time; its design (3
   models x 30 tasks x 16 runs plus 180 replicates) is the largest that fits the 7-day window at
   the dry run's wall times, and the caps bind only the Claude slice (6 agent runs a day at cap
   share 0.2), whose size is the G7 floor with a margin (180 runs). The preregistered power
   analysis is the `e1-power` block of 0004, generated by `tools/prereg_blocks.py`: the
   pilot-7 share of datasets in which each fixed factor is read as non-zero (with the files'
   hashes), and the normal-approximation power of each confirmatory contrast family at stated,
   assumed effects. A family or factor below 0.8 there is reported as underpowered beside its
   results, and a contrast that is not supported there is not read as evidence of no difference.
3. D-019 called the Claude-local contrasts step-budget-confounded. They compare Claude runs with
   local minimal-agent runs at the same 8-step budget, so the label is now
   temperature-confounded: Claude runs at the CLI's default temperature, the local runs at 0.0
   and 0.7 (review writing-19).
4. Planted values (review writing-15): the factor effects (harness 0.5, timeout 0.4, steps 0.4,
   temperature 0.1, concurrency 0), the day and block effects, and the model:task variance 0.5
   are the values set when the simulator was written (commit 90b4028), assumed and not estimated
   from any data; the method pilots used the same values. The task variance is 4.0 (D-028 item
   5). The post-E1 check repeats the validation at the E1 estimates.
5. The JSON blocks of 0004 to 0006 are generated by `tools/prereg_blocks.py` from code and banked
   artifacts: the interval rules and their headline status come from the pilot summary, not from
   typing; the plan hash and model pins from the code; the `validated-range` block lists the
   planted success rates the headline cells span. `noisefloor.prereg_consistency` checks that
   0005 and 0006 simulate the E1 shape with the E1 settings, and the test suite runs it on the
   frozen files.
6. Before freezing, from writing the texts: a jackknife factor whose refits more than 10 percent
   failed gets no interval (as for the bootstrap kinds); the scores table counts timeout runs and
   those with outcome 1 per model (D-021); `variance_components.json` records whether the arm kept
   the simulated schedule (3 days, every batch on its slot); and E0 part 2 adds a local-arm group
   at intercept -3.0 and Claude cells at intercept -2.0, so low scores lie inside the validated
   range.

## D-033 2026-11-04 Second review of 0004 to 0006: sample size, pins, and stop rules (before freezing)
The second review (five lenses, then adversarial verification) confirmed problems in the
drafts of 0004 to 0006. These choices answer them; none rests on E1 data, which do not exist.
1. Sample size (review brief-1, resolution-1, stats-7). D-032 item 2 said the local design was
   the largest the CPU allows in the 7-day window; that is wrong (at the dry run's rates the 1,620
   runs need about a day), and the claim is withdrawn. The preregistered power analysis now sets
   the local sample: the smallest tasks per family at which every local harness contrast and
   local model pair has power 0.8 under the Holm reading within its family, at the assumed
   effects (normal test statistics simulated with a fixed seed, the smaller power over test
   correlations 0 and 0.5). That is 16 tasks per family, 80 tasks (revised by D-034 item 1: 17
   tasks per family, 85 tasks, under the t statistics of the tests E1 runs); `tools/prereg_blocks.py`
   checks the rule when it writes the `e1-power` block. The local arm runs 3 models x 80 tasks x
   18 runs over 4 days x 2 blocks; the `e1-design` block estimates each slot's hours from the
   dry run (a planning estimate, not a result). The Claude slice keeps 30 tasks, the first 6 of
   each family, because its caps bind (180 runs at 6 a day). The planted effect of the fourth day
   is 0.05, a design value. Harness differences and every Claude family stay below 0.8 under the
   Holm reading and are reported as underpowered. G6 and E0 part 2 simulate the 80-task shape
   (one dataset took about 8 minutes on one core in a timing run, so the 1,200 GLMM datasets take
   about 40 hours on 4 workers).
2. Hypotheses (brief-2): 0004 states its tests as hypotheses with frozen decision rules and names
   the estimation targets that have no test.
3. Claude success near the ceiling (brief-7). Section 4 asks for mean success between 0.2 and
   0.8 for every model configuration. The Claude tiers could not be piloted here (D-004, D-019;
   the smoke run is one pilot task) and the suite's difficulty was set on the local models
   (D-025), so Claude success above 0.8 is expected. That is a deviation from section 4, stated
   in 0004 and reported beside the Claude results; the Claude score cells reach the ceiling.
4. Replication over days (brief-8): each (model, task) cell runs its half fraction once, dealt
   over 4 UTC days x 2 blocks, with day and block as fixed blocking factors; no day holds a full
   replicate of a cell. A full replicate on each day would multiply the local arm by four.
5. Resource limits (brief-9): the step budget is the agent's resource budget and is estimated;
   CPU and memory are held fixed (one llama-server with 4 threads on 4 CPUs, 16 GB), so E1
   estimates no CPU or memory component, a stated limitation of RQ1.
6. Claude-local labels (brief-13): those contrasts are labeled scaffold-confounded, naming every
   known difference: Claude runs at the CLI's default temperature, with no reply cap (the
   384-token cap reaches only the local server; Claude run specs record `max_tokens` 0, not
   applied), and with each step sent as one role-tagged prompt. Tier pairs under one harness
   compare equal timeouts on every task (review code-5).
7. Cell labels and warnings (brief-3, brief-12, code-11). Each E0 cell's method and interval type
   name the function and label the library checks, so a failing cell makes the function E1 calls
   warn: `glmm_task_jackknife` for fixed contributions, `glmm_plugin_share` for shares,
   `glmm_mde` for MDE rows (checked in `mde_tables`), `contrast_difference` for harness
   differences, `sampling_discordance` for the sampling table. `glmm_task_jackknife` and
   `glmm_plugin_share` are GLMM intervals and take G5's 500-replicate floor, as D-017 read bca.
   `decompose`, `policy_bounds`, `rank_confidence`, and `cluster_robust_mean` now check validity,
   and G5 checks that each failing cell's own function warns.
8. Shares over jackknife boxes (code-7): the pilot-7 rows were scored with plugin shares mapped
   from the task-jackknife boxes, fixed-factor shares only (pilot 7's two bootstrap replicates
   give the random components no interval). Both pools meet the D-028 rule; the check is in
   `artifacts/method_pilots/summary.json` (exploratory, added after pilot 7 ran).
9. A replaced method (brief-11, resolution-5): an amendment frozen before the first E1 run may
   replace a failing kind's method only beside new headline cells of that kind, which G5 then
   requires to pass; the replaced cells move to a `retired-headline` block, stay in the grid, and
   are listed with a warning if they fail. Otherwise a failing headline kind fails G5.
10. Code pins (ops-1, ops-2, ops-7, resolution-7). Every simulation row names the analysis code
   (a hash of the files that compute E1's intervals and their validation, the lock, and the
   libraries); the G6 and E0 part 2 artifacts record it, and the E1 analysis and the post-E1
   check refuse other analysis code unless a frozen amendment of 0004 allows it. Each E1 batch
   compares its run code (the `src/` tree, the lock, and the llama-server binary) with the arm's
   first banked run: a change stops the arm until a resume accepts it as a deviation, and
   uncommitted changes block every batch. G6 and E0 part 2 refuse to add rows beside rows from
   another environment; a study with rows from two environments runs again in one. (D-034
   items 8 and 9 widen the pinned files and correct what the server digest covers.)
11. Server settings (ops-8): the model pins include each model's server arguments (thinking off
   for both Qwen3 models) and the context per slot, the `e1-design` block pins the llama-server
   build and its binary's SHA-256, and the local arm's first batch needs that binary (corrected
   by D-034 item 9: the SHA-256 covers the binary and the shared libraries beside it).
12. Claude slice (code-9, ops-3, ops-5, ops-9, ops-10, resolution-6). The slice checks its stops
   before every (tier, task) pair; three infra_error runs in a row stop it (those runs stay
   banked); a Claude Code child that did not start clean stops it, and that run is left out and
   counted; the slice starts only after `python -m noisefloor.claude_arm smoke` prints SMOKE:
   PASS, and a new CLI version is accepted only after a smoke run on it passes. A tier served by
   another model ID ends that tier only (revising D-030 item 1): its later runs are left out and
   counted, and the other tiers go on. The slice ends when its runner records an end point (every
   planned run of the tiers still served is banked, or 45 days after the freeze, or an early end
   named as a deviation); the analysis machine's clock does not end it. Its stops, resumes, and
   ends are written only where the billing guard is clean, that is, on the machine that runs it.
   Neither arm starts before the G6 and E0 part 2 artifacts are banked.
13. Local arm (code-2, code-10, code-12, ops-4, ops-6, ops-13, ops-14). The first batch starts
   within 15 minutes after 00:00 UTC. After a batch aborts, every run recorded later is dropped,
   whatever its status. A defect stop takes effect when the running batch ends. A relaunch never
   runs beside a live runner of the same arm (the runner holds a lock, and its model server gets
   SIGTERM if the runner dies). (Corrected by D-034 item 10: that lock covered one planned batch
   only, and the sandboxed runner did not die with a killed orchestrator.) The analysis treats the arm as ended once the clock passes its day
   7. A defect stop resumes only under a frozen amendment of 0004. The batch term of the
   sensitivity fit is the planned batch; day and block are those of each executed piece's start.
14. Analysis (code-1, code-3, code-4, code-15, brief-6, stats-6, stats-8, resolution-8). The
   post-E1 check covers the MDE rows; the 10 percent failed-replicate rule covers the MDE rows,
   the tasks-needed rows, and the residual share; a fit no optimizer completes leaves the
   decomposition and MDE tables "not estimable" and every other table banked; the confirmatory
   flag needs the chain SHA-256; E3 on E1 adds the ranking under each policy and bounds on
   adjacent pairs (unvalidated); the independence reading of the sampling table is frozen (the
   mean over models of the assumed E[p (1 - p)] above the upper end of the reference row's
   interval); the post-E1 check plants an auxiliary fit with its task-by-factor variances, scores
   the task truth the primary model targets, and plants the upper end of the batch variance.
15. Simulation (brief-14, code-13, stats-15): the simulator deals replicate placeholders into
   batches with the same function as `local_plan`, and a test shows that the G6 analysis and the
   E1 analysis code give the same estimates and intervals on one simulated dataset.
16. Validated ranges (brief-10, code-6, stats-5, stats-9, stats-10, resolution-12): the
   `validated-range` block gives each headline kind's span on the scale E1 compares (differences
   in absolute value), and the E1 analysis flags each estimate outside it. Cells extend the spans:
   local groups with model-by-harness effects and with two equal models, Claude tier and harness
   cells at larger gaps, Claude-local cells at low local rates, bound cells at larger ambiguous
   shares, and sampling cells that simulate the sampling table's own data.

## D-034 2026-11-04 Final review of 0004 to 0006 (before freezing)
The final review of the third drafts (three lenses, then adversarial verification) confirmed 40
findings. These changes answer them before the freeze and before G6 and E0 part 2 run, so the
analysis-code pin fixes the corrected code; none rests on E1 data, which do not exist.
1. Sample size (final-stats-5, stats-6). The sizing rule of D-033 item 1 simulated normal test
   statistics, while the local families are tested with `cluster_t` on tasks - 1 degrees of
   freedom. The Holm power rows now simulate each family's own test statistic (t, with its own
   chi-square draw per member for the estimated standard error, for the `cluster_t` families;
   normal for the Wilson families), and the single-comparison power of a `cluster_t` row is the
   noncentral t power. Under t the rule gives 17 tasks per family, 85 tasks; the local arm runs
   3 models x 85 tasks x 18 runs over the same 4 days x 2 blocks (the `e1-design` block's slot
   estimate stays inside the 12-hour blocks). Each power row names its test, and
   `tasks_for_power_0.8` is described as the tasks one comparison needs (the Holm reading needs
   more).
2. Validated spans (final-stats-7): a difference kind's span starts at 0 when one of its cells
   plants no difference (e1-local-mh harness m0, e1-local-eq pairs m0-m1). Those truths come from
   one simulated dataset and lie near 0 on either side, so a positive lower end was seed noise.
3. Batch rule (final-stats-2, res-7). Items 9 and 10 of 0004 now use `batch_var_upper`, the upper
   97.5 percent quantile of the batch-term fit's finite bootstrap replicate batch variances,
   which the replicates bound. The `basic_log` upper end, estimate^2 over the lower quantile,
   grows without bound as that quantile nears 0. A batch-term fit without that value (more than
   10 percent of its replicates failed) counts as failed: the post-E1 check plants 0 and reports
   concurrency, day, and block as not validated.
4. Post-E1 check (final-stats-8, stats-9, res-6, ops-5): the MDE truth uses the task truth of the
   other components (the planted task variance plus half of each task-by-factor variance); the
   simulated batches include the replicate placeholders, as in E1, G6, and E0 part 2; `run` and
   `bank` take `--amendment`; `post_check.json` records its analysis code and amendment; and G7
   requires `post_check.json`.
5. Labels (final-stats-3, res-2, ops-3, res-13). The Claude-local rows are labeled
   `scaffold-confounded` with a `confounds` list. The analysis also writes each Claude row's
   complete pairs and `matches_e0_cells`. The labels that rest on other banked artifacts
   (underpowered families from `family_verdicts`, the fixed factors' power from G6's
   `above_zero`, and a kind resting on an unsupported method) are applied by the report step
   from those artifacts, not by the analysis.
6. Independence reading (final-stats-10): kept as drafted, and 0004 states that it treats the
   implied E[p (1 - p)] as known and has no stated false-positive rate. Comparing the measured
   interval with an interval for the implied value would make a false "violated" rarer at a cost
   in power to see dependence, and the reading changes labels only.
7. Sampling estimate (res-14): 0004 defines it as the code computes it, the mean over tasks of
   the per-task mean of (y1 - y2)^2 / 2.
8. Code pins (res-15, ops-9, ops-8). `ANALYSIS_CODE` adds `evalstats/validity.py`,
   `noisefloor/e0.py` (truths and simulators), `e0_run.py` (cell hits), `e1.py` (plan and
   exclusion rules), and `models.py` (model families); the library's list of failing cells stays
   out, since it is rebuilt after E0 part 2 by design. An amendment of 0004 allows other analysis
   code only through a ```json analysis-code``` block naming that code's hash, and a defect
   stop resumes only under an amendment whose ```json defect-resume``` block names the stop.
9. llama-server (final-stats-1, res-1, ops-1, ops-13): the pin is the digest of the binary and
   the shared libraries beside it (`noisefloor.models.server_build_sha256`), and the freeze
   asserts that it equals this machine's build. The build lives in a cache a new container does
   not keep, so a rebuilt server may start the local arm only under a frozen amendment of 0004
   whose ```json llama-server``` block names its digest, a deviation.
10. Runner (res-8, ops-2). `unshare --fork` blocks SIGINT and SIGTERM, so the parent-death
   SIGTERM added in f4a1046 stayed pending, and a killed orchestrator left its runner and model
   server alive. The sandbox now uses `setpriv --pdeathsig KILL`, tested by killing a real
   launcher. No batch starts while any runner under the work root holds its lock, not only a
   runner of the same planned batch.
11. Claude slice (res-3, ops-6, res-4, ops-7, res-9): the 45-day end point is recorded whatever
   stop is open; three infra_error runs in a row anywhere in banking order since the start or
   last resume stop the slice, also when they end inside a pair; the first banked CLI version
   counts as accepted only if a smoke run on it passed; 0004 states that the clean-start check
   covers the Claude Code harness (minimal-agent steps are single calls without tools or MCP
   servers, and every stream refuses an API-key login).
12. Order and containers (res-5, ops-11, ops-13). G6 and E0 part 2 write all their rows before
   either is banked; `e0_validity` then runs, and its commit, the one change under `src/` from
   the start of G6 to the E1 analysis, lands before the local arm's first batch and before the
   Claude clone. Rows are committed and pushed at check-ins. Runs banked after the last push and
   lost with a container are noted in the stop log (`python -m noisefloor.e1 note`, which stops
   nothing) and run again under their planned run ids, a deviation.
13. Gates (final-stats-4, ops-4, res-11, ops-12). G5 accepts a retired headline kind only beside
   new cells that test another method (for a GLMM kind, another rule in the amendment's own
   recovery-config) and a frozen amendment of 0004 from before E1 data. G7's recompute runs four
   GLMM fits with bootstrap and jackknife and gets a 6-hour timeout. G6 requires a 16-hex
   `analysis_code` equal to E0 part 2's once that is banked. G8 requires the rankings and
   adjacent-pair bounds of E3 on E1.
14. Texts (ops-10, res-12, ops-14, res-10, ops-15): 0004 and 0005 state that replacing a kind's
   method takes amendments of 0003, 0004, and (for a GLMM kind) 0006; 0006 names 0004's
   fixed-factor reading; the E0 coverage artifacts are labeled synthetic; CORRECTIONS.md records
   the withdrawn and corrected claims.
15. Grader (found by a property test during `make prepush`, not by the review). `grade_answer`
   scored an answer that matches as submitted as wrong when extraction changes it, which
   happens when the expected answer itself looks like a wrapper (`_0_` reads as markdown
   emphasis). The score is now 1 when the answer matches as submitted or after extraction
   (D-021's rule otherwise). Every expected answer of the suite is a fixed point of extraction
   (checked on all four answer families, three difficulties, and seeds 100000 to 100999 and
   900000 to 900999; a test pins the E1 seed range), so for every suite task a match as
   submitted already implied a match after extraction, and no grade of a suite task changes.
16. Verification of these fixes (one verifier per finding group and a regression reader; the
   stats and resolution groups finished and found 24 of 25 findings fixed). Follow-ups: G5's
   retirement rule counts only an amendment of 0004 with an analysis-code block (a llama-server
   amendment no longer satisfies it), and a fixed contribution's rule is the task jackknife or
   the bootstrap box with its `box_interval`, so changing `box_interval` under the jackknife is
   no new method. G6 compares its analysis code with E0 part 2's only for the base 0006
   artifact; a rerun under an amendment of 0006 (a replaced GLMM method) must run code that a
   frozen amendment of 0004 allows. The arms refuse to start unless the analysis code at HEAD,
   recomputed with each artifact's own library versions so the check also holds on Raj's
   machine, is the code G6 and E0 part 2 recorded (or an amendment allows it), and unless the
   library's list of failing cells is what `e0_validity` builds from the banked coverage.
   Pinning `e1.py` and `models.py` keeps them unchanged through G7's recompute; 0004 and PLAN
   now say that a repair to them during an arm needs an analysis-code amendment.

## D-035 2026-11-11 Public release: README, an exploratory noise floor, and a G13 fix
1. README.md replaces the build brief (kept as docs/BUILD_BRIEF.md), as section 11 asks once
   real results exist. Its results are the preregistered E2 and E3 reanalyses and E0 part 1;
   E1 is described as preregistered and not yet run. Every number in it is a registered claim
   or an exact-text exemption, and a fresh-eyes review (a lab reader and a statistician) was
   applied before release.
2. The noise floor of each board's own design is exploratory, not preregistered:
   `tools/noise_floor.py` derives, from the banked E2 paired intervals only, the true gap each
   adjacent pair's design detects with power 0.8 at two-sided alpha 0.05 (normal approximation)
   and banks per-board medians in `artifacts/e2/noise_floor.json`, which `make reproduce`
   checks. It is labeled exploratory wherever it appears.
3. `make report` adds a figure per board of every adjacent gap with its paired interval (the
   quantity of prereg 0001's first question); the Terminal-Bench one heads the README.
4. G13 checked the first-screen interval on raw Markdown, where the claim markers G10 requires
   sit inside the brackets, so no claim-marked README could pass both gates. It now removes the
   markers, which do not render, before matching; the property it checks is unchanged.
5. `make reproduce` is implemented: it recomputes E2 and E3 from the pinned snapshots,
   regenerates the figures and the noise-floor file, and fails if any committed one changes.
6. The policy-bounds interval of a success rate is cut to [0, 1] (a reviewer saw an upper end of
   1.001 in the Terminal-Bench report); E2 and E3 are re-banked with that one change, recorded in
   CORRECTIONS.md.

## D-036 2026-11-11 Operating rules for the validation runs and E1, from a pre-mortem (before acting on them)
A read-only pre-mortem (five lenses, each finding checked by an adversarial verifier) of the G6
and E0 part 2 runs, their banking, the E1 local arm, resources, and the Claude runbook found
procedure gaps and no defect that changes a result. These rules hold from now on. None changes
`src/`, a preregistration, or a gate; the checks live in `tools/runcheck.py`,
`tools/e0g6_driver.sh`, `tools/wait_e0g6.sh`, and `tools/wait_e1.sh`.
1. Launch condition. Neither arm reads coverage verdicts before it starts (`require_validation`
   checks that the artifacts exist, the analysis code, and the list of failing cells), and the
   first confirmatory run closes the preregistered route for replacing a failing method (0004,
   0005). So the local arm launches only when the fast ship-check at the banking commit prints
   G5 PASS and G6 PASS, with `src/evalstats/data/validity.json` and
   `artifacts/headline_cells.json` committed. Otherwise no arm starts, Raj is asked not to start
   the Claude slice, the hold is recorded, and amendments of 0003, 0004 (an analysis-code block),
   and for a GLMM kind 0006 are frozen before any confirmatory run.
2. The E1 analysis waits for both arms (prereg 0004: it "refuses to run until both arms have
   ended"). The local arm alone yields no E1 result: the build, E3 on E1 (G8), the post-E1 check
   (G7), the report's E1 sections, and the final review (G12) start once Raj's end point for the
   Claude slice is in this repository. When the local arm has ended and nothing else remains,
   STATUS reads BLOCKED ON RAJ. `python -m noisefloor.e1 claude` is never run in this hosted
   session: it can write the slice's stop log before the billing guard refuses a call.
3. CPU and memory during E1, an interpretation of brief 10.2 steps 1 and 4. E1 runs have
   wall-clock limits, every shell command gets a scheduler autogroup with the same weight as the
   model server (D-024), and a Qwen3-4B server at concurrency 2 leaves about 4 GB of memory.
   While the local arm runs a batch, a loop iteration or heartbeat is the check on a background
   run: it reads the process, the log, `free -m`, and `df`, and commits banked rows. The fast
   ship-check, tests, lint, typecheck, `make ci` or `make prepush`, R, report builds,
   simulations, and workflows run only after `python3 tools/runcheck.py e1-gap --need <s>`
   prints `E1-GAP: OPEN` (the arm waits between blocks and the job ends before the next 00:00
   or 12:00 UTC boundary less 10 minutes), or after the arm ends. During the arm every shell
   command starts with `echo 19 > /proc/self/autogroup; echo 1000 > /proc/self/oom_score_adj`,
   so it yields the CPU and is the process killed if memory runs out. The arm itself is launched
   from a fresh shell with `setsid`, so its autogroup keeps nice 0.
4. Launch window and keep-alive. The arm is launched between 21:00 and 23:45 UTC, after the
   RELEASE-READY update and every commit. The launch checks run once, so nothing in git changes
   until the first batch is banked; a change in that window means kill and relaunch. The
   waiter `tools/wait_e1.sh` runs as a harness-tracked task, restarted first on every wake-up,
   and its two-hour limit must not fall between 23:45 and 00:30 UTC on launch night; an hourly
   scheduled check-in fires into this session while the arm runs; after a restart or stop the
   relaunch comes before anything else. If the arm dies in its first batch and cannot be
   relaunched before 00:15 UTC, the runner waits for the next 00:00 UTC and the first batch's
   completed runs become a day of their own; that is recorded with `python -m noisefloor.e1 note
   local` and reported as the off-plan schedule 0004 describes.
5. Relaunching the local arm: `python3 tools/runcheck.py e1-relaunch` refuses while an arm,
   batch runner, or model server is alive and lists each unbanked workspace; `--rotate` moves
   aside the output of a workspace from which nothing would be salvaged, so the retry does not
   replay the cached model replies of the killed attempt (0004: interrupted runs run again from
   the beginning). An `aborted.json` it lists is recorded with `e1 note local`. Then the same
   launch command.
6. Relaunching G6 and E0 part 2: only through `tools/e0g6_driver.sh`, which runs `python3
   tools/runcheck.py e0g6-preflight` first (no other driver or study process; no uncommitted
   change under `src/`, `uv.lock`, or `pyproject.toml`; a cut final line in a raw row file is
   removed and printed, which 0005 and 0006 allow, and noted in docs/LOG.md; every line is a JSON
   object; the environment is the one the rows recorded) and stops at the first step that
   fails. The running `runs/e0g6/driver.sh` (git-ignored) goes on to the end. The waiter
   `tools/wait_e0g6.sh` also exits when no raw row file has grown for 45 minutes.
7. Nothing under `src/` changes in the main checkout from now until both arms have ended, apart
   from the `e0_validity` commit: rows from a dirty tree are refused only at banking, and an
   uncommitted file under `src/` makes the E1 arm exit at its next batch boundary. Fixes are
   drafted in a separate worktree outside the checkout.
8. Before banking, completeness is read from the raw rows, not the log: every G6 seed, every
   replicate index of every 0005 cell, and no step exit after the last start line. The bank
   commands are exactly those in STATUS.md (`e0_run bank` with 0003 first and `--only`). The
   generator strings that `recovery.json` and `coverage-0005.json` record are not runnable as
   written; fixing them would change pinned files, so they are documented here. `e0_validity`
   also rewrites `artifacts/headline_cells.json`, so the REPORT claim that counts headline cells
   is updated in the same commit, with a CORRECTIONS entry if its number changes.
9. Review flow (G12). The brief sends non-blocking issues to docs/REVIEW_LOG.md and lets a
   reviewed commit differ from HEAD only in `artifacts/review/`, STATUS.md, and docs/LOG.md, so a
   reviewer that appends to REVIEW_LOG.md makes its own review stale. The reviewer now writes
   only `artifacts/review/latest.json` and reuses the id of an issue the log already lists; the
   main session copies new non-blocking issues into the log in the first commit of the next
   final-sequence turn and reviews again. The brief says where the issues go, not who writes them.
10. Deferred changes under `src/`: rotating the output of any unbanked workspace in
   `orchestrate._prepare`; treating a salvaged workspace that has an `aborted.json` as a failed
   batch; a client latch after a paid-extra-usage refusal; a guard in `report.e1_mde` for a fit
   that is not estimable; refusing to start the validation runs from a dirty tree. Each waits
   until both arms have ended (a commit under `src/` during an arm records a code change) unless
   a later entry says otherwise. Changes in pinned files (counting a started first batch as the
   arm's start, re-raising a missing R in `recover`, comparing E0's environment with G6's) would
   need a frozen amendment of 0004 with an analysis-code block and are not planned.

## D-037 2026-11-11 Follow-ups to D-036: blinding in the tools, the G14 turn check, the stack
1. Blinding. Prereg 0004 lets only the runners read `artifacts/e1/local.jsonl` and
   `claude.jsonl` before an arm ends. So `tools/runcheck.py e1-relaunch` counts the whole lines
   of a workspace's results file and never parses a record, and it reads only the size of
   `local.jsonl`. For the same reason G5's test of "before E1 data" keeps reading only the
   analysis output (`artifacts/e1/runs.jsonl`): it bites once the analysis is built, the final
   ship-check comes after that, and amendments are frozen before any arm starts (D-036 item 1).
2. G14 turn check. `tools/budget.py` read turns from `agent_run` rows, which the client writes
   without turns, so it always found 0. It now reads the `agent_usage` rows the client writes. A
   Claude Code child runs with `--max-turns` at the cap, and the stream check stops it at the
   first message of a turn over the cap, which records cap + 1 turns: that is reported as
   stopped at the cap, and only more fails. Other rows that carry turns stay held to the cap.
3. `make doctor` has a `model routing` row naming `ANTHROPIC_*` variables outside the guard's
   list and settings `env` blocks that set `ANTHROPIC_*` or `CLAUDE_CODE_USE_*` names (names
   only, never values). They could remap the model aliases on Raj's machine, and the billing
   guard that the client enforces does not cover them; the row reports and blocks nothing.
4. The analysis-code pin includes the library versions, so the E1 analysis must run on this
   stack weeks from now: Debian packages r-base-core 4.3.3-2build2, r-cran-lme4 1.1-35.1-4,
   r-cran-matrix 1.6-5-1, libblas3 and liblapack3 3.12.0-3build1.1 (the reference BLAS at
   /usr/lib/x86_64-linux-gnu/blas/libblas.so.3), python3.12 3.12.3-1ubuntu0.17, and the locked
   `.venv`. Nothing here runs `apt upgrade` or rebuilds `.venv` before the analysis. A new
   container needs these exact versions (Needs Raj item 3); otherwise a frozen amendment of 0004
   with an analysis-code block comes before the build.
5. The post-E1 check reuses the planted configuration it wrote first, so the E1 tables are
   built once, after both arms have ended and Raj's files are merged; before any rebuild,
   `artifacts/e1/post_check/` and `artifacts/e1/post_check.json` are removed.
6. G13 caps the REPORT at 8,000 words, and about 1,400 are left. The E0 part 2, G6, and E1
   results replace the report's "not run" passages instead of being added beside them.
7. `tools/validity_summary.py` turns the banked E0 part 2 and G6 artifacts into per-cell and
   per-component lists of verdicts, using the coverage rule and hit test of
   `tools/ship_check.py` itself, so the REPORT can count passing cells and components from an
   artifact (claims count lists, not maps). Its outputs are labeled synthetic, it skips a source
   that is not banked yet, and `make reproduce` checks them.
8. The Claude slice starts only once STATUS.md records G5 PASS and G6 PASS at the banking
   commit, for the reason in D-036 item 1 (the slice's own start check does not read coverage
   either); the runbook and Needs Raj item 1 say so.
9. Before the final sequence a milestone review runs and its non-blocking issues are copied into
   docs/REVIEW_LOG.md, so the final review is likely to raise none. With D-036 item 9 a review
   that raises a new non-blocking issue reads `REVIEW: STALE`; at final-sequence step 2 that
   ends the turn as a BLOCK does, and the sequence starts again in a later turn.

## D-038 2026-11-12 Last findings of the D-036 pre-mortem
The verifiers checked the remaining findings against the branch after D-036 and D-037; most were
already fixed. Four small ones are applied here (docs and `tools/` only):
1. The E1 slot estimate is low. The dry run behind prereg 0004's `duration_estimate` ran no
   violation-family task, the slowest family in screening, so slots may run about 10.5 to 12
   hours and leave gaps between blocks of about an hour or none, not 2.2 to 2.5 hours. Nothing in
   the design changes: a batch that cannot start in its block moves to the same block of the
   next day and is reported as off its planned slot, as 0004 says. Pushes are planned for short
   gaps, and after day 1 the slots are re-forecast from the timestamps in `runs/e1/alive.txt`.
2. `tools/runcheck.py e1-gap` read the first-batch wait line as a gap up to the moment the
   runner process starts. It now reports BUSY from 00:00 to 00:15 UTC while that line is the
   last one.
3. A dirty tree during an arm. The runner logs "commit first" and exits without a stop row, and
   committing the change records a code change. `git restore` of the paths alone leaves staged
   edits and untracked files, which the runner's check also counts. So the remedy in PLAN for
   both arms is `git restore --staged --worktree -- src uv.lock pyproject.toml`, then `git clean
   -n -- src` and removing what it lists, never a commit. `tools/runcheck.py e1-relaunch`
   refuses a dirty tree, and `.gitignore` now ignores `.DS_Store` and editor swap files, which
   would otherwise count as untracked files under `src/` on Raj's machine.
4. The client latch after a paid-extra-usage refusal (D-036 item 10) would help only before the
   slice starts, and landing it then would add a second change under `src/` to the window that
   D-034 item 12 keeps for `e0_validity`. It is dropped. Rule 5 rests on the runbook instead:
   extra usage off for the whole slice, and no further call after a refusal that names it.

## D-039 2026-11-12 Gate checks tightened after the milestone review
The milestone review (D-037 item 9; REVIEW_LOG 2026-11-12) found one blocking issue, a literal em
dash in a test (rule 12), and fourteen non-blocking ones. Changes in `tools/` and `tests/` only,
each one stricter than before (docs/GATES.md):
1. A test scans every tracked file we write (all but `artifacts/` and recorded third-party
   fixtures) for em dashes.
2. G12 reads the verdict from stdout alone (uv can warn on stderr after it) and matches review
   ids as whole ids, in G12 and `tools/review.py`.
3. G6 requires each banked dataset to equal its committed raw row; the raw rows to be exactly
   the preregistered seeds, from the artifact's environment and analysis code and a clean
   `src/`; and the planted values that the recovery-config fixes (task, model-by-task, and model
   variances; each two-level factor's contribution, effect squared over four) to be the ones
   every dataset was scored on. The other components' planted values depend on each dataset's
   own draws and are not restated in the gate.
4. G5 requires each counted raw line of a grouped cell to carry `e0_glmm_seed(group, i)`
   (restated in the gate; a test pins it to the study's function) and, for an artifact banked
   with stamps, every counted line to name that environment and analysis code from a clean
   `src/`.
5. G14's turn check is strict: any `agent_usage` row above the cap fails it, including a run the
   stream check stopped at the first message of a turn over the cap. This replaces D-037 item 2,
   which reported that case as stopped at the cap: a turn that began is past the cap.
6. G2 rejects every inline `mypy:` setting comment; G1 fails when a test was skipped for want of
   R, lme4, or rpy2; G10 also runs the committed rebuild check of each derived artifact that
   claims cite (the noise floor, the method-pilot summary, and the validation summaries).
7. Deferred: N2, marginal rank intervals (`evalstats.rank`, `simultaneous=False`) use the other
   entry's critical value on the best-rank side. No reported number rests on them, and the file
   is in the pinned analysis code, so the fix lands after the E1 analysis is banked, with E2
   banked again and a CORRECTIONS entry for every banked interval it changes.

## D-040 2026-11-12 Further checks from the milestone review's completeness critic
1. `artifacts/e3/bounds.json` backs 20 REPORT claims but was compared with nothing that
   recomputes it. Each of its public-board entries equals that board's `results.json` q3 for its
   analysis set, plus `source` and `analysis_set`, so G8 and a test (`tests/test_banked.py`) now
   require that equality: G8's full mode recomputes `results.json`, and the tie carries that to
   every E3 number.
2. The leaderboard reports are rendered from their banked files in a test, and `make reproduce`
   regenerates them before its diff, which could not fire before.
3. The cross-check tests compare their fresh results with `artifacts/e0/crosscheck.json`, with
   names, tolerances, and reference implementations exact and values to 1e-6: lme4's fit moves by
   about 1e-7 from run to run, the same on both of its paths, so each check's own difference
   stays near 1e-12.
4. G14 passes the sensitive variables that `clean_env` removes to `make secrets-scan` alone, so it
   can search for their literal values; the scanner only reads files and prints pattern names.
5. Recorded, not changed: G5 counts the simultaneous rank cells' stored verdicts, because their
   raw rows hold no ranks; and the E2, E3, and E0 part 1 artifacts carry no git SHA, code hash,
   environment, or command line (brief 10.2 step 5). Both are addressed when E2 is banked again
   after the E1 analysis (D-039 item 7), with per-model ranks and provenance fields in the files.
6. Section 11 asks for a 60-second quickstart that runs offline. It is read as: after a one-time
   clone and `make setup`, which need the network, the quickstart runs with no network (the
   README says so), since nothing can be installed without it.
7. Rule 8 was checked: PR #1 was opened and merged from Raj's account, and this session called
   no pull-request tool.

## D-041 2026-11-12 Release review and the last gate verifiers
1. B3 (release review): the drift since a review is computed with `git diff --no-renames`, in
   G12 and `tools/review.py`, so a moved file shows its old path; a test moves a file into
   `artifacts/review/` and checks that the old path is reported.
2. N23: G6 requires every raw row, and G5 every stamped line of a counted index, to carry a stamp
   time at or after its preregistration's `frozen_at` in prereg/CHAIN.jsonl.
3. N22, before E0 part 2 is banked: G5 gets the counterpart of `g6_planted_truths` for the grouped
   cells whose truth the recovery-config fixes (to be added with a test against the 0005 config,
   and only if it passes on rows the frozen code writes).
4. From the G6 verifier, recorded for the contingency only: if G6 fails under 0006, its rerun
   under an amendment of 0006 banks to its own paths (`artifacts/g6/recovery-NNNN.json` and
   `raw-NNNN.jsonl`, as G5 does with `coverage-NNNN.json`), because the fixed path's first commit
   would predate the amendment; the G6 task truth adds half of each planted task-by-factor
   variance if a config ever plants one (0006 plants none); and the G6 contract lists `converged`
   and the zero planted share of a factor planted at 0.
5. The release review used 2026-11-12's one review run, so G12 waits for a later day's review;
   G5 to G8 wait for their studies. Main is updated at the release point regardless, with the
   gate state stated as it is (Raj's instruction of 2026-11-12).
6. From the docs verifier: docs/DATA.md lists the two registry models that were downloaded on
   2026-10-23 and never run (Apache-2.0, read from their model cards at the pinned revisions);
   the banking sequence in PLAN also runs `python tools/validity_summary.py`; and the G10
   contract names which derived files its rebuild checks cover and which other gates cover the
   rest.
7. N22 is done (item 3): `grouped_truths` builds each grouped cell's planted configuration as
   `run_e0_glmm` does (0005's recovery-config with the cell's overrides replacing whole
   top-level keys), and G5 requires every counted line of a cell whose component that
   configuration fixes to carry the value to 1e-12 absolute; `g6_planted_truths` adds half of each
   planted task-by-factor variance to the task truth, as `recovery.planted_values` does. Both
   planted-value comparisons (G5 and G6) are now absolute only. A workflow implemented it test
   first and two independent verifiers found no false pass or false fail on the real rows or in
   the study's formulas for all eight groups.

## D-042 2026-11-12 Banking-day checks while E0 part 2 runs
1. `python3 tools/runcheck.py e0g6-complete` is the completeness check of D-036 item 8, and
   banking starts only after it prints `COMPLETE: YES`: no driver or study process alive; every
   seed of 0006 with exactly one row and no row for any other seed; every replicate index of
   every 0005 cell present, each grouped line carrying its dataset's seed
   (`e0_glmm_seed`, restated with the standard library and pinned to it by a test); whole JSON
   lines only; one environment and analysis code from a clean `src/` across both studies; and
   no step exit since the driver log's last start, with its last step finished. It reads only
   indices, seeds, and stamps, never an estimate, interval, or hit.
2. The G6 bank command ran in a throwaway clone of 5749aab on the committed rows (all
   preregistered seeds were written at 03:36 UTC), to find a failure in the banking path a day
   early. It ran without error. Nothing from it was committed, and its numbers stay out of this
   repository until G6 and E0 part 2 are banked together by the same command, as README says. E0
   part 2 gets no interim look: its sample is fixed and no decision depends on one.
3. No `git stash` (or any command that rewrites tracked files) in the main checkout while a
   study appends to tracked raw row files: a stash resets them to HEAD under the running writer.
   One stash and pop around a quick typecheck comparison on 2026-11-12 lost nothing (every file
   of group `e1` kept contiguous indices, whole lines, and equal counts); comparisons against HEAD
   use `git show HEAD:<path>` into the scratchpad instead.
4. The E0 part 2 bank path (`e0_run bank` with 0003 first and `--only` 0005, `e0_validity`,
   `tools/validity_summary.py` and its `--check`) also ran in a throwaway clone of 1b0fcd3 on the
   committed partial rows, every output discarded unread, to find a crash a day early. The bank
   and the summary ran without error. `e0_validity` stops with a ZeroDivisionError on a cell
   with no replicates (most cells had not started), which cannot happen once every cell is
   complete; with the unstarted cells left out it ran without error. One thing was seen that the
   rehearsal did not intend, the exception to item 2: the clone's list of changed files showed
   `src/evalstats/data/validity.json` unchanged, so no started cell (group `e1`, at about 335 of
   its 500 replicates) failed the G5 rule at that count. No decision depends on it; the run goes
   on to its preregistered sample, and only the banked counts are reported.
5. A further look, recorded here so that nothing about the rehearsals is left out: in the same
   throwaway clone of 5749aab, the G6 check of `tools/ship_check.py` was also run on the
   rehearsal's `recovery.json` (its cross-check against E0 part 2's analysis code was skipped,
   since `coverage-0005.json` did not exist). Its verdict, like the numbers, stays out of this
   repository until both studies are banked, as README says; the banking commit records it
   (D-044) and the REPORT discloses it. No decision depended on it, and nothing in the run, the
   banking commands, or the outcome texts (drafted in three outcome variants beforehand) changes
   with it.

## D-043 2026-11-12 Banking-day and launch-night rules from a readiness review (before acting on them)
A read-only review of the banking commit and the E1 launch (workflow wchlarr95: four lenses,
gates, tests and pinned data, the launch, documents and claims, each checked by an adversarial
verifier, then a completeness critic) found one launch defect and several gaps, none in a result.
These rules hold from now on; none changes `src/`, a preregistration, or a gate's check.
1. The arm is found by its argv, never by `$!`. In this harness a launch line such as `mkdir -p
   runs/e1 && setsid nohup ... &` runs as a bash subshell, and `$!` names that subshell, whose
   command line need not mention the arm (seen on 2026-11-11: the E0 driver's parent shell
   carried its command text only in its environment). `tools/wait_e1.sh` therefore watched a PID
   that could not show the arm and would have ended at once, leaving no harness-tracked task
   from the launch to the first batch. `python3 tools/runcheck.py e1-alive` prints the arm's own
   PID; the waiter waits on it, the launch writes it to `runs/e1/pid`, and a kill and relaunch
   (D-036 item 4) signals that PID.
2. The launch and every relaunch start with `cd /home/user/noise-floor && echo 0 >
   /proc/self/oom_score_adj` and never with the session's 1000 prefix, which children inherit
   through `setsid`: the arm, its runners, and llama-server keep 0, and the session's commands
   stay the ones killed first. After the launch, `/proc/<pid>/cmdline` must show
   `.venv/bin/python`, `-m`, `noisefloor.e1`, `/proc/<pid>/oom_score_adj` must read 0, and the
   log's last line must be the wait for 00:00 UTC.
3. `python3 tools/runcheck.py e1-preflight` (once with `--weights` after the driver ends, never
   during a batch) runs after the banking commit's fast ship-check and again just before the
   launch. It calls the arm's own start-up checks one by one (frozen plan, pins, and tasks;
   G6 and E0 part 2 banked, the analysis code, and the failing-cell list; the llama-server
   build; clean run code), plus the sandbox and weight checks the arm makes only when a batch
   starts, so it never starts a batch; it refuses from 23:45 to 00:30 UTC, once
   `artifacts/e1/local.jsonl` exists, and beside any arm, runner, server, or study process. Its
   backstop to item 1 of D-036 reads the two banked summaries. Run by hand on 2026-11-12 at
   17:28 UTC, the checks found the code's plan, pins, and tasks equal to the frozen 0004, the llama-server
   build equal to its pin, clean run code, and a working sandbox; validation refused, as it
   should, because nothing is banked yet.
4. What holds E1 (D-036 item 1): a failing headline cell (G5 fails) or a failing G6 component. A
   failing reported extra of 0005 (`B-e1-any-a005`, `B-e1-any-a04`, `S-c-t-i25`, `S-c-t-i35`,
   `S-c-t-i45`) leaves G5 passing: it is listed as unsupported, makes its functions warn on
   designs at least as small (for a `B-e1-any` cell, `policy_bounds` on 85 or fewer tasks, so
   E3 on E1's local arm), is reported beside the passing cells, and holds nothing.
5. Keep-alive and wake-ups to the launch. When `tools/wait_e0g6.sh` reports that the driver has
   ended, the pending E0 fallback check-ins are deleted and none is scheduled again, and `bash
   tools/wait_until.sh 21:05` runs as the harness-tracked task (restarted at each limit and on
   every wake-up) until the launch; scheduled check-ins at about 21:10 and 23:00 UTC carry the
   launch checklist. At the launch, an hourly E1 check-in replaces them, and its prompt starts
   with the E1 rules: the prefix on every command, `e1-gap` before anything CPU-heavy, no git
   change until the first batch is banked, during batches only reads and commits, and
   `tools/wait_e1.sh` restarted first.
6. RELEASE-READY procedure. Raj authorized updating main at each RELEASE-READY point (his
   crunch-time instruction of 2026-11-11; the note is now in docs/LOG.md). The procedure, which
   replaces the short form STATUS gave: `git fetch origin`; `git merge
   --ff-only origin/main` (a refusal means main has commits this branch lacks: stop, and list it
   under Needs Raj); `make prepush`; `make claimcheck`; `make freshness`; `git push origin HEAD`;
   `git push origin HEAD:main`; never force, never a tag. The banking commit is a RELEASE-READY
   point in either outcome (D-041 item 5), with README and REPORT stating any failure and the
   hold; only the launch depends on G5 and G6 passing.
7. The verdict is recorded after the banking commit: with `git status --porcelain
   --untracked-files=all` empty, `python tools/ship_check.py --fast | tee
   runs/e0g6/shipcheck-fast.txt`, then a docs-only commit before RELEASE-READY and the launch
   that gives STATUS's G5 and G6 rows the banking SHA, Needs Raj item 1 its go or hold text,
   and README its gate list. A failure is listed from the summaries, every failing cell and
   component, not from the gates' evidence lines, which name only the first few.
8. The banking commit stages by path (`artifacts/e0/raw`, the new coverage, recovery, and summary
   files, `artifacts/headline_cells.json`, `src/evalstats/data/validity.json`,
   `artifacts/claims.json`, CORRECTIONS.md, and the edited documents), never with `git commit -a`
   or `-u`, and the porcelain is empty after it. The outputs of `python -m noisefloor.e0_validity`
   are committed byte for byte as it writes them, labels included (`headline_cells.json` keeps
   citing 0003); a hand edit fails `stale()` and with it the arm's start check.
9. Before `python tools/freshness.py --regenerate`, `git diff --quiet -- artifacts/e0/coverage.json
   artifacts/e0/crosscheck.json artifacts/e0/raw/environments.json artifacts/g6/raw.jsonl
   artifacts/g6/environments.json` must succeed; after it, its change lines must name only
   `report.e0.headline` (8 to 178) and the claims added in that commit.
10. Item 8 of D-036 planned to update the claim that counts headline cells. The count becomes 178
   in either outcome, because `e0_validity` adds the 170 cells of 0005's `headline` block to
   part 1's 8, so the sentence at REPORT's E0 part 1 section is rewritten in the banking commit
   to say which cells it counts, with a CORRECTIONS entry.
11. Prereg 0004 says the arms' records "are read only by the runners", and D-037 item 1 holds the
   tools to that. Once records are committed, `make prereg-verify` (which reads each record's
   `prereg` and `confirmatory` fields), `make secrets-scan` (which matches byte patterns and
   prints only a pattern name and a path), and git read the file but print no record field or
   outcome; that is not a read under the rule. No other tool reads those files before both arms
   end.
12. STATUS and PLAN said rows from a changed `src/` are refused at once. They are refused at a
   relaunch preflight, when a cell or group whose rows exist is resumed, and at banking, so
   until `COMPLETE: YES` each check-in also confirms that `git status --porcelain -- src uv.lock
   pyproject.toml` is empty and that `git rev-parse HEAD:src HEAD:uv.lock` prints the `src_tree`
   and `uv_lock` recorded for c1569b433f0f5a99 in `artifacts/e0/raw/environments.json`.
13. Cut-off: the launch happens only after RELEASE-READY has ended, and if that is not by about
   23:30 UTC the launch moves to the next night (Needs Raj item 1's date moves with it).
14. README and REPORT sentences that the first E1 batch would make false ("has not run", "no
   confirmatory run has started") now say E1 has no results yet, and REPORT's abstract and
   method paragraph no longer say G6 is running and E0 part 2 queued; these are status
   wordings, not changed claims (the N3 and N20 precedent).
15. Prereg 0006 requires each G6 component's bias with its count, and its share of intervals above
   zero, beside coverage in either outcome, for 48 components. `tools/validity_summary.py` now
   recomputes those values from the datasets (the definitions of
   `noisefloor.recovery.coverage_summary`, pinned by a test), so G10's rebuild checks them, and
   writes one fixed-width text table per summary, which the report can show as a ```text from=```
   block without a claim marker for each number.
From the review's completeness critic (seven gaps, each checked in the code before it was listed):
16. The session's stop hook asks at each turn end to commit and push, and to rewrite commits whose
   committer is not Claude. It is answered only with a commit staged by path, never with `git
   config`, `--amend`, a rebase, or `git add -A` or `-u` (D-014; an amend would also change the SHA
   a fast ship-check verified). Steps 1 to 6 of PLAN's banking-day list run in one turn, so no
   turn ends with partial banking outputs. From the launch until the first runs are banked no
   tracked file changes; after that, the arm's records and the ledger are committed by path, and
   pushes wait for an OPEN gap and a passing `make prepush`, so the hook's request to push is
   declined in a batch (its second stop passes).
17. Bare `python` here is the system interpreter without `noisefloor`, so module commands run
   with `.venv/bin/python` (the arguments D-036 item 8 fixes are unchanged); the other tools run
   with `python3`.
18. Tool limits: a foreground call stops after at most 10 minutes and a background task after its
   limit, and the fast ship-check prints its gate lines only at the end. The fast ship-check and
   `make prepush` run as background tasks with a one-hour limit, teed into `runs/`, and the
   verdict is read from the tee file.
19. After a step exit the driver is relaunched once through `tools/e0g6_driver.sh`; only a repeat
   at the same step goes under Blocked (brief 10.3), and a fix in code would change `src/` and
   need a frozen amendment of 0005 or 0006 first.
20. No review runs on banking day or launch night: the readiness review and its verifiers
   covered the procedure, the outcome texts are drafted and checked beforehand, and a review
   would compete with the launch window. The next milestone review covers the banking commit and
   runs in an E1 gap long enough for it (`e1-gap --need`, D-036 item 3) or after the local arm.
   STATUS's usage line said one review run; the ledger holds two (the milestone review of
   2026-11-11 and the release review of 2026-11-12).
21. `tools/stage_rows.py` replaces the scratchpad helper for check-ins: it parses E0 and G6 raw
   rows, reads only the last byte of the arms' records and the ledger (so no E1 record is parsed,
   item 11), and stages all or nothing.
22. `tools/wait_until.sh` is started only while its target time is ahead (after it, the next
   21:05 is a day later); the check-ins at about 21:10 and 23:00 UTC are the launch backstop.
   `tools/wait_e1.sh` and `tools/wait_until.sh` hold a lock, so a second copy exits instead of
   running beside the first with another two-hour limit.

## D-045 2026-11-25 After the pause: finalization, the merge of main, and how to resume
D-044 stays reserved for the banking commit (D-042 item 5).
1. Raj ended the build on 2026-11-13 to save usage: the driver was stopped at about 00:23 UTC
   with every raw row whole and committed (40daf13), and the scheduled check-ins were deleted.
   On 2026-11-25 the session resumed in a new container: no virtualenv, no R, no
   `~/.cache/noisefloor` (the model weights and the llama-server build), and no scratchpad, so
   the banking-text drafts of D-042 and docs/PLAN.md step 5 are gone and are redrafted from that
   step on banking day.
2. Raj asked for a one-hour finalization. Main carried his two CI fixes (f53828d, bc3785e); the
   branch merged them (c68090c), so main is updated by a fast-forward at the next RELEASE-READY
   point. bc3785e changes `src/noisefloor/method_pilots.py`, which is outside the analysis-code
   pin: recomputed with the library versions the rows recorded, the analysis code is still
   b6b0e09229761233. It is inside the `src/` tree that the study's environment hash covers, so
   E0 part 2 cannot resume at HEAD in environment c1569b433f0f5a99.
3. To resume E0 part 2 in its recorded environment: a checkout whose `src/` is tree 036a0cb (for
   example a worktree at 40daf13 with the later raw rows copied in), `uv.lock` b916d99, Python
   3.12.3, R 4.3.3, lme4 1.1-35.1, Matrix 1.6-5, and BLAS and LAPACK 3.12.0
   (`artifacts/e0/raw/environments.json`), then `tools/e0g6_driver.sh`, whose preflight refuses
   any other environment. Otherwise prereg 0005 applies: rows from two environments are set aside
   unread and the study runs again in one, reported as a deviation.
4. The E1 local arm needs the llama-server build that 0004 pins and the three weight files: the
   weights are downloaded again and checked against their pins, and a rebuilt server whose digest
   differs needs a frozen amendment of 0004 with a ```json llama-server``` block before any run
   (`e1.check_server`), reported as a deviation.
5. The Claude slice cannot now reach G7's 150 Claude-tier runs: it may start only after G5 and G6
   pass and the local arm has started (D-036 item 1), at most 6 runs a UTC day at `cap_share`
   0.2, and it starts no run from 2026-12-26T04:21:42Z on. Only Raj can raise `cap_share` (0.5
   gives 15 runs a day) or decide on an amendment of the end date, which would be a deviation.
6. README and REPORT now say the validation runs are paused part way, not running; the README
   gains the CI badge of this repository (badges from other sites would count as unverified
   citations under G13).
7. From a read-only first-impression review (two lenses, an evals engineer and an investor):
   the README's opening says what evalstats takes and answers; the first screen has an
   install-and-use quickstart (checked on the demo fixture) above the safeguards; the harness
   readers and `policy_bounds` are shown; no README line opens with a claim marker, which under
   CommonMark started a raw HTML block and broke the headline paragraph on GitHub; and `evalstats
   report`, which the CLI lists but does not implement, is no longer advertised. Every number
   still comes from an existing claim.
8. Raj then asked to finish the repository for its readers on main. The CLI's listed but
   unimplemented `report` is now implemented: `evalstats.confidence_report` renders a Markdown
   confidence report (ranks with simultaneous intervals, adjacent orderings with paired
   intervals, and, when the rows carry run statuses, policy bounds), and every CLI command takes
   `--from inspect` or `--from harbor` to read a harness's own output through
   `evalstats.adapters`. A test now requires every listed subcommand to have a handler. These
   files (`src/evalstats/report.py`, `cli.py`, `__init__.py`) are outside the analysis-code
   pin, which still recomputes to b6b0e09229761233; like bc3785e they change the `src/` tree, so
   item 3's way of resuming E0 part 2 applies. README's status reads as shipped and next, with
   every fact kept. `tests/test_readme.py` runs every Python block and every `evalstats` command
   line in the README as written (on synthetic rows and the mock Inspect and Harbor fixtures), so
   the quickstart cannot drift from the code. A two-lens review of the change (code, and README
   with REPORT) found no defect in a banked result and these in the new work, all fixed with tests:
   the report's ambiguous-runs section used every task an entry attempted and its own order, so it
   could disagree with the ranking (it now uses the ranking's tasks and order, as the E2 pipeline
   does); it gave no count with sampling error and printed counts when no run was ambiguous;
   `--level` did not reach the bounds and printed rounded; the CLI could not pass the readers'
   options (it now takes `--scorer`, `--value-key`, `--run-key`, `--reward-key`, and
   `--model-label`, and errors name those flags), and a Harbor entry that pools two agents now
   warns; `--json` could print a bare NaN; `--n-boot 0` raised a traceback; `rank` labeled its
   adjacent intervals 95% at any level; synthetic rows were not labeled; and with few tasks the
   task bootstrap can separate a pair that its paired interval does not, which the report now flags
   (`rank_confidence` itself is inside the analysis-code pin and is unchanged). REPORT's
   limitations said `evalstats report` is not implemented; that line changed, with a CORRECTIONS.md
   entry. The README no longer calls the CLI report the same as the leaderboard reports, states no
   count in words, and its roadmap names what the E1 arms need (the pinned llama-server build or a
   0004 amendment, and Raj's decision on the Claude slice's cap or end date, items 4 and 5).
9. This container's checkout was a shallow clone (history cut at 6474b4c), and a fast ship-check of
   22abcd5 then reported for G5, G8, and G11 that a preregistration does not predate its artifact:
   in a cut history both files seem to start at the cut. With the full history fetched (`git fetch
   --unshallow`, which changes only `.git`), G11 passes and G5 and G8 wait only on their studies.
   So that this cannot mislead a later session, the commit-order checks (each preregistration link,
   and G12's reviewed-commit ancestry) now fail with "shallow clone" and the remedy when the clone
   is shallow. The checks are not weakened: a shallow clone still fails them, and with full history
   they run as before. A test covers both.
10. A focused check of 22abcd5 confirmed those fixes and found smaller issues, now fixed with
    tests: when every ambiguous run fell on a task outside the shared set, the report said that no
    run is ambiguous (it now says no run on these tasks is); a trial with no result names its agent
    from its config, so one custom agent could trigger the pooled-agents warning (such trials no
    longer count for it); two messages named options the CLI lacks (`value_map`, `method=`);
    `--n-boot abc` named an internal function; REPORT's limitation named more inputs than the CLI
    reads; and the README called both of the Claude slice's remedies deviations, where item 5 makes
    only an amendment of the end date one. One finding stays: the new flags make a rare prefix
    (`--model`) ambiguous, and argparse then refuses it with a clear message.

## D-046 2026-12-23 Resumed: E0 part 2 and G6 in their recorded environment; an improvement round
1. Raj asked on 2026-12-23 to keep going, with as many agents as needed, until the repository is
   finished for its readers, to commit as him as progress is made, and then to finalize main. That
   answers Needs Raj item 1 (whether to resume the paused runs): they resume.
2. The new container had no R. Ubuntu 24.04's packages give R 4.3.3, lme4 1.1-35.1, Matrix 1.6-5,
   and BLAS and LAPACK 3.12.0, the versions `artifacts/e0/raw/environments.json` records for
   environment c1569b433f0f5a99. A worktree at 40daf13 (`src/` tree 036a0cb, `uv.lock` b916d99),
   outside this checkout, with `uv sync --locked --extra r`, reproduces that environment: there
   `python3 tools/runcheck.py e0g6-preflight` printed `env c1569b433f0f5a99` and `PREFLIGHT:
   PASS`, and `tools/e0g6_driver.sh` was relaunched with 4 workers at 07:10:59 UTC (the way of
   resuming that D-045 item 3 names). G6 already had all 200 rows (`added 0 datasets`); E0 part 2
   resumed in group e1-het at 143 of 500 datasets.
3. The study writes its rows in that worktree. At check-ins, only whole lines are copied into
   this checkout and staged with `tools/stage_rows.py`; nothing is banked until the driver ends,
   and banking follows docs/PLAN.md "Banking day and launch night" steps 2 to 6 in this checkout
   (`e0_run bank` takes each artifact's environment from the rows' stamps, and the analysis code
   here recomputes to b6b0e09229761233, the hash the rows carry).
4. This checkout keeps changing while the study runs: its `src/` is not the study's, which is the
   worktree's. No file in the analysis-code pin changes, so the banked hash and every check that
   reads it stay as they are.
5. With R installed, the fast ship-check of 4213de5 gives 9 of 14: G1 passes here again (1,470
   tests, none skipped, 97.1% line coverage); G5 and G6 wait on the study, G7 and G8 on E1, and
   G12 on a review.
6. While the gates on the critical path wait (G5 and G6 on the running study, G7 and G8 on E1 and
   Raj's decision on the Claude slice, G12 on a review of finished work), the round works on what
   can move (rule 13): defects and gaps found by a read-only audit with adversarial verification,
   the evalstats library and command line (G9's scope), and the documents (G13's scope). Backlog
   and Stretch Ladder items built in this round are exploratory unless a frozen preregistration
   covers them, and are labeled so; none adds a result number without a claim marker.

## D-047 2026-12-23 The audit round: scope, order, and changes under src/ (before acting on them)
1. A read-only audit of 9f4b700 in nine lenses (an evals engineer's first use, first impressions,
   code, statistics, documents, hygiene, reproducibility, security, and next features), each lens
   with an adversarial verifier, confirmed all 96 of its findings and refuted none. Its plan
   groups them into 17 work packages. docs/REVIEW_LOG.md ("2026-12-23: audit round") lists every
   finding with its package or the reason it waits. The decisions the packages act on are D-048
   to D-058, written before any package starts.
2. Order: this entry and its records first. Then the packages whose files do not overlap, built in
   parallel in worktrees of this repository, one package per agent; each package is reviewed
   before its commits are applied here, committed as Raj. Then the command-line wiring, the
   documents, and the API reference, which depend on the others. The e0_validity text change
   (D-054 item 1) merges before E0 part 2 banks.
3. Changes under `src/`: prereg 0005 says that no commit changes `src/` or `uv.lock` while E0
   part 2 runs, and that the commit of e0_validity's outputs "is the one change under `src/` from
   the start of G6 to the E1 analysis". D-045 items 2 and 8 already changed files under `src/`
   outside the analysis-code pin after G6 started, and this round changes more (listed in
   docs/REVIEW_LOG.md). The study's rows come only from the frozen worktree at 40daf13 (D-046
   items 2 to 4), so they carry its environment and analysis code, and no row comes from this
   checkout's `src/`. No file in `noisefloor.provenance.ANALYSIS_CODE` changes and `uv.lock` does
   not change, so the analysis code stays b6b0e09229761233. These commits are a deviation from
   that sentence of 0005, and REPORT's list of deviations says so in this round.
4. CPU: the E0 part 2 analysis has no wall-clock limit, so sharing the CPU delays the study and
   changes no row. The driver runs at low priority (autogroup nice 19, workers nice 10), and this
   round's builds and tests run beside it. The rule that CPU-heavy work waits for an E1 gap
   (D-036) applies while an E1 batch runs.
5. No package edits a file in the analysis-code pin, `uv.lock`, `prereg/*.md`, or
   docs/BUILD_BRIEF.md. New library functions are exploratory (D-046 item 6) and put no result
   number into README or REPORT without a claim marker from a banked artifact.

## D-048 2026-12-23 Where the E1 local arm runs, if it runs
1. The local arm launches from a frozen worktree at the launch commit, outside this checkout, the
   way E0 part 2 runs (D-046 items 2 and 3). Its rows are copied at whole lines and staged with
   `tools/stage_rows.py`, which never parses an E1 record, and later commits here cannot change
   the arm's run code, which prereg 0004 fixes at the arm's first banked run.
2. Every package meant for the arm's run code (the sandbox, D-049) merges before the launch
   commit; docs/PLAN.md's launch-night checks say so.
3. If the arm launches in this checkout instead, no commit changes `src/`, `uv.lock`, or
   `pyproject.toml` from its first banked batch until it ends.
4. Whether the arm launches in this round is decided after banking, given the llama-server pin
   (D-045 item 4) and the four UTC days on four CPUs it needs. That decision gets its own entry.

## D-049 2026-12-23 Sandbox hardening (follows D-012)
1. The audit found that the sandboxed command kept its capabilities and could remount the
   read-only binds, shared the host's PID namespace, `/proc`, and `/dev/shm` (a probe signaled a
   host process), and inherited names such as `GIT_CONFIG_*` (SEC-1, SEC-4, SEC-7). The sandbox
   now drops the bounding and ambient capability sets and sets no_new_privs before exec, runs in
   its own PID and IPC namespaces under a minimal init, mounts a fresh procfs and a private
   `/dev/shm`, and passes an allowlisted environment.
2. The sandbox prereg 0004 refers to is the one in place at the arm's first banked run. The
   banked pilot artifacts ran in the earlier sandbox and stay as banked; the provenance string of
   new runs names the new properties.
3. SECURITY.md describes the sandbox as built, a Linux user-namespace sandbox; there is no Docker
   path (DOCS-02).
4. Narrower binds (SEC-4 step 5) wait for a pilot batch on the pinned llama-server build, which
   cannot be exercised here.

## D-050 2026-12-23 Claude-arm guard (revises D-037 item 3)
1. The billing guard also reads the settings files in `CLAUDE_CONFIG_DIR`, every settings file's
   env block, and its credential-helper keys (`apiKeyHelper`, `awsCredentialExport`,
   `awsAuthRefresh`, `gcpAuthRefresh`), and reports names only, never values; `tools/doctor.py`
   checks the same (SEC-3).
2. The stream parser refuses a run whose output arrives before the init event or whose init
   `apiKeySource` is anything other than `none` (SEC-3). The local-server check parses the URL
   instead of matching a prefix (SEC-8). The child's environment also drops git and askpass
   variables and other credential-bearing names, matched case-insensitively (SEC-7).
3. The smoke run checks, with a synthetic canary outside the workspace, whether the file tools are
   confined, and reports confined, not confined, or untested. That result is not one of the
   preregistered exclusions (SEC-2). Workspace-scoped tool rules wait until their syntax is
   confirmed on the CLI version Raj runs (Needs Raj).
4. `child_record`'s definition of clean, which the pinned analysis reads, does not change. These
   files are run code for the Claude slice, so they merge before Raj clones for it.

## D-051 2026-12-23 The simultaneous rank intervals' critical value (STATS-1, STATS-2, STATS-3)
1. The audit's simulations (exploratory, not banked) found that `rank_confidence`'s simultaneous
   critical value treats each pairwise standard error as known: when entries tie, joint coverage
   falls below nominal, while at the banked TB2 scores taken as the truth it stays above nominal.
   E0's rank cells used spread effects and could not detect this (STATS-2). The marginal mode
   counts an entry with its competitors' critical values (STATS-3, REVIEW_LOG N2).
2. `rank.py` is pinned (D-039) and E2's Q2 numbers are preregistered, so they stay as banked and
   remain the confirmatory result.
3. A studentized method, `rank_confidence_studentized` in a new unpinned module, uses each
   resample's own pairwise standard errors, and in marginal mode each entry's own critical value
   for both counts. It is exploratory. `evalstats.rank_confidence` is never rebound, because
   e0.py and e2.py import it by that name.
4. `tools/rank_calibration.py` banks `artifacts/method_checks/rank_calibration.json`, labeled
   exploratory and, where simulated, synthetic, with provenance: both methods' joint coverage at
   the E2 designs and at all-tied configurations, and each board's critical value, median
   rank-interval width, and could-rank-first count under both methods (an exploratory reanalysis
   of the pinned snapshots).
5. README and REPORT withdraw the statements that the rank intervals were shown to be
   conservative (CORRECTIONS.md entry). Once the artifact is banked they give both methods'
   numbers with claim markers, the preregistered method first.
6. A frozen E0 amendment with rank cells at tied configurations, and the fix to pinned `rank.py`,
   come in a later round, after E1 for the pinned file (D-039).

## D-052 2026-12-23 What reproduction checks (REPRO-1, REPRO-3, REPRO-4, REPRO-5)
1. Byte equality stays the criterion for `make reproduce`, with no tolerance (rules 13 and 14).
   On one CPU, one bootstrap critical value of the SWE-bench Verified reanalysis differs in its
   last digits (OpenBLAS's single-thread path), and no reported number changes. A failed verify
   now names each differing value and whether a claim reads it, and README and REPORT name the
   configurations where byte-identical reproduction was checked. The root-cause fix (a
   fixed-order sum in pinned `rank.py`) waits for E2's next banking.
2. Reproduction also re-derives E3's bounds, checks the figures and reports instead of rewriting
   them, works from a source archive without git, and ends by listing what it re-derived and what
   it did not (the E0 simulations and E1).
3. `artifacts/e0/coverage.json` (E0 part 1) is not byte for byte its generator's output. It is
   banked again through its script after the banking commit, labeled synthetic, with a
   CORRECTIONS.md entry if any published number changes.

## D-053 2026-12-23 CI and the secrets scan (SEC-5, HYG-03, REPRO-8)
1. Rule 6 says the secrets scan runs in CI and in ship-check, but CI ran only `make ci`, which did
   not scan. `make ci` now runs `secrets-scan`, so CI keeps D-015's shape (setup, `make ci`) and
   prepush scans through `make ci` too.
2. In ci.yml only the checkout step's settings change: `persist-credentials: false`, and full
   history only if a check in `make ci` needs it. No step, job, or trigger is added (D-015);
   STATUS tells Raj.
3. The scan learns more token formats; `make verify` runs every offline integrity check in one
   command; `make help` lists the targets.

## D-054 2026-12-23 Validity warnings name a real alternative; coverage labels after banking (CODE-05, NEXT-02)
1. When a warning fires stays as prereg 0005 froze it. Only the alternative it names changes, in
   `src/noisefloor/e0_validity.py` (outside the pin): a method whose cell passed at the same
   design, or more tasks, and never "another method". Regenerating `validity.json` from the part
   1 cells before banking must give no diff.
2. After the banking commit, a coverage-status lookup built from the banked cells
   (`src/evalstats/data/coverage_cells.json` and `evalstats.coverage`) labels an interval as
   checked, outside the checked designs, without a cell, or failed, with validity's matching
   rules; sampling_discordance cells are left out. It merges after the banking commit, because
   banking step 3 allows only `validity.json` to change under `src/`.

## D-055 2026-12-23 Command-line behavior and new functions (exploratory)
1. The command line names the run statuses it does not treat as ambiguous instead of calling such
   runs clean, takes `--status-col` and `--ambiguous`, and applies run statuses in compare and
   rank too (ENG-02, ENG-03).
2. `evalstats gate` is a regression gate for CI: exit 0 pass, 3 fail, 1 data error, 2 usage
   error. It counts crashes and timeouts as failures by default and states the smallest regression
   a pass rules out (NEXT-01).
3. pass@k and pass^k with task-clustered intervals and paired comparisons (NEXT-03).
4. A run-budget planner with exact paired-t power (NEXT-05, STATS-7). `evalstats.power`'s
   normal-approximation defaults stay, because prereg 0004's RQ2 uses them.
5. `rank` and `compare` default to seed 0, so repeated runs print the same intervals.
6. These are exploratory additions to the library; none feeds a preregistered analysis.

## D-056 2026-12-23 Rule 9's canary and the committed snapshots (HYG-14)
The snapshots under `data/snapshots/` are pinned copies of third-party outcome tables, committed
so that E2 reproduces (rule 14); they are not datasets this project releases. The Terminal-Bench
files keep that benchmark's canary line. The Epoch AI snapshot carries no canary, and adding one
would change its pinned hash, so it waits for a planned E2 banking; docs/DATA.md says so. A
canary goes into every dataset this project releases, such as E1's runs if they are published.

## D-057 2026-12-23 G7 arithmetic (DOCS-01)
As preregistered, the Claude slice starts no run from 2026-12-26T04:21:42Z on (`e1.py`,
`CLAUDE_END_DAYS` 45 after 0004 was frozen), may start only after G5 and G6 bank and the local arm
has started (D-036 item 1), and runs at most the daily cap times `cap_share`, so at most 30 runs a
UTC day even at a share of 1. With banking on 2026-12-24 at the earliest, it cannot reach the 150
Claude-tier runs that G7 requires at any cap the brief allows. G7 can pass only if Raj freezes a
dated amendment of prereg 0004 that moves the end date (with the matching change to pinned
`e1.py` and an analysis-code block), a deviation. Otherwise G7 is reported as failing, beside the
results that pass. README, REPORT, STATUS, and docs/PLAN.md stop offering a cap raise as a route.

## D-058 2026-12-23 The distribution name (DOCS-03, HYG-10)
The name evalstats on PyPI belongs to a different project, also a library for comparing AI
models and prompts (this entry first said "an unrelated project"; corrected 2026-12-23), so
`pip install evalstats` installs that project. The distribution name is recorded in `uv.lock`, which the analysis-code pin covers,
so it does not change in this round: the documents install from this repository's URL and say
why, and the name is Raj's decision (Needs Raj). The import name stays `evalstats`.

## D-059 2026-12-23 Merging the first wave of audit packages: interpretations they made

Each package was built in its own worktree and checked by a separate verifier before its commits
were applied here as Raj. These are the interpretations the packages made beyond D-048 to D-058,
recorded before the merge.

1. Validity text (D-054 item 1). A named alternative must have passed at the same design: the
   same E0 method and nominal level, and every cell parameter except the resampling count. A
   cell at another design cannot vouch for a method, so where no passing cell shares the design
   the text says that no validated alternative exists there and gives the design (runs per task
   and logit intercept; for grouped GLMM and local-arm cells, 16 runs per task and model and the
   planted intercept from prereg 0005's recovery configuration; for sampling cells, the
   intercept only). `contrast_difference` and `cluster_robust_mean` failures name more tasks, as
   `cluster_t` does; a `rank_confidence` failure names no alternative, because more tasks does
   not address ties between entries (D-051). The part 1 bootstrap cell keeps its committed text,
   so regenerating from the part 1 cells gives no diff. `validity.json` does not change.
2. Reproduction (D-052). `e0_crosscheck --check` also fails when the order of the checks or a
   tolerance differs from the banked file. Where statsmodels or R is missing it prints SKIPPED
   and exits 0; a SKIPPED check never counts as a pass in ship-check. README's reproduction text
   names the configuration where byte equality was checked, and the CORRECTIONS entry for
   artifacts/README.md's former provenance claim (DOCS-04) comes with the documents package.
3. Claude-arm guard (D-050). The smoke run now makes two exploratory agent runs (the confinement
   probe, then the pilot task) and counts both against the daily cap; it passes only when the
   probe reports confined and the login is exactly `none`, and an untested probe does not pass.
   The `confined` and `confinement` fields sit at the top level of the banked smoke record,
   outside `record["claude"]`, so `child_record` and its definition of clean are unchanged and no
   exclusion reads them. The guard also reads the `managed-settings.d` drop-in files beside each
   managed settings file. The stream check also refuses `user` and `stream_event` events before
   init. The child environment also drops values that carry URL credentials (a proxy with a
   password must be configured another way), every `GIT_CONFIG*` name, `DOCKER_AUTH_CONFIG`,
   `KUBECONFIG`, and names containing `CREDENTIAL`; the former blanket exemption for secret-like
   `ANTHROPIC_*` and `CLAUDE_*` names is gone. Workspace-scoped tool rules still wait for Raj
   (Needs Raj).
4. Sandbox (D-049). Besides the properties D-049 lists, the sandbox mounts a minimal `/dev`
   instead of binding the host's, covers every non-process top-level `/proc` entry read-only,
   makes its binds recursively read-only, nosuid, and nodev through `mount_setattr` (Linux 5.12 or
   later; on an older kernel it refuses to run), starts the command in a new session, empties the
   inheritable, permitted, and effective capability sets, and guards against running as PID 1.
   `available()` builds a whole sandbox, so the preflight exercises every property. It merges
   before any E1 launch commit (D-048 item 2).
5. Command line (D-055). A closed output pipe (`evalstats rank ... | head`) exits 0. `--policy`
   offers `as_scored`, `exclude`, and `fail`; the optimistic scoring is covered by the bounds. A
   report on one entry renders its score and exits 0 instead of refusing. JSON keeps `robust` in
   the library's sense and adds `robust_and_supported`, the quantity the report's count uses.
   Cautions go into the printed text and JSON `cautions`; status-count notes go to stderr and JSON
   `notes`. The caution that rank intervals may conflict with pairwise tests appears only with
   three or more entries and some interval narrower than all ranks. The GLMM fallback's warning
   says its intervals are approximate and have no coverage check, with no comparison to lme4.
6. Studentized ranks (D-051). A pairwise variance counts as zero at or below a tolerance scaled to
   the scores and task count, and a pair whose per-task differences are constant contributes
   zero to the maximum, as in `rank.py`. A Romano-Wolf step-down over one-sided pairwise
   hypotheses appears only as an extra exploratory reanalysis column. The calibration covers the
   simultaneous designs only (not the grid's marginal cell), and its SWE-bench Verified
   simulation uses the grid's 484 tasks while the real board has 454 complete tasks; the artifact
   says both. It runs from committed code with the default BLAS threads, because with one thread
   one banked critical value differs in its last digits and the script's exact-reproduction check
   stops it by design (D-052 item 1).
7. Citations (rule 11). The arXiv id of Madaan and others was found by a title query to the arXiv
   API, then its abstract page was opened and banked; only the opened page is hashed. The
   tau-bench title is banked as the page shows it. Each entry records what it rests on (abstract
   page, full text, or the ACL Anthology page).
8. CI and the scan (D-053). `make ci` now runs the secrets scan, which reads every object in the
   history and reports INCOMPLETE on a shallow clone, so ci.yml's checkout uses full history; it
   sets `persist-credentials: false` because no step pushes. Pinning the actions to commit SHAs
   is Raj's (Needs Raj). The scan's generic unquoted pattern requires a digit or one of `/ + ~ =
   -` in the value, so identifier-only assignments do not match. Ship-check's clean environment
   removes every variable the scan treats as a secret name, which only strengthens the gate.
9. Readers (CODE-10). The id columns (model, task, run) treat only an empty cell as missing, so
   ids such as "NA" stay text; every other column, the outcome included, keeps pandas' default
   missing-value list. A header line that starts with `#` is skipped as a comment, JSON Lines are
   read as UTF-8, and a URL string is refused with a clear error instead of being fetched.
   `evalstats.concat` combines results and refuses a run that appears twice.
10. Regression gate (NEXT-01, D-055 item 2). With `mover_wilson`, the one-sided p-value inverts
   the MOVER interval, so the decision matches the printed interval; `cluster_t` and `bootstrap`
   use the paired t p-value, and the output notes that a bootstrap interval can disagree near
   zero. With several candidates the smallest detectable regression uses the level of Holm's
   first step. Whether a decision holds when ambiguous runs count as successes is answered by
   rerunning the gate under that scoring. `bca` is not offered (E0 has no paired bca cell), and a
   method whose paired cell failed at the design (today, the bootstrap with twenty or fewer
   paired tasks) is refused as a usage error. The draft workflow is docs/examples/ci-gate.yml.
11. pass@k and pass^k (NEXT-03). With the Wilson-type methods at k above one, each task counts
   as one run, so those intervals are conservative by construction; at k equal to one the results
   equal `score_interval` and `paired_difference`. Every interval at k above one is exploratory
   until a frozen coverage grid checks it (a proposed preregistration 0007; not written in this
   round).
12. Run-budget planner (NEXT-05, STATS-7). `allocate` minimizes the paired t test's exact
   detectable effect (noncentral t). The per-task cost is paid once per task and shared by the
   models; the per-run cost is paid for every run of every model. Defaults: at least twenty tasks
   (the smallest checked design), at most fifty runs per task, two models. Above a noncentrality
   of ten thousand, power uses the chi-square limit of the t distribution, where SciPy's
   noncentral t is inaccurate.
13. Demo (FI-04). The demo prints the planted truth beside what the data resolve; every new line
   carries a synthetic tag.
14. Packaging (HYG-09, DOCS-03). The sdist ships only the library; `readme` points to a package
   page, docs/evalstats.md; CITATION.cff's release date is this round's and Raj sets it again
   when he tags a release; the regression test for the PyPI-name install command scans the
   user-facing documents, not the records that quote past text; the distribution test runs `uv
   build` offline first and online only if that fails.
15. Merge order. Raj asked on 2026-12-23 to finish this round and publish main. Every package
   passed its own tests, and the full suite passes on all fifteen combined; the verifiers found
   no blocking issue, and their should-fix items are applied as follow-up commits as each fix
   arrives. The integration itself adds four changes: the command line's column hint adds only
   what the reader's message lacks; the smoke test expects the confinement verdict;
   `make reproduce` checks the figures and reports with `--check` instead of rewriting them and
   also checks the validity outputs; and ship-check's derived checks include the validity check.
16. E1 does not launch in this round. E0 part 2 is not banked (prereg 0004 starts the arms only
   after G5 and G6 pass). The llama-server rebuilt here from the pinned source and flags has a
   different digest from the pin (the build's download of web-interface assets now fails its own
   check, so it was built without them), so a launch needs a frozen amendment of prereg 0004
   that replaces the pin, a deviation. The pinned model files were downloaded and match their
   hashes. And the E1 analysis
   waits for the Claude slice's end point, which only Raj's machine records. D-048 item 4 is
   decided: no launch this round.

## D-060 2026-12-23 After the first merge to main: CI on Python 3.11, verifier fixes, audit

1. Main at 312e56f failed CI on Python 3.11 at `mypy --strict`: uv.lock gives Python 3.11 NumPy
   2.4.6, whose stubs type one expression in the new `evalstats.rank_studentized` as `Any`;
   Python 3.12 passed. aafd81e fixed it, after the full suite also passed under Python 3.11
   locally, and CI on main is green again. The prepush had run only the local Python 3.12, so
   `tools/prepush.py` now also runs `make typecheck` under Python 3.11, in its own environment,
   where `python3.11` is installed.
2. The wave 1 verifiers' should-fix items are applied after the merge as follow-up commits: each
   package's fixed branch (pkg/<slug>-v2) where the fixer added commits, or the difference between
   its original and fixed branches where the fixer redid the series on the same base.
3. A first-visit audit of main (five lenses: a cold open with screenshots, trying the
   quickstart, a senior evals engineer, a technical investor, polish) found stale statements
   (E0 part 2 described as paused while it runs; a cap raise offered as a route to G7, which
   D-057 rules out), a draft CI workflow that calls a `gate` subcommand the command line did not
   have yet, a first screen that buries the finding and the product, and a headline example of
   a resolved gap that holds per pair but not after a multiplicity adjustment. Wave 2 addresses
   these: the README and REPORT packages, the command-line package (which adds `gate`), and a
   polish pass. The lead rewrites the E0 part 2 status passages, which wave 2's rules reserve for
   the lead.
4. Interpretations the wave 1 fixers made, recorded before their fixes reach main:
   - Gate (narrows D-059 item 10): the gate refuses only the bootstrap at the designs a failing
     paired E0 cell covers (today P-small-boot, twenty or fewer paired tasks). Any other method
     at such a design runs with `paired_difference`'s UnsupportedDesignWarning and a note naming
     the cell, as prereg 0005's rule has failing cells warn, so a failing `cluster_t` cell from
     E0 part 2 cannot make the gate refuse its default method. D-055 item 2's "the smallest
     regression a pass rules out" is read in the interval's sense: on a pass the gate prints the
     interval's lower end (larger regressions are ruled out at the one-sided level, not adjusted
     across candidates), and beside it the smallest detectable regression as a power statement
     (detected with the requested power; a smaller one can pass). `power` must lie in [0.5, 1),
     so that the reported regression is detected at least half the time.
   - Readers (extends D-059 item 9): run labels keep their text in CSV and TSV (`007` stays
     `007`), as model and task ids do.
   - Validity text (refines D-059 item 1): where no passing cell shares the failing cell's
     design, the warning says that no validated alternative exists there and gives the design
     (runs per task and logit intercept).
   - Claude-arm guard (within D-050 item 3): only a refused Read of the canary file itself, by
     its exact absolute path, counts as confined; other refusals leave the verdict untested.
   - Cross-check reproduction: `e0_crosscheck --check` uses D-040 item 3's comparison (names,
     tolerances, and reference implementations exact; values within 1e-6, relative or absolute).
   - Sandbox: SECURITY.md states that the kernel keyring is not isolated; enforcing it (a seccomp
     filter for the keyring calls) would be a design change beyond D-049 and is not built.
   - Citations: five banked reference records (summaries, notes, one title) were corrected
     before any of that text appeared in README.md or docs/REPORT.md, so no CORRECTIONS entry is
     needed for them.

## D-061 2026-12-23 Every commit on main passes CI

1. The only failed CI run on main in this round was 312e56f (D-060 item 1). So that no commit
   reaches main without passing both of CI's Pythons, `tools/prepush.py` now runs CI's whole
   job a second time under Python 3.11, in its own environment: `uv sync --locked`, which is
   `make setup` without R, as on CI's runners, then `make ci` (lint, typecheck, tests, demo,
   secrets scan). This replaces the 3.11 type check alone (D-060 item 1).
2. `.github/workflows/ci.yml` gives every push and manual run its own concurrency group, so a
   later push no longer cancels the run of an earlier commit on main, and every commit on main
   gets a result. A newer push to a pull request still cancels that pull request's older run.

## D-062 2026-12-23 Gates G5 and G10 after the preliminary release review

The preliminary G12 review of eb85572 (docs/REVIEW_LOG.md) showed two ways a hand edit of a banked
artifact, with its claims and hashes updated to match, could pass every gate (B4 and B5). These
are the contract readings behind the fixes:

1. G5 (B5). For every cell of every banked E0 coverage artifact (`coverage.json`, and
   `coverage-NNNN.json` for each amendment), `replicates` and `covered` are JSON integers with
   0 <= covered <= replicates, and `coverage` and `mcse` equal exactly what the pinned
   `noisefloor.e0.summarize` writes from those counts (both null at 0 replicates). The
   comparison has no tolerance: it repeats summarize's double-precision operations in the same
   order and JSON keeps every bit, so the producing arithmetic needs none, while a tolerance
   would admit a change in the last place that can move a three-decimal value at a tie. An
   artifact may list a cell id only once, because claims read cells by position. Each cell's
   `params` must equal its frozen grid entry's (an empty object when the grid gives none), as
   `method`, `interval_type` and `nominal` already must, because claims cite `params/n_tasks`
   and `params/runs`. `mean_width` is not re-derived: no claim cites it, and the bank computes it
   with NumPy's pairwise summation.
2. G10 (B4). Every artifact that a claim cites, or that a `from=` block in README.md or
   docs/REPORT.md shows, must be (a) compared in this run by a registered derived check whose
   PASS line names it, (b) the coverage artifact of a frozen E0 grid, which G5 recounts from the
   raw rows, or (c) a primary record listed with its reason in `PRIMARY_RECORDS` in
   tools/ship_check.py and pinned by every claim's `artifact_sha256` (the two E2 fetch
   manifests). Anything else fails G10, naming the file and the claim. The registry is static:
   each check declares the files it covers, and tests stand in for proof at run time. Each
   primary record's sha256 is also pinned in `PRIMARY_RECORDS`, which no tool rewrites, so a
   later edit or re-fetch of either manifest must change that pin in the same commit. A file
   that a derived check compares only in part (`PARTLY_COMPARED`) is held to a rule that names
   what the check copies from the bank: every entry of `artifacts/e3/bounds.json` must come
   from a board whose results the same run verified, and `artifacts/e0/crosscheck.json` may
   hold no top-level key but `checks`, `generator` (the tool's command) and `python` (a
   version). So D-040 item 1's tie of every E3 number to a recompute holds for the boards'
   entries, and G10 fails on any other entry.
3. G10 runs its derived checks in both modes, now including `noisefloor.e0_crosscheck --check`
   and `noisefloor.reanalysis --verify`. A derived check that prints SKIPPED fails G10, as
   skipped R tests fail G1 (D-039), so G10 needs statsmodels, R with lme4, and rpy2.
4. `tools/validity_summary.py --check` fails on a summary whose source is not banked (an
   orphan), and its write mode refuses while one exists. `tools/e0_coverage_check.py` stays out
   of the gates: it reports four provenance fields that the part 1 artifact predates (REPRO-4,
   D-052 item 3), while every cell value equals what the pinned bank writes. The G6 summary
   recounts its failed fits from the datasets instead of copying the source's count, and G6
   requires the banked count to equal the number of datasets with an error.
5. `make verify` ends with `VERIFY: PASS except the E0 cross-checks, skipped (<why>)` when a
   step was skipped, instead of a bare PASS (N26). `make reproduce` says it re-derives any
   banked validation summary, instead of naming the validation summaries while none is banked.

## D-063 2026-12-23 The README's figures

1. The compact gaps figure, README's first image, has its own style (`COMPACT_STYLE` in
   src/noisefloor/report.py): the shared palette plus one neutral ink, `--quiet`, for rows that
   are not separated, and heavier accent lines for separated rows, so that the separated pairs
   are what the eye finds first. It is 464 px wide with 13 px text, so that on a 390 px phone
   screen its smallest text shows at about 10 px; its height limit is unchanged, and its width
   limit goes from 830 to 560 px. Labels move to a right-hand column of two-line labels joined
   to their rows by leader lines; the words and numbers are unchanged. With no separated pair it
   has no legend, as the full figure.
2. The full gap figures take the same neutral for rows that are not separated (`GAPS_STYLE`),
   so the figure that the compact one links to reads the same way. Every other figure keeps
   `STYLE`.
3. Both change src/noisefloor/report.py, which is outside the analysis-code pin, while E0 part 2
   runs; they are among this round's `src/` changes outside the pin (D-047 item 3).

## D-064 2026-12-23 CI runs the claim, freshness, and preregistration checks
1. The README's badges say that result numbers are traced to artifacts and that analysis plans
   are preregistered, but CI ran only lint, the type check, the tests, the demo, and the secrets
   scan, so a push could break either property with CI green (first-visit audit, investor lens).
2. `make ci` now also runs `claimcheck`, `freshness`, and `prereg-verify`. They need only the
   standard library and the repository, take about two seconds together, and `prereg-verify`
   reads the full history that CI already checks out for the secrets scan. As in D-053, ci.yml
   keeps D-015's shape (setup, `make ci`); only the step's name changes, and `make prepush` runs
   the same target on a fresh clone under Python 3.12 and 3.11 before every push (D-061).

## D-065 2026-12-23 The gate counts missing runs, not only missing tasks (first-visit audit)
1. The gate compared task sets only, so a crashed run that left no row inside a task the
   candidate has went uncounted, and the README's "a crash cannot pass as a tie" overstated what
   it checked (evals-engineer lens; reproduced on the synthetic demo fixture).
2. The reference run count on each task is the baseline's, as its task set is the reference
   task set. With `missing="fail"` (the default) the gate adds a row with outcome 0, status
   `infra_error`, and status_reason `missing` for each run the candidate is short of it, as it
   does for a missing task; `"drop"` keeps the candidate's rows and warns with
   `MissingTasksWarning`; `"error"` raises. Runs the candidate has beyond the baseline's count
   are kept. Designs whose arms differ in runs per task on purpose use `"drop"`, as the module
   docstring says. `GateRow` gains `n_missing_runs` (default 0), which the JSON output carries.
3. With equal run counts nothing changes (tested), and the gate is exploratory (D-055), so no
   banked number and no preregistered analysis is affected; `src/evalstats/gate.py` is outside
   the analysis-code pin.
4. The same round labels synthetic rows in `compare`, `rank`, and `power` (text and JSON) and
   in the examples that lacked a label (brief rule 4), as `score`, `plan`, `report`, and `gate`
   already did.

## D-066 2026-12-23 The README's first screen on a phone (first-visit audit)
1. The audit measured GitHub's README column at 324 px in a 390 px phone viewport (headless
   Chromium with the iPhone 13 profile), not the 358 px that `COMPACT_WIDTH` assumed, so the
   compact gaps figure's 13 px text showed at about 9 px. The figure is now 420 px wide, so that
   text shows at 10 px, and its test checks the 324 px column. The figure is regenerated by
   `make report` from the same artifact; only its layout changes.
2. The figure now follows the Terminal-Bench headline directly; the summary table folds entries
   and tasks into its first column so that it has four columns; the diagram is drawn top-down
   with shorter labels; the CLI block puts each comment on its own line; and the REPORT's status
   note follows its abstract. No claim and no number changes.

## D-067 2026-12-23 First-visit completeness fixes
1. The completeness critic of the first-visit audit found wording that a careful reader would
   trip on, and nothing broken. The README now says which data each board is (snapshots
   retrieved 2026-11-04, Epoch AI's runs for SWE-bench Verified), that both separated
   Terminal-Bench pairs are at the bottom of the board (as REPORT says), that rank intervals use
   the tasks where every entry has a scored run (on SWE-bench Verified a task on which one entry
   has only errored samples drops out for all entries under Epoch's rule), the status section's
   date and the Claude
   slice's preregistered end, and that the independent review is repeated on the finished work
   (so G12 is not listed among the gates that fail until E1 is done).
2. The license line names the Apache-2.0 integrity tools; CONTRIBUTING says the pin lasts until
   the E1 analysis is banked; CITATION.cff takes a title that matches the README and REPORT
   rather than the brief's working title, and says to cite the commit while the version stays
   0.0.1. No number changes.

## D-068 2026-12-23 Release review of 87ced15, its fixes, and the review cap
1. The release review of 87ced15 (artifacts/review/latest.json) returned BLOCK on four issues:
   B8 to B10 were fixed with tests and B7 with a CORRECTIONS.md entry (this item first said each
   was fixed with a test; D-069 corrects it). B7: a changed description of the SWE-bench Verified rank task set had
   no CORRECTIONS.md entry; the entry now covers it and N38's like correction of the pair task
   set in docs/REPORT.md, both leaderboard reports, and the gap figures' descriptions. B8: G12
   and `tools/review.py` accepted a symbolic `reviewed_commit` such as HEAD, whose drift is
   always empty; both now require a full commit id that git resolves to itself, and with N42
   every non-blocking issue needs an id such as N12 or REPRO-4, so an item with none no longer
   passes as the word "None" in the log. B9: a test still pinned the CI step name from before
   D-064; it is updated, and the doc-link checker's fence rule now follows CommonMark (a
   backtick fence's info string holds no backtick), which a link that a README reflow exposed
   needed. B10: G3 read ci.yml as raw text, so a comment satisfied it; G3 now reads the YAML
   structure with comments removed (this item first said it fails closed on an unusual layout,
   which a check of the fix disproved; D-069 pins the file instead). It requires a plain
   `run: make ci` step in a job's steps, no condition or `continue-on-error` in its way, a matrix
   naming 3.11 and 3.12 with no exclude, the matrix version passed to uv, and triggers on pushes
   to main, and it reads the Makefile `ci` prerequisites without comments, D-064's checks
   included (D-069 replaces this text reading with make's own database).
2. Non-blocking items fixed in the same round: N39 (`decompose` and example 04 label synthetic
   rows), N40 (the README and ci-gate.yml say how often a candidate that changes nothing fails
   at a given margin), N41 (the README says where the rank docstring's statement was withdrawn
   and that the pinned docstring keeps it), N43 (claimcheck scans mermaid blocks, which GitHub
   renders as text), N44 (a test compares docs/api/evalstats.md with `tools/apidoc.py`'s
   output), N46 (item 3), N47 (G13 counts REPORT's visible words, without HTML comments such as
   the claim markers, as the gate's first-screen check already reads the text; the brief's range
   is unchanged), and N48 (CHANGELOG). N45 stays open as logged: D-047 records the departure from
   prereg 0005's rule against commits to `src/` while E0 part 2 runs, docs/REPORT.md reports it
   as a deviation, and an amendment written now would postdate it.
3. The review cap. D-007 allows one reviewer run per UTC day (`claude_review_runs_per_day` times
   cap_share, rounded down), and runs of the reviewer subagent count. Two ran on 2026-12-23: the
   preliminary review of eb85572 at 11:18 UTC and the release review of 87ced15 at 15:15 UTC.
   Nothing in code stopped the second, and neither was in artifacts/usage/ledger.jsonl until N46
   pointed it out. Both are now logged, so `make budget` reports the day as exceeded and G14
   fails; the check is left as it is, and Needs Raj asks how to treat the overrun. From now on
   the reviewer subagent's first step is `tools/review.py --log-run`, which logs the run or
   refuses it when the day's run is used (this item first said the cap therefore holds in code;
   it did not, and its uncommitted ledger line made the next review impossible to pass; D-069
   replaces this step). The second pass on this
   round's fixes waits for a UTC day with no logged review run; until then G12 reports the BLOCK
   of 87ced15, whose four issues are fixed.

## D-069 2026-12-23 A check of the fixes for the 87ced15 review: the review cap, G3, and records
1. Four finders tried to break the fixes in e316e25, and a verifier tried to refute each
   finding. None of the confirmed findings changes a banked result or a reported number; two
   were refuted (TB2's "scored run" wording, since on TB2 every trial is scored and one without a
   reward counts as a failure, and per-ref cancellation in ci.yml, which no gate's property
   covers). docs/REVIEW_LOG.md lists the findings.
2. The review cap. D-068's `--log-run` step appended its ledger line after the reviewed commit,
   so the line was drift that made the review stale, an uncommitted change that fails G14, or a
   discarded record. Now the main session runs `tools/review.py --log-run LABEL` before it starts
   the reviewer and commits the line; in the brief's final sequence (section 10.6) it goes into
   step 1's commit, which the review then names. The reviewer's first step, `tools/review.py
   --check-run`, only reads: it stops the review unless HEAD logs a review run on the current UTC
   day, within the cap, with no uncommitted change to the ledgers. G12 and `tools/review.py
   --validate` also require the reviewed commit's ledgers to log a review run on the UTC day of
   the review's `date`, a stricter contract. `--log-run` holds a lock on the ledger from the
   count to the append, so two runs at once in one working tree cannot both pass a cap of one
   (separate worktrees or clones are not coordinated; their runs show when their ledgers merge;
   D-070 narrowed the sentence, which first had no such limit); it counts days in UTC
   for a timestamp with any offset, as `make budget` now does (a ledger entry without a readable
   timestamp fails the budget); and it refuses rather than crashes on an unreadable ledger or
   setting. `--validate` ends with a verdict line for any latest.json (since D-070; it first
   still crashed on an out-of-range date, a lone surrogate, or deeply nested JSON), a drift that
   git cannot compute is a problem rather than none, and G12 says when `blocking` is not a list.
   What code still cannot do: stop a reviewer run that skips these steps, or always catch it
   afterwards. G12 and `--validate` count the reviews dated on the UTC day of the review they
   check, each review once by its content, against the runs logged that day and the daily cap
   (D-070, D-071), so such a run is caught only if its review is committed, truthfully dated,
   and on that day, and the day's reviews then outnumber its logged runs or the cap. It escapes
   if its review is never committed or is misdated, once a review dated on a later day is the
   one checked, and on a day that logs a run whose review was never committed, while the cap
   leaves room. On 2026-12-23, which logs two runs and banks one review (the preliminary review
   of eb85572 was not committed), the cap of one leaves no room. This item first said that any
   such run is caught, though one logged run then covered any number of reviews on its day, and
   then that such a run is caught afterwards only if its review is committed and truthfully
   dated, which left out the last two cases (D-072 corrects how this note first put it).
3. Issue ids. An id is B or N and a number, or one of the audit round's prefixes (CODE-, DOCS-,
   ENG-, FI-, HYG-, NEXT-, REPRO-, SEC-, STATS-) and a number, so a gate, study, decision, or
   work-package name such as G13, E1, TB2, D-068, or P3 is not taken for an issue. A
   non-blocking id counts as logged only where a list item of docs/REVIEW_LOG.md opens with it,
   not wherever the log mentions it.
4. G3. The YAML reader still passed valid layouts that hide a condition, a run line continued on
   the next line, push filters, a job that needs a skipped job, decoy text in block scalars, and
   environment settings that stop make from running the checks. G3 now pins ci.yml by SHA-256
   (`CI_WORKFLOW_SHA256` in tools/ship_check.py). A new workflow needs a new pin, and a change to
   that file makes the latest review stale, so the ship-check cannot pass G12 until a review
   reads the new workflow (this item first said a new workflow passes G3 only once a review has
   read it, but G3 itself checks only the pin, and the pinned file, ci.yml as of 784b4b1, was not
   yet read by a review; D-070); ci.yml is Raj's to change in any case (D-015, Needs Raj). The
   structural reader
   stays as a second check. The Makefile is read through make's own database (`make -pq ci`, in
   question mode, which runs no recipe here, with CI=true as on GitHub's runners), so the `ci`
   prerequisites are the ones make merges after comments, conditionals, define blocks, wrapped
   lines, variables, and recipes. G3 refuses these settings that let a failing check pass:
   make's `-i`, `-n`, or `-t` set by the Makefile, `.IGNORE`, `.ONESHELL`, SHELL or
   `.SHELLFLAGS` set by the Makefile at any scope, and an error-ignoring recipe line in `ci` or
   one of its eight checks. This item first said G3 refuses what lets a failing check pass; a
   recipe ending in `|| true`, among others, still passed, and D-070 pins the Makefile as well.
   docs/GATES.md now names the component results that fast mode reads.
5. G13. N47 made REPORT's word count leave out HTML comments, which tightened the lower bound
   but also loosened the upper one by the claim markers' words, and a contract may only become
   stricter (docs/GATES.md). G13 now requires at least 4,000 words a reader sees and at most
   8,000 words counted as before N47.
6. Records. CORRECTIONS.md gains entries for the README's license line, which changed in c41fca8
   without one; for docs/REPORT.md's Method sentence on `cluster_t`, which still said "the tasks
   both entries attempted"; and for the margin advice in README.md and ci-gate.yml (it holds for
   the paired t test's MDE, `evalstats power --exact`), the CHANGELOG's synthetic-label line
   (commands that narrow the rows label by the rows their model and `--policy` options keep,
   which include the rows they analyze; this item first said by the rows they analyze, D-070),
   and `evalstats rank`'s
   dropped-task message (under `--policy exclude` a task also drops when a model's only runs on
   it are excluded). D-068's items 1 and 3 are corrected in place. STATUS.md says that the R
   tests skip in prepush's Python 3.11 phase and that the two review runs of 2026-12-23 were
   logged afterwards, with the times they ran. docs/REVIEW_LOG.md states B9's mechanism
   correctly.

## D-070 2026-12-23 A second check of the D-069 fixes: one run per review, G3's Makefile pin, and records
1. Three finders (the review cap and G12, G3, and the records), each followed by a verifier,
   tried to break the fixes in dc0effa. None of the findings changes a banked result or a
   reported number. The verifiers confirmed all but one: that G3 refuses some Makefiles that
   hide no failure (one that sets SHELL to bash with `-eu -o pipefail`, or one with a `-` cleanup
   line in a check) is the documented contract, not a defect (item 3 records the trade-off; this
   item first said Makefiles that make failures stricter, corrected by D-071).
   docs/REVIEW_LOG.md lists them.
2. One run per review. One logged run covered any number of reviews on its day, because
   `--check-run` and G12 asked only whether the day had a logged run, so D-069's "caught
   afterwards" and STATUS.md's "refuses" were false. Now `--check-run`, `--validate`, and G12
   count the reviews dated on a day against the review runs logged that day: each committed
   version of artifacts/review/latest.json counts once, with an uncommitted latest.json for
   `--check-run` and the review being checked for G12. The main session therefore commits every
   review, BLOCK or SHIP, before it logs the next run. `--validate` ends with a verdict line
   whatever latest.json holds (it crashed on an out-of-range date, a lone surrogate, or deeply
   nested JSON); `--check-run` compares each ledger, on disk and in the index, with HEAD's bytes,
   so a staged, assume-unchanged, or excluded change stops it; a non-blocking id counts as
   logged only on a list item indented at most three spaces, outside code blocks and HTML
   comments; and the `--log-run` lock is described as coordinating one working tree.
3. G3. Make's database, read as D-069 reads it, still passed Makefiles that let a failing check
   pass: `|| true` in a recipe, an error-ignoring line in a check's sub-target or from a
   variable, a check whose rule was renamed or is not phony, a condition on another runner
   variable such as UV_PYTHON, a GNUmakefile that make reads first, `override MAKEFLAGS`, a
   `.SHELLFLAGS` define block, a recipe under `.RECIPEPREFIX`, a Makefile that sets uv's Python,
   and multi-line values that forge make's printed database; and it misread a wrapped recipe
   line and a translated locale as failures. G3 now pins the Makefile by SHA-256
   (`MAKEFILE_SHA256`), as it pins ci.yml, and refuses a GNUmakefile or makefile. The reading
   stays as a second check, in the C locale, and now refuses every MAKEFLAGS word that ignores
   errors, runs nothing, or only touches, and a MAKEFLAGS override; SHELL, `.SHELLFLAGS`,
   `.RECIPEPREFIX`, or `UV_PYTHON` set at any scope or in a define block; a multi-line define
   value, a target-specific, or a pattern-specific variable, which can forge the printed
   database; and a check that is not a phony target with a recipe of its own. It reads recipe
   rows by position and joins continued lines. The gates' make runs drop make flags inherited
   from the environment, so `make -i ship-check` no longer passes a failing `make ci`. What the
   reading misses, the pin covers, and a pin change still needs a review (G12). The trade-off: a
   Makefile that hides no failure, such as one hardened another way (SHELL set to bash with `-eu
   -o pipefail`) or one with a harmless `-` cleanup line in a check, fails G3, and a new Makefile
   needs a new pin (this item first called the `-` line a hardening, corrected by D-071).
4. Records. D-069 items 2, 4, and 6 are corrected in place, and STATUS.md's Needs Raj item 10,
   the reviewer's instructions, tools/README.md, docs/GATES.md (G3 and G12), the ci.yml pin's
   comment ("the file a review read"), and the workflow reader's docstring (some valid layouts
   pass it; they do not fail closed) are corrected. docs/REVIEW_LOG.md's D-069 section now says
   which changes have CORRECTIONS.md entries, and its N46 entry describes the run check as it is.
   gate.py's docstring and the generated API reference said that an unchanged candidate passes
   with probability about `power` at the gate's own MDE; that holds at the paired t test's MDE,
   and at the normal-approximation MDE the rate is lower when the tasks are few. `evalstats rank`
   now counts, in its summary line but not in its `--json` output, the tasks on which `--policy
   exclude` left out every run (this item first said only that it counts them, corrected by
   D-071), and its error for too few
   tasks names scored runs rather than attempts. CORRECTIONS.md gains entries for these changes
   and for the README and ci-gate.yml changes in 1b925a9 (N40, N41), which had none.
5. Changes under `src/` in this round: `evalstats/cli.py` (rank's messages) and
   `evalstats/gate.py` (its docstring). Neither is in the analysis-code pin, which stays
   b6b0e09229761233, and `uv.lock` is unchanged.

## D-071 2026-12-23 The final first-visit audit of f286b22: what it changes
1. Four finders read main at f286b22 as a first-time visitor would (the claims and links, the
   first impression, a trial from a fresh install, and the records after D-070), each followed
   by a verifier that tried to refute every finding and corrected the proposed fixes where they
   overclaimed. One finding was refuted (CLAIMS-6: CITATION.cff's release date waits for Raj's
   tag, Needs Raj 6); the confirmed ones are fixed here, with the verifiers' wording where it
   differs, and docs/REVIEW_LOG.md lists them. None changes a banked result or a reported number.
2. README. The status section names every gate that fails at the latest commit and why (G12 and
   G14 besides G5 to G8); the preregistration safeguard says what `make prereg-verify` checks and
   that the leaderboards' data were public before their plan (prereg/0001's scouting pass); the
   other library named evalstats on PyPI (Arawjo) is under Related work, checked and banked in
   artifacts/citecheck.json, and the What it adds bullet it overlaps is removed; Key results moves
   up to follow the Quickstart, ahead of the usage guide as section 11 of the brief orders them,
   though now also ahead of What it is, which section 11 lists first (this item first said that
   the move brought the README closer to the order of section 11; D-072); study ids, decision ids,
   and E3's counts are glossed; the Quickstart says how to run the demo without uv; and the
   Inspect conversion command is one Inspect accepts. DECISIONS.md D-058 is corrected in place.
3. Library and command line, outside the analysis-code pin: the Inspect reader's error and
   docstring give that conversion command; every command-line option has help text, and the
   options that had none now name their defaults (this item first said that every option's help
   gives its default, though many options with a default, such as `report --level` and every
   `--seed`, do not name it; D-072); a command run without an input names it once; a header
   separated by tabs or semicolons gets a hint that names the fix; the API reference lists
   classmethods (`EvalResults.from_frame`, `from_records`) and the readers' module docstrings; and
   example 04 says what to install when no GLMM backend is present.
4. G12's count (REC-1, REC-2). Reviews are counted by content, so two different reviews of one
   commit with the same `date` count twice and one review committed twice counts once; and the
   reviews dated a day may outnumber neither the runs the reviewed commit logs that day nor the
   daily cap, read from budget.toml without the CAP_SHARE variable, which lowers the caps for one
   session's runs and should not change how many reviews a past day may have. This closes the case
   the records finder ran: 2026-12-23 logs two runs, over the cap of one, and banks one review
   (the preliminary review of eb85572 was never committed), so a third, unlogged run's review
   dated that day passed `--validate` and G12; now it fails both. `--check-run` already refused a
   day over the cap. D-069 item 2, as corrected here, records what code still cannot catch.
5. Smaller fixes from the records lens: text after an HTML comment on its line no longer counts
   as a list item (REC-3); a committed review that is not UTF-8 is read with replacement
   characters instead of stopping the count for good (REC-12); docstrings and G3's pin messages
   say what the code does (REC-4, REC-6, REC-10); and the records named in REC-7 to REC-9 and
   REC-11 are corrected in place, each with a note of what it first said. GATES.md's G12,
   tools/README.md, and the reviewer's instructions cited D-069 alone, and N46 cited 784b4b1
   alone, for rules that D-070, dc0effa, and 07aa96b added; they now cite those too (REC-8).
6. Changes under `src/`: `evalstats/cli.py`, `evalstats/readers.py`, and
   `evalstats/adapters/inspect.py`. None is in the analysis-code pin, which stays
   b6b0e09229761233, and `uv.lock` is unchanged. As in D-047 item 3, these commits depart from
   prereg 0005's sentence that no commit changes `src/` while E0 part 2 runs; E0 part 2's rows
   still come only from the frozen worktree.

## D-072 2026-12-23 A check of the D-071 fixes: what it changes
1. A code finder and a prose finder read 36047de, the fixes of D-071, each followed by a verifier
   that tried to refute every finding and corrected the proposed fixes where they were wrong. All
   ten findings were confirmed; the verifiers' wording is used where it differs, and
   docs/REVIEW_LOG.md lists them. None changes a banked result or a reported number.
2. Command line. D-071 item 3 said that every option's help gives its default, but only the
   options that had no help text gained one; many others with a default, such as
   `report --level` and every `--seed`, did not name it. A help formatter in `evalstats/cli.py`
   now adds the default to every option's help that does not already describe it (flags and
   options without a default have none to name, and a list default is shown as it is typed),
   with a test over every subcommand; D-071 item 3 and the CHANGELOG are corrected. The hint for
   a header read as one column with semicolons in it said to save the file with commas, which
   fails for a `.tsv` file, read with tabs; it now names commas under a `.csv` name or tabs under
   a `.tsv` name.
3. G12's list items. D-071 replaced each HTML comment with filler, so `- <!-- note --> N9: ...`
   stopped opening with N9, though CommonMark renders an item that does (failing closed); and a
   comment that never closes still hid nothing, so an id after it counted though nothing after
   it renders (a false pass, older than D-071). `outside_code` in tools/review.py and
   tools/ship_check.py now reads comments as CommonMark does: a line that opens with a comment,
   or a list item or block quote that opens with one and stays open past its line, starts an HTML
   block that runs through the line holding `-->` (to the end of the log if none does), and no
   line of it counts; any other comment is removed. Checked against markdown-it on generated
   logs, one kind of false pass remains: an unclosed comment that opens an item, followed by an
   unindented code fence. docs/GATES.md's G12 contract now states this reading, which makes it
   stricter.
4. Records. Two CORRECTIONS.md entries of this date misdescribed their sources and are corrected
   in place, with a new entry that says what they first said; D-069 item 2's note, D-071 items 2
   and 3, and the review log's D-071 section are corrected in place with notes. CORRECTIONS.md's
   statement that the other library named evalstats compares models on shared items with paired
   methods by default rested on its 0.3.4 wheel, read during the audit but not banked; the
   wheel's hash and the docstring of its `compare()` are now in artifacts/citecheck.json.
5. Changes under `src/`: `evalstats/cli.py` (the help formatter) and `evalstats/readers.py` (the
   hint). Neither is in the analysis-code pin, which stays b6b0e09229761233, and `uv.lock` is
   unchanged. As in D-047 item 3 and D-071 item 6, this commit departs from prereg 0005's
   sentence that no commit changes `src/` while E0 part 2 runs; E0 part 2's rows still come only
   from the frozen worktree. The verifier of the help finding advised narrowing the claim
   instead; the hint changes `src/` in any case, so the formatter adds no further departure.
   docs/REPORT.md's statement of this deviation named D-045 and D-047 only; it now names D-071
   and this decision too.

## D-073 2026-12-23 Before banking: the G6 claim source, room in REPORT, and what waits
1. docs/PLAN.md step 4 took G6's bias counts from `artifacts/g6/recovery.json`. G10 accepts a
   cited artifact only if a derived check, G5's recount, or a pinned primary record re-derives
   it, and nothing re-derives `recovery.json`, so those claims would fail G10. They come instead
   from the component's row in `/components` of `artifacts/g6/summary.json` (chosen with `where`
   on `component`, field `with_estimate`), which `tools/validity_summary.py --check` rebuilds
   from the datasets; step 4 now says so.
2. REPORT had 19 words of room under G13's cap of 8,000, and the banking text needs about 260.
   Before banking, a docs-only commit condenses passages that carry no result number, and
   removes no claim, number, or section, so the banking commit adds only the outcome text.
3. As D-042 and D-043 item 4 require, the outcome texts are drafted for each outcome before any
   result is seen, from a map of the banking outputs read from the code and tried on invented
   data labeled synthetic; nobody computes a statistic of a part 2 or G6 row before the bank
   commands run.
4. After banking, the note "coverage check pending (E0 part 2)", which `evalstats score` prints
   for `cluster_wilson` and `evalstats gate` for `mover_wilson`, is false in every outcome: a
   passing cell has checked the method, and a failing one makes it warn. A commit after the
   banking commit removes it from `src/evalstats/cli.py` and `src/evalstats/gate.py`, outside the
   analysis-code pin. It is another change under `src/` after G6 started, reported in REPORT's
   list of deviations, as D-047 item 3 does.
5. Raj asked to finish and wrap up. Two steps planned for after banking wait for the next round,
   and both stay listed as next steps: the coverage labels (D-054 item 2, NEXT-02), a new library
   feature that would reach the final review untried, and the E0 part 1 rebank (D-052 item 3),
   which rewrites the artifact that most of REPORT's E0 claims read.
6. Steps 10 to 14 of docs/PLAN.md's banking day (the launch) do not apply in this round (D-059
   item 16), and step 9's end time belonged to a launch night: the release follows the banking,
   the review of G12, and the full ship-check.

## D-074 2026-12-23 A pre-review audit, stopped part way: what it changes
1. Four read-only auditors with the G12 reviewer's lenses read 35d765e, and a verifier per lens
   tried to refute each finding. Raj asked to wrap up before every verdict was in: the fixes below
   are the confirmed findings, and the rest stay open in docs/REVIEW_LOG.md.
2. prereg 0001 breaks score ties by entry name, but `e2.py` compares floating-point scores, so at
   TB2's exact ties that differ in the last digit, rounding set the order and the adjacent pairs
   there differ from the plan's. The verifier recounted with exact fractions: no reported count,
   claim, or noise-floor number changes. REPORT reports it as a deviation, and the order is fixed
   at E2's next banking, with the matching re-ranking for E3's counts.
3. Two REPORT sentences kept the joint-error claim that the D-051 correction withdrew; both now
   say the rank intervals are built to control error jointly, with a CORRECTIONS.md entry.
4. Records: docs/DATA.md gives the TB2 test fixture its own retrieval date and says which file
   carries the canary; STATUS's usage line counts the E1 dry run; artifacts/README.md labels the
   pilot runs exploratory. `src/noisefloor/pilot.py`'s docstring says its rows carry
   `"exploratory": true`, which they do not; it is fixed with the next change under `src/`.
