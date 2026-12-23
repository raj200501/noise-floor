goal_turn: 8
STATE: ACTIVE

# Status

Updated 2026-12-23 09:20 UTC, goal_turn 8 (Raj asked on 2026-12-23 to resume the paused runs and
finish the repository for its readers, D-046). History is in docs/LOG.md.

## Gates

Last full ship-check (counts) at d2d0bca: SHIP-CHECK: FAIL 9/14. A fast ship-check (does not
count) of 4213de5 on 2026-12-23 also gives 9/14: with R installed in this container, G1 passes
again (1,470 tests, none skipped, 97.1% line coverage); G5 and G6 wait on their studies (running
again since 07:10 UTC), G7 and G8 on E1, and G12 on a review of the finished work. G7 cannot pass
as preregistered (D-057).

| Gate | Status | Evidence / next step |
|------|--------|----------------------|
| G1 Build and tests | PASS | fresh clone: setup ok, 1,470 tests pass with none skipped, line coverage 97.1% |
| G2 Static quality | PASS | ruff, ruff format, mypy --strict clean; every `type: ignore` has a reason |
| G3 CI parity | PASS | ci.yml runs `make ci` on 3.11 and 3.12; `make prepush` passes before every push |
| G4 Offline demo | PASS | runs in a network namespace in seconds, matches golden |
| G5 Library validity | FAIL | part 1 passes; E0 part 2 (0005) resumed 2026-12-23 in its recorded environment (a worktree at 40daf13, D-046), group e1-het at 169 of 500 at 08:30 UTC; banked when the driver ends |
| G6 Orchestrator validity | FAIL | 0006 frozen; all 200 rows written in one environment from a clean `src/`; banked with E0 part 2 |
| G7 Factorial study | FAIL | 0004 frozen; local arm after G5 and G6 pass (needs the pinned llama-server build or a 0004 amendment, D-045); the Claude slice ends 2026-12-26T04:21:42Z and cannot reach 150 runs at any allowed cap, so G7 passes only with an end-date amendment by Raj, a deviation (D-057) |
| G8 Leaderboards and bounds | FAIL | E2 and both reports done; E3 on E1 comes with the E1 analysis, after the Claude slice ends |
| G9 Library shipped | PASS | wheel installs in a clean venv; 5 examples run; API reference generated |
| G10 Claim integrity | PASS | README and REPORT pass claimcheck and freshness (267 claims); derived artifacts reproduce |
| G11 Preregistration integrity | PASS | 6 preregistrations frozen, artifacts predated by them |
| G12 Independent review | FAIL | release review of d9d04b2: BLOCK on B3, fixed (D-041); next review a later UTC day (one a day) |
| G13 Documentation | PASS | README per section 11; REPORT within the word range with all sections; 24 references verified |
| G14 Hygiene | PASS | secrets-scan clean; cash_usd = 0, caps respected; tree clean |

## Now

Raj asked on 2026-12-23 to keep going until the repository is finished for its readers (D-046).
E0 part 2 runs in a worktree at 40daf13 that reproduces environment c1569b433f0f5a99 (driver
resumed 07:10:59 UTC, 4 workers, group e1-het); rows are copied here at check-ins and nothing is
banked before the driver ends. A read-only audit in nine lenses, each with an adversarial
verifier, confirmed 96 findings and refuted none; docs/REVIEW_LOG.md lists each with its work
package, and D-047 to D-058 record the decisions the packages act on. No package changes a file
in the analysis-code pin; the changes under `src/` outside it are a reported deviation from a
sentence of prereg 0005 (D-047 item 3).

## Next three actions

1. About every 2 hours while the driver runs: start `bash tools/wait_e0g6.sh` in the worktree if
   it is not running; copy whole new rows into this checkout, `python3 tools/stage_rows.py
   --changed`, commit as Raj, `make prepush`, push.
2. Build the audit's packages (D-047 item 2): the file-disjoint ones in parallel worktrees, each
   reviewed, applied here, and committed as Raj after `make lint typecheck test`; then the
   command-line wiring, the documents, and the API reference. The e0_validity text (D-054 item 1)
   lands before banking.
3. When the driver ends: docs/PLAN.md "Banking day and launch night" steps 2 to 6 in this checkout
   (D-046 item 3), the coverage labels (D-054 item 2), a review (G12), the full ship-check, and
   main; then the decision on the E1 local arm (D-048 item 4).

## Usage to date

cash_usd = 0. cap_share = 0.2 (D-007). Claude subject runs 0, single calls 0, review runs 2 (the
milestone review of 2026-11-11, D-037 item 9, and the release review of 2026-11-12, D-041).
Local model runs: pilot p1 24, screening s2 11 (exploratory, suite v1), s3 84 (suite v2; stopped early, D-025).

## Needs Raj

1. G7 (D-057): as preregistered, the Claude slice starts no run from 2026-12-26T04:21:42Z on, may
   start only after G5 and G6 bank and the local arm has started (D-036 item 1), and runs at most
   30 a UTC day even at a `cap_share` of 1, so it cannot reach the 150 Claude-tier runs G7 needs.
   G7 can pass only if you freeze a dated amendment of prereg 0004 that moves the end date (with
   the matching change to pinned `src/noisefloor/e1.py` and an analysis-code block), reported as
   a deviation; otherwise G7 is reported as failing. The slice itself runs on your machine
   (docs/PLAN.md, "Claude arm on Raj's machine"), because the billing guard blocks Claude children
   here by design. As preregistered, the E1 analysis waits until both arms have ended.
2. The distribution name (D-058): `pip install evalstats` installs an unrelated PyPI project.
   Renaming changes `uv.lock`, which the analysis-code pin covers, so it waits for your choice of
   name and for E1; the documents install from this repository's URL meanwhile.
3. CI (D-053, D-015): `make ci` now runs the secrets scan; ci.yml's checkout step sets
   `persist-credentials: false` (and full history only if a check needs it). No step, job, or
   trigger was added; any new one waits for you. If Dependabot is wanted, only for
   github-actions, never for pip or uv (the lock is pinned).
4. GitHub settings only you can change: private vulnerability reporting (SECURITY.md asks
   reporters to use it), and the repository's About text and topics (drafts in `outbound/`).
5. On the machine that runs the Claude slice: confirm how your Claude Code version reads
   workspace-scoped tool rules such as `Read(./**)` (D-050 item 3); until then the smoke run's
   canary check is the confinement test.
6. raise-v1-public: its web page returns a proxy 403 here, so it is dropped from the verified
   references; its integrity tools were ported from a clone with Apache-2.0 attribution.
   Optional: check the reference by hand.
7. A personal environment for this repository whose setup script runs
   `apt-get install -y r-base-core r-base-dev r-cran-lme4` (and checks the versions D-045 item 3
   lists), so R survives a new container; this container has R from apt for now (D-008, D-046).

## Blocked

None.

## Backlog (suggestions for Raj, not ladder rungs)

1. A CI regression gate: built in this round as `evalstats gate` (D-055 item 2), which counts
   crashes and timeouts as failures and states the smallest regression a pass rules out.
2. `evalstats decompose --bootstrap` on the command line, so a team can get variance shares with
   intervals from its own run logs in one call.
