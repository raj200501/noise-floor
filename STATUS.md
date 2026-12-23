goal_turn: 8
STATE: ACTIVE

# Status

Updated 2026-12-23 07:20 UTC, goal_turn 8 (Raj asked on 2026-12-23 to resume the paused runs and
finish the repository for its readers, D-046). History is in docs/LOG.md.

## Gates

Last full ship-check (counts) at d2d0bca: SHIP-CHECK: FAIL 9/14. A fast ship-check (does not
count) of 4213de5 on 2026-12-23 also gives 9/14: with R installed in this container, G1 passes
again (1,470 tests, none skipped, 97.1% line coverage); G5 and G6 wait on their studies (running
again since 07:10 UTC), G7 and G8 on E1, and G12 on a review of the finished work.

| Gate | Status | Evidence / next step |
|------|--------|----------------------|
| G1 Build and tests | PASS | fresh clone: setup ok, 1,470 tests pass with none skipped, line coverage 97.1% |
| G2 Static quality | PASS | ruff, ruff format, mypy --strict clean; every `type: ignore` has a reason |
| G3 CI parity | PASS | ci.yml runs `make ci` on 3.11 and 3.12; `make prepush` passes before every push |
| G4 Offline demo | PASS | runs in a network namespace in seconds, matches golden |
| G5 Library validity | FAIL | part 1 passes; E0 part 2 (0005) resumed 2026-12-23 in its recorded environment (a worktree at 40daf13, D-046), group e1-het from 143 of 500; banked when the driver ends |
| G6 Orchestrator validity | FAIL | 0006 frozen; all 200 rows written in one environment from a clean `src/`; banked with E0 part 2 |
| G7 Factorial study | FAIL | 0004 frozen; local arm after G5 and G6 pass (needs the pinned llama-server build or a 0004 amendment, D-045); the Claude slice can no longer reach 150 runs by its end without Raj (D-045 item 5) |
| G8 Leaderboards and bounds | FAIL | E2 and both reports done; E3 on E1 comes with the E1 analysis, after the Claude slice ends |
| G9 Library shipped | PASS | wheel installs in a clean venv; 5 examples run; API reference generated |
| G10 Claim integrity | PASS | README and REPORT pass claimcheck and freshness (267 claims); derived artifacts reproduce |
| G11 Preregistration integrity | PASS | 6 preregistrations frozen, artifacts predated by them |
| G12 Independent review | FAIL | release review of d9d04b2: BLOCK on B3, fixed (D-041); next review a later UTC day (one a day) |
| G13 Documentation | PASS | README per section 11; REPORT within the word range with all sections; 24 references verified |
| G14 Hygiene | PASS | secrets-scan clean; cash_usd = 0, caps respected; tree clean |

## Now

Raj asked on 2026-12-23 to keep going until the repository is finished for its readers (D-046).
The container had no R; Ubuntu's packages give exactly the versions E0 part 2 recorded, so a
worktree at 40daf13 outside this checkout reproduces environment c1569b433f0f5a99, its preflight
passed, and the driver resumed at 07:10:59 UTC with 4 workers (G6 complete, E0 part 2 in group
e1-het). Rows are copied into this checkout at check-ins; nothing is banked before the driver
ends. Meanwhile a read-only audit (nine lenses, each with an adversarial verifier) looks for
defects and gaps; its verified findings become this round's work, with no change to any file in
the analysis-code pin.

## Next three actions

1. About every 2 hours while the driver runs: start `bash tools/wait_e0g6.sh` in the worktree if
   it is not running; copy whole new rows into this checkout, `python3 tools/stage_rows.py
   --changed`, commit as Raj, `make prepush`, push.
2. Build the audit's verified work packages test-first, committing as Raj after each passes `make
   lint typecheck test`.
3. When the driver ends: docs/PLAN.md "Banking day and launch night" steps 2 to 6 in this checkout
   (D-046 item 3), then a review (G12), the full ship-check, and main.

## Usage to date

cash_usd = 0. cap_share = 0.2 (D-007). Claude subject runs 0, single calls 0, review runs 2 (the
milestone review of 2026-11-11, D-037 item 9, and the release review of 2026-11-12, D-041).
Local model runs: pilot p1 24, screening s2 11 (exploratory, suite v1), s3 84 (suite v2; stopped early, D-025).

## Needs Raj

1. Claude subject arm (G7 needs at least 150 Claude-tier runs). The billing guard blocks Claude
   children in this hosted session by design, so the slice runs on Raj's machine, following
   docs/PLAN.md ("Claude arm on Raj's machine"), starting with `python -m noisefloor.claude_arm
   smoke`, and only once this file says G5 PASS and G6 PASS at the banking commit and the local
   arm has started (D-036 item 1). At `cap_share` 0.2 the slice gets 6 runs a UTC day and starts
   no run from 2026-12-26T04:21:42Z on, so the 150 runs G7 needs are no longer reachable without
   a decision only Raj can make: raise `cap_share` in budget.toml (0.5 gives 15 runs a day, so
   150 runs take 10 days) or amend the end date, a deviation (D-045 item 5). As preregistered,
   the E1 analysis waits until both arms have ended, so E3 on E1 (G8), the post-E1 check (G7),
   and the final review (G12) wait for the slice's end point.
2. raise-v1-public: its web page returns a proxy 403 here, so it is dropped from the verified
   references; its integrity tools were ported from a clone with Apache-2.0 attribution.
   Optional: check the reference by hand.
3. A personal environment for this repository whose setup script runs
   `apt-get install -y r-base-core r-base-dev r-cran-lme4` (and checks the versions D-045 item 3
   lists), so R survives a new container; this container has R from apt for now (D-008, D-046).
4. FYI (from goal_turn 1): one batch of citation fetches sent a User-Agent containing the local
   part of your email address to arxiv.org, anthropic.com, and metr.org; fetch tooling now uses
   a generic User-Agent.

## Blocked

None.

## Backlog (suggestions for Raj, not ladder rungs)

1. `evalstats report --baseline <entry>`: each entry's paired interval against one named
   baseline, exiting non-zero only when an interval excludes zero in the worse direction, so a
   team can gate a model or harness change in CI on evidence rather than a point difference.
   (The earlier item 1, Inspect logs on the command line, shipped as `--from inspect`, D-045
   item 8.)
2. `evalstats decompose --bootstrap` on the command line, so a team can get variance shares with
   intervals from its own run logs in one call.
