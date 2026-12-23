goal_turn: 8
STATE: ACTIVE

# Status

Updated 2026-12-23 UTC, goal_turn 8 (Raj asked on 2026-12-23 to resume the paused runs, finish the
repository for its readers, and finalize main for public viewing, D-046). History is in
docs/LOG.md.

## Gates

Key for readers: G1 to G14 are the ship gates defined in docs/GATES.md; D- numbers are entries
in DECISIONS.md; B and N numbers are blocking and non-blocking review findings in
docs/REVIEW_LOG.md; seven-character hex strings are commits.

Last full ship-check (counts) at d2d0bca (2026-11-12): SHIP-CHECK: FAIL 9/14. A fast ship-check
(does not count) of ba23b1d on 2026-12-23 gave 8/14: G13 failed on REPORT's length, which
a521f66 fixed. Since then the gates below were run one by one on the final commit, and
`make prepush` ran CI's job on Python 3.12 and 3.11 before the push. G5 and G6 wait on their
studies, G7 and G8 on E1. G7 cannot pass as preregistered (D-057). G12 waits for a second review
of the release review's fixes, and G14 fails on a review run over the daily cap (D-068).

| Gate | Status | Evidence / next step |
|------|--------|----------------------|
| G1 Build and tests | PASS | 2,167 tests pass with none skipped here, where R and lme4 are installed (this row first said 2,138, the count at dc0effa, before 07aa96b and the fixes of D-071 and D-072 added tests); `make prepush` passes CI's job on a fresh clone on Python 3.12 and 3.11 before each push (3.11 without R, as on CI's runners, so the R tests skip there); line coverage 97.0% at the fast ship-check of ba23b1d |
| G2 Static quality | PASS | ruff, ruff format, mypy --strict clean; 11 `type: ignore`, each with a reason |
| G3 CI parity | PASS | ci.yml runs `make ci` on 3.11 and 3.12, with claimcheck, freshness, and prereg-verify (D-064); G3 pins ci.yml and the Makefile by SHA-256 and reads the Makefile through make's own database as a second check (D-069, D-070); `make prepush` runs CI's job on both before every push (D-061) |
| G4 Offline demo | PASS | runs in a network namespace in seconds, no model calls, matches golden |
| G5 Library validity | FAIL | part 1 passes; E0 part 2 (0005) resumed 2026-12-23 in its recorded environment (a worktree at 40daf13, D-046), group e1-het at 460 of 500 committed at 21:57 UTC; banked when the driver ends |
| G6 Orchestrator validity | FAIL | 0006 frozen; all 200 rows written in one environment from a clean `src/`; banked with E0 part 2 |
| G7 Factorial study | FAIL | 0004 frozen; local arm after G5 and G6 pass (needs the pinned llama-server build or a 0004 amendment, D-045); the Claude slice ends 2026-12-26T04:21:42Z and cannot reach 150 runs at any allowed cap, so G7 passes only with an end-date amendment by Raj, a deviation (D-057) |
| G8 Leaderboards and bounds | FAIL | E2 and both reports done; E3 on E1 comes with the E1 analysis, after the Claude slice ends |
| G9 Library shipped | PASS | wheel installs in a clean venv; 8 examples run; the API reference covers 68 names |
| G10 Claim integrity | PASS | claimcheck passes 267 claims and freshness re-derives 295 live numbers; 11 cited artifacts: 8 compared by 7 derived checks, 1 recounted by G5, 2 pinned |
| G11 Preregistration integrity | PASS | 6 preregistrations frozen; 7 artifacts predated by their plans |
| G12 Independent review | FAIL | release review of 87ced15 (artifacts/review/latest.json): BLOCK on B7 to B10, B8 to B10 fixed with tests and B7 with a CORRECTIONS.md entry (docs/REVIEW_LOG.md); two checks of those fixes found defects, now fixed (D-069, D-070); the second pass needs a run logged and committed on a UTC day with none logged, 2026-12-24 or later, and covers one review; a day's reviews may outnumber neither its logged runs nor the daily cap (D-007, D-069, D-070, D-071) |
| G13 Documentation | PASS | README per section 11; REPORT 7,249 words a reader sees (code blocks and comments not counted, N47) and 7,667 counted with its claim markers, under the cap of 8,000 (D-069), with all sections; 32 references verified (31 before the first-visit audit of f286b22 added the PyPI evalstats paper) |
| G14 Hygiene | FAIL | secrets-scan clean; cash_usd = 0; `make budget` reports 2 review runs on 2026-12-23 against the daily cap of 1, both logged afterwards with the times they ran (D-068, Needs Raj item 10); tree clean |

## Now

Raj asked on 2026-12-23 to keep going until the repository is finished for its readers, then to
finalize main for public viewing (D-046). The audit round and the first-visit audit are merged
(docs/LOG.md; docs/REVIEW_LOG.md gives every finding's status and commits). The release review of
87ced15 returned BLOCK on four issues: a corrected description of a task set without its
CORRECTIONS.md entry (B7, fixed with the entry), G12 accepting a symbolic commit such as HEAD (B8),
a stale test that failed `make test` (B9), and G3 reading ci.yml as text (B10), the last three
fixed with tests. Of its eleven new non-blocking items, nine are fixed, N46 is recorded, and N45
stays open (D-068). That review was the day's second reviewer run, one over the cap: both runs
are in the usage ledger, and G14 fails on it. An adversarial check of those fixes found defects
in them, now fixed (D-069): the review run is now logged and committed before a review and G12
requires it, G3 pins ci.yml and reads the Makefile through make's database, and the records it
found wrong are corrected. A second check of those fixes found more, now fixed (D-070): one
logged run covers one review, G3 pins the Makefile too, and the records and messages it found
wrong are corrected. A final first-visit audit of main at f286b22 (four finders, each checked by
a verifier) found the README silent on two failing gates, overstating when the preregistrations
were frozen, and missing the other library named evalstats; a conversion command Inspect refuses;
and a gap in G12's count on a day over the cap. All are fixed (D-071; docs/REVIEW_LOG.md). A check
of those fixes found a help claim that held for only some options, two kinds of comment G12's log
check read wrongly, and records that misquoted their sources; all are fixed (D-072). No file in
the analysis-code pin changed (b6b0e09229761233), and `uv.lock` did not change.

E0 part 2 runs in a worktree at 40daf13 that reproduces environment c1569b433f0f5a99 (driver
resumed 07:10:59 UTC, 4 workers, group e1-het, 460 of 500 datasets committed at 21:57 UTC); rows
are copied here at check-ins and nothing is banked before the driver ends. This container is
reclaimed when the session ends, which stops the driver; Needs Raj item 1 says how it resumes.

## Next three actions

1. In the next session: resume E0 part 2 as D-045 item 3 and D-046 item 2 record (a worktree at
   40daf13, R from apt at the recorded versions, `uv sync --locked --extra r`,
   `python3 tools/runcheck.py e0g6-preflight`, then `tools/e0g6_driver.sh`), after copying the
   committed rows into that worktree; copy new whole rows back at check-ins.
2. When the driver ends: docs/PLAN.md "Banking day and launch night" steps 2 to 6 in this checkout
   (D-046 item 3), the coverage labels (D-054 item 2), a release review (G12) on a UTC day with no
   logged review run (log it with `tools/review.py --log-run`, commit the line, then start the
   reviewer, and commit the review it writes; D-069, D-070), the full ship-check, and main.
3. Then the decision on the E1 local arm (D-048 item 4) and, with Raj, the G7 amendment (Needs
   Raj item 2).

## Usage to date

cash_usd = 0. cap_share = 0.2 (D-007). Claude subject runs 0, single calls 0, review runs 4: the
milestone review of 2026-11-11 (D-037 item 9), the release review of 2026-11-12 (D-041), and the
preliminary and release reviews of 2026-12-23, the second one over the cap of one a day (D-068).
Local model runs: pilot p1 24, screening s2 11 (exploratory, suite v1), s3 84 (suite v2; stopped early, D-025), E1 dry run 48 (exploratory, D-032).

## Needs Raj

1. E0 part 2 runs in this cloud container, which is reclaimed when the session ends; that stops
   the driver. To finish it, start a session and resume it as D-045 item 3 and D-046 item 2
   record (Next three actions, item 1). The study's committed rows stay valid; only rows not
   yet copied here are lost, and the driver redoes them.
2. G7 (D-057): as preregistered, the Claude slice starts no run from 2026-12-26T04:21:42Z on, may
   start only after G5 and G6 bank and the local arm has started (D-036 item 1), and runs at most
   30 a UTC day even at a `cap_share` of 1, so it cannot reach the 150 Claude-tier runs G7 needs.
   G7 can pass only if you freeze a dated amendment of prereg 0004 that moves the end date (with
   the matching change to pinned `src/noisefloor/e1.py` and an analysis-code block), reported as
   a deviation; otherwise G7 is reported as failing. The slice itself runs on your machine
   (docs/PLAN.md, "Claude arm on Raj's machine"), because the billing guard blocks Claude children
   here by design. As preregistered, the E1 analysis waits until both arms have ended.
3. The distribution name (D-058): `pip install evalstats` installs a different PyPI project of
   the same name, which also concerns comparing AI models, so the clash matters before outreach.
   Renaming changes `uv.lock`, which the analysis-code pin covers, so it waits for your choice of
   name and for E1; the documents install from this repository's URL meanwhile.
4. CI (D-053, D-015, D-061, D-064): no step, job, or trigger was added without you; `make ci`
   now also runs claimcheck, freshness, and prereg-verify (about two seconds). If Dependabot is
   wanted, only for github-actions, never for pip or uv (the lock is pinned); pinning the
   workflow's actions to commit SHAs is yours to choose too.
5. GitHub settings only you can change: private vulnerability reporting (SECURITY.md asks
   reporters to use it), the repository's About text and topics, and a social preview card. The
   live About text states numbers that no check ties to an artifact; `outbound/github-about.md`
   has a draft without them.
6. A release tag: CITATION.cff's `version` and `date-released` change together, to the tagged
   commit's version and date; tags are yours to make.
7. On the machine that runs the Claude slice: confirm how your Claude Code version reads
   workspace-scoped tool rules such as `Read(./**)` (D-050 item 3); until then the smoke run's
   canary check is the confinement test.
8. raise-v1-public: its web page returns a proxy 403 here, so it is dropped from the verified
   references; its integrity tools were ported from a clone with Apache-2.0 attribution.
   Optional: check the reference by hand.
9. A personal environment for this repository whose setup script runs
   `apt-get install -y r-base-core r-base-dev r-cran-lme4` (and checks the versions D-045 item 3
   lists), so R survives a new container; this container has R from apt for now (D-008, D-046).
10. The review cap (D-068): two reviewer runs on 2026-12-23 against D-007's cap of one a day.
    Both are in artifacts/usage/ledger.jsonl, so `make budget` and G14 fail for that day while the
    ledger holds them; the check is left as it is. Whether to accept the overrun as a recorded
    deviation, and how G14 should read it then, is yours to decide. A review run is now logged and
    committed before the review, `tools/review.py --log-run` refuses once the day's run is
    logged (this item first said "used"), and G12 requires the reviewed commit to log a run on the
    review's UTC day and counts the reviews dated that day against those runs and the daily cap
    (D-069, D-070, D-071).

## Blocked

None.

## Backlog (suggestions for Raj, not ladder rungs)

1. A CI regression gate: built in this round as `evalstats gate` (D-055 item 2), which counts
   crashes and timeouts as failures and states the smallest regression a pass rules out.
2. `evalstats decompose --bootstrap` on the command line, so a team can get variance shares with
   intervals from its own run logs in one call.
