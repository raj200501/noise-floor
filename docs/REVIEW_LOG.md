# Review log

Non-blocking issues from each `make review`, by id and date. Blocking issues are fixed before
shipping and recorded in artifacts/review/latest.json.

## 2026-11-12: milestone review of efbff39 (DECISIONS.md D-037 item 9; verdict BLOCK)

Blocking: B1, a literal em dash in tests/test_e2.py:168, fixed, with a test that scans every
authored tracked file (D-039). The non-blocking issues, with what was done:

- N1: G12 compared the last line of stdout and stderr together, so a uv warning made it fail
  every time here. Fixed: it reads stdout (D-039).
- N2: marginal rank intervals (`simultaneous=False`) test an entry against another entry's
  critical value on the best-rank side. They back no reported number. `evalstats/rank.py` is
  in the pinned analysis code, so the fix waits until the E1 analysis is banked, then E2 is
  banked again with a CORRECTIONS entry (D-039).
- N3: the REPORT and README said G6 and E0 part 2 had not run while G6 was running. Fixed.
- N4: E3's robust counts now say, next to the counts, that their interval has no coverage cell
  of its own (README and REPORT abstract). Fixed.
- N5: the [0, 1] cut of the policy-bounds interval is now listed under the REPORT's deviations
  from preregistration. Fixed.
- N6: G6 now requires each banked dataset to equal its committed raw row, the raw rows to be
  exactly the preregistered seeds from one environment, analysis code, and a clean src/, and
  the planted values the recovery-config fixes to be the ones every dataset used. Fixed (D-039).
- N7: G5 now requires every raw line of a counted index to carry its dataset's seed (grouped
  cells) and, for an artifact banked with stamps, to name that environment and analysis code
  from a clean src/, as the bank requires; an amendment's artifact must name both. Fixed (D-039,
  D-040).
- N8: review ids are matched as whole ids in G12 and `make review`. Fixed.
- N9: the G14 turn check is strict again: a run that began a turn past the cap fails it, even
  when the stream check stopped it at once. Fixed (D-039 replaces D-037 item 2).
- N10: G2 rejects any inline mypy setting comment, not only `ignore-errors`. Fixed.
- N11: overstated in part. G1's tests already rebuild the noise floor, the method-pilot
  summary, and the figures and compare them with the banked files; the derived files that no
  check compared were `artifacts/e3/bounds.json`, `artifacts/e0/crosscheck.json`, and the
  leaderboard reports (the completeness critic, below). G10 also runs the rebuild checks named in
  docs/GATES.md, a harmless overlap. Fixed (D-039, D-040).
- N12: docs/DATA.md lists the model weights: repository, revision, file, license read from each
  model card at the pinned revision, retrieval date, and where each was used. Fixed.
- N13: STATUS usage and claim counts updated. Fixed.
- N14: G1 fails when any test is skipped for want of R, lme4, or rpy2, since the preregistered
  GLMM checks are among those tests. Fixed (D-039).

Found by the review workflow's completeness critic, beyond the reviewer's list:

- B2 (blocking, fixed): nothing compared `artifacts/e3/bounds.json`, which backs 20 REPORT
  claims, with a recomputation; on a scratch copy an edited E3 count passed claimcheck,
  freshness, and G8. G8 and a test now require each entry to equal its board's results.json q3,
  which G8's full mode recomputes (D-040). No reported number was wrong.
- N15: the leaderboard reports were never regenerated or compared, and `make reproduce`'s diff
  over docs/leaderboards could not fire. A test now renders each from its banked files, and
  `make reproduce` regenerates them before its diff. Fixed.
- N16: under ship-check the secrets scan ran without the sensitive variables, so it could not
  search for their literal values. G14 now passes them to the scan, which prints names only.
  Fixed.
- N17: G5 cannot recount the three simultaneous rank cells, whose raw rows hold the simulator's
  own verdicts. Recorded as a limitation in docs/GATES.md; storing per-model ranks waits until
  after E1 (D-040).
- N18: the E2, E3, and E0 part 1 artifacts carry no git SHA, code hash, environment, or command
  line (brief 10.2 step 5). They reproduce through the recomputes; provenance fields are added
  when E2 and E3 are banked again for N2 (D-040).
- N19: `artifacts/e0/crosscheck.json` was recomputed by the tests but never compared with the
  banked file. The cross-check tests now compare (values to 1e-6, the run-to-run drift of
  lme4's fit being about 1e-7). Fixed.
- Rule 8 check: PR #1 was opened and merged by Raj's account (GitHub, 2026-11-11T20:16:56Z and
  20:17:52Z); this session called no pull-request tool.

## 2026-11-12: release review of d9d04b2 (G12; verdict BLOCK)

Blocking: B3, G12 and `make review` computed the drift since the review with rename detection on,
so a file moved into artifacts/review/ hid that it left the reviewed code. Fixed: both diffs use
`--no-renames`, with a test (D-041). Still open and deferred as logged: N2, N17, N18. New:

- N20: the README and REPORT said E0 part 2 was running; it is queued after G6, which is. Fixed.
- N21: the README's new safeguard bullet said every interval method behind the results was
  coverage-checked; it now names the one without a cell (the bounded-difference interval behind
  E3's robust counts). Fixed.
- N22: G5 took a grouped GLMM line's truth from the line and did not compare it with the
  planted values prereg 0005's recovery-config fixes, as G6 does (N6). Fixed before E0 part 2 is
  banked: each counted line of a grouped cell whose component the config fixes (16 cells: 9 in
  e1, 7 in e1-het; the local-arm groups have none) must carry that value to 1e-12, with the
  group's overrides applied as the study applies them; checked against the real rows so far and
  by two independent verifiers (D-041 item 7). The G6 task truth now adds half of each planted
  task-by-factor variance, as the study does (0006 plants none).
- N23: no gate checked that stamped raw rows were made after their preregistration froze. G6
  and G5 now require it (stamp time at or after the plan's `frozen_at`); all current G6 rows
  pass. Fixed (D-041).

## 2026-12-23: audit round of 9f4b700 (D-047)

A read-only audit in nine lenses, each with an adversarial verifier, confirmed all 96 findings and
refuted none (DECISIONS.md D-047 to D-058). The work packages, by priority:

- P1: Records first: decisions, status, plan, review log.
- P2: e0_validity: specific alternatives before banking, coverage labels after.
- P3: Docs: correct published claims, then the first screen (the only package that edits README.md and docs/REPORT.md).
- P4: Sandbox: real write confinement and host isolation for local-model runs.
- P5: Claude arm: fail-closed billing guard and checked file confinement.
- P6: Reproduce: check E3 too, name what differs, label E0 part 1.
- P7: evalstats CLI and report: honest output, then wire in the new modules.
- P8: Calibrated rank intervals: a studentized method beside the preregistered one, plus an exploratory calibration artifact.
- P9: Make, CI and secrets: rule 6 in CI, a one-command verify, and tools that explain themselves.
- P10: Figures and leaderboard confidence pages that read at a glance.
- P11: Demo: show the planted truth beside what the data can resolve.
- P12: Readers and adapters: keep ids intact, read compressed and commented tables, explain failures.
- P13: evalstats gate: a CI regression gate that counts crashes and says what a pass rules out.
- P14: pass@k and pass^k with task-clustered intervals and paired comparisons.
- P15: Packaging, contributor guide and repository map.
- P16: Run-budget planner with exact paired-t power.
- P17: API reference that shows module documentation and known issues (merge last).

Each finding, with the packages that took it and its status on 2026-12-23 (short SHAs are commits on this branch, which becomes main):

- FI-01 (P3): README first screen is about three screens long and buries the one-sentence finding. Fixed (0e3db7c, d6eec54, 4a6398d).
- FI-02 (P10): Headline figure is 1144 px tall, does not mark zero, and does not distinguish the two separated pairs. Fixed (55b2419, d5c08ea, d6eec54, 82e9a28).
- FI-03 (P3): Quickstart is not the offline 60-second one section 11 requires, though a 3-line version already works in about 5 s. Fixed (d6eec54, 4a6398d).
- FI-04 (P11): The offline demo hides its best story: the planted top two come out reversed and evalstats refuses to call either order. Fixed (6a19f0c, d6eec54).
- FI-05 (P3): README never says what is new compared with Miller and the cited work, or who it is for; REPORT has no byline or contributions list. Fixed (d5c08ea, 857a1d4, d6eec54, 4a6398d).
- FI-06 (P3): Show the failing coverage cell as the library catching its own failure, with the real warning. Fixed (d6eec54).
- FI-07 (P1, P3): E1 reads as an internal status memo; present it as a frozen design with a dated commitment. Fixed (98b92a7, d6eec54).
- FI-08 (P1, P3, P15): Root listing and process files read as internal noise; add a map and make each file self-explanatory. Fixed in part (98b92a7, b209321, e7ce35f): docs/README.md, tools/README.md and outbound/README.md explain the files, and the resolved FYI moved to docs/LOG.md; README map fixed (d6eec54); the STATUS.md line-3 note and a DECISIONS.md index were in no package's steps and are not done.
- FI-09 (P10): Confidence report pages linked from the headline table have no figure, unexplained terms, and the reading guide last. Fixed (6bf7354).
- FI-10 (P3, P10): Two README statements invite a statistical misreading that only REPORT resolves. Fixed (6bf7354, d6eec54, 4a6398d).
- FI-11 (P3): Related work omits the prior art on leaderboard uncertainty and power that a reviewer will ask about first. Fixed (0021269, 089f706, d5c08ea, d6eec54).
- FI-12 (P3): REPORT abstract is one 374-word paragraph that reads as a results dump. Fixed in part (d5c08ea): a shorter abstract; the full cut waits for the banking-day rewrite of its status sentences, as planned.
- FI-13 (P3): Provenance is invisible on GitHub: README does not link the claim registry or the integrity guide. Fixed (d6eec54).
- FI-14 (P7, P12): CLI polish: --help prints raw RST backticks; the table reader fails on the project's own canary-headed snapshot. Fixed (e74d101, 50b8565, 74a29ec).
- ENG-01 (P3, P7): decompose's default fallback (statsmodels VB) prints 95% intervals far too narrow, with no caveat and a hard-coded converged=True. Fixed in part (e74d101, 194d04a, d5c08ea, 07931a5): decompose warns and derives convergence from the fit, and REPORT and example 04 carry the caveat; the glmm.py changes wait with CODE-01 (see below); README part fixed (d6eec54).
- ENG-02 (P7): Status labels other than infra_error/timeout/flagged are treated as clean; report then says no score depends on scoring choices. Fixed (e74d101, 194d04a).
- ENG-03 (P7): compare and rank ignore run status: crashed or errored runs count as 0 without notice, and scores disagree with Inspect's own header. Fixed (e74d101, 194d04a, 84b0307).
- ENG-04 (P3, P7): The README's sizing recipe (design_from_results, evalstats power) refuses one-run data: every SWE-bench pair, 6 of 65 TB2 pairs. Fixed in part (e74d101, 194d04a, d5c08ea): evalstats power falls back for one-run data and REPORT's sizing text says so; the power.py part deferred (see below); README part fixed (d6eec54).
- ENG-05 (P7, P8): Rank intervals claim sure orderings on tiny designs; the caution exists only in report, not in rank or rank_confidence. Fixed in part (e74d101, 194d04a, 3482676): rank and report print cautions on small designs, and an exploratory studentized method exists; the rank.py floor deferred (see below).
- ENG-06 (P3, P7): Optional dependencies fail late: decompose prints a raw traceback without a GLMM backend, and current Inspect .eval logs need zstandard. Fixed in part (e74d101, 50b8565, 1bf2fde, d5c08ea): errors name the install command, read_inspect's docstring names zstandard, and example 04 and REPORT install from the repository; the new extra deferred (see below); the same hint inside pinned glmm.py waits for the post-E1 pinned batch; README lines fixed (d6eec54).
- ENG-07 (P7): --json output drops the verdicts the Markdown shows (could rank first, holds under every scoring, robust, cautions) and all warnings. Fixed (e74d101, 9c2728b, 4a91754).
- ENG-08 (P1, P13): No CI regression gate; backlog item 1 as specified would pass any underpowered regression. Fixed (98b92a7, 7e74451, 1b01c7b, 9c2728b, d6eec54).
- ENG-09 (P7, P12): First contact dead-ends: one model errors out, the CLI cannot read SWE-bench, and the quickstart cannot run as written. Fixed in part (e74d101, 50b8565, 9c2728b): a one-entry report works and the CLI reads SWE-bench reports; part c deferred (see below), and the offline quickstart that covers it is in the README (d6eec54).
- ENG-10 (P7, P14): Missing team features: subgroups (Inspect metadata is dropped), pass@k and pass^k, and naming the scorer in reports. Fixed in part (08950a0, 9c2728b, e74d101): pass@k and pass^k, and a provenance line that names the scorer; part a deferred (see below).
- ENG-11 (P7, P12): Error-message and CLI papercuts: no model or column lists, broken-pipe errors, nondeterministic rank default, .csv.gz refused. Fixed (e74d101, 194d04a, 50b8565, 74a29ec, 0cb07a0, 9c2728b, 857a1d4): model and column lists, a quiet broken pipe, seed 0 for rank, gzip and commented tables, and `python -m evalstats`.
- CODE-01 (P3): decompose's statsmodels fallback (the default without R) returns intervals that are far too narrow and reports components it cannot estimate. Fixed in part (e74d101, d5c08ea, 07931a5): the CLI warning and REPORT's caveat; the glmm.py change deferred (see below); README caveat fixed (d6eec54).
- CODE-02 (P7): A single shared task gives a zero-width bootstrap or BCa interval that is reported as a supported ordering. Fixed in part (e74d101): the CLI refuses bootstrap and BCa below two shared tasks; the intervals.py fix deferred (see below).
- CODE-03 (P7): evalstats report can call an ordering not supported in one section and robust to sampling error in the next. Fixed (e74d101).
- CODE-04 (deferred, see below): GLMM fixed-factor contributions go to 0, or lose their interval, when R's locale sorts factor levels differently from Python. Deferred (see below).
- CODE-05 (P2): After E0 part 2 banks, failing cells would warn at every success rate and suggest the wrong alternative. Fixed in part (c28bb9d, f321f84): each warning names a real alternative; after banking, a failing cell would still warn at every success rate, because prereg 0005 froze when warnings fire (D-054 item 1), so that change needs an amendment.
- CODE-06 (P7, P14): The CLI lags the API: no mover_wilson or score command, unseeded rank and compare, raw tracebacks. Fixed in part (e74d101, 9c2728b): mover_wilson, a score command, seed 0 for rank and compare, and one-line errors; checks of decompose's terms before the fit were not added (outside P7's steps); the bounds subcommand deferred (see below).
- CODE-07 (P7, P17): The API reference leaves out the method documentation and the validity warning class. Fixed in part (e74d101, 70a6a36, 9c2728b, 14d4426): UnsupportedDesignWarning and FitFailedError are exported and listed in the API reference, which also shows the new modules' docstrings; the existing modules' method documentation is still not shown, because P17 was not built; README import note fixed (84b0307).
- CODE-08 (deferred, see below): decompose with the statsmodels backend reseeds the caller's global NumPy random state. Deferred (see below).
- CODE-09 (P7): Input validation gaps in the Python API produce silent wrong answers or cryptic errors. Fixed in part (e74d101): the CLI refuses the same model twice and too few shared tasks; the library guards deferred (see below).
- CODE-10 (P12): The CSV and TSV readers turn task or model ids such as NA, None, null and nan into missing values. Fixed (50b8565, 74a29ec).
- CODE-11 (deferred, see below): Fast at 100 models x 500 tasks x 5 runs, but rank_confidence memory grows with tasks times models squared. Deferred (see below).
- CODE-12 (P3, P7): The known marginal-rank defect (N2) ships behind `evalstats rank --marginal` with no notice to users. Fixed in part (e74d101, 194d04a, d5c08ea): `evalstats rank --marginal` warns and REPORT names N2; the API-reference note was not added, because P17 was not built; README line fixed (d6eec54, 4a6398d).
- STATS-1 (P3, P8): Simultaneous rank critical value is too small: joint pairwise coverage 0.84 at the TB2 design, rank coverage 0.87 when true scores tie. Fixed in part (3482676, 2c8aef2, 9c2728b, d5c08ea, 07931a5): an exploratory studentized method, offered by rank and report, a calibration script, and REPORT's withdrawn claim; the calibration artifact is not banked yet, and the fix to pinned rank.py comes after E1 (D-051 items 4 and 6); README part fixed (d6eec54, 4a6398d).
- STATS-2 (P3, P8): E0 rank cells cannot detect a miscalibrated critical value, yet REPORT reads their 1.000 coverage as conservativeness. Fixed in part (2c8aef2, d5c08ea, 07931a5): REPORT no longer reads the rank cells as conservative and CORRECTIONS records the withdrawal; step 8 deferred (see below); README part fixed (d6eec54, 4a6398d).
- STATS-3 (P8): Marginal rank intervals count 'surely better' entries with the other entries' critical values. Fixed in part (3482676): the studentized method's marginal mode counts each entry with its own critical value; the rank.py change deferred (see below).
- STATS-4 (P3, P7): design_from_results inflates the between-task variance when some shared tasks have a single run. Fixed in part (e74d101, 194d04a, d5c08ea): evalstats power notes mixed run counts and REPORT carries the caveat; the power.py change deferred (see below); README sizing note fixed (d6eec54).
- STATS-5 (deferred, see below): Bootstrap decomposition assumes lme4's reference level is Python's sorted()[0]; under a non-C R locale the fixed contribution is wrong. Deferred (see below).
- STATS-6 (P7): Bootstrap and BCa intervals collapse to a point with one shared task and call the gap supported; BCa gets no small-design warning. Fixed in part (e74d101): the CLI refuses bootstrap and BCa below two shared tasks; the intervals.py change deferred (see below); no BCa small-design warning was added, since that needs pinned validity code or a new E0 cell by amendment.
- STATS-7 (P3, P16): mde, power_at and tasks_needed use normal quantiles while the library tests with t on T - 1 degrees of freedom. Fixed (fd56589, 9c2728b, d5c08ea, d6eec54): exact paired-t power beside the normal approximation, whose defaults stay because prereg 0004 uses them (D-055 item 4).
- DOCS-01 (P1, P3): README/REPORT still imply a cap raise lets the Claude slice reach G7's 150 runs; only an end-date amendment can now. Fixed (98b92a7, d5c08ea, d6eec54).
- DOCS-02 (P3): SECURITY.md says every agent runs in a Docker or OS sandbox; there is no Docker path and the Claude arm runs on the host. Fixed (487134c, 7a855ad, d5c08ea, 07931a5).
- DOCS-03 (P1, P3): The name evalstats collides with an existing PyPI package in the same field; example 04's pip commands install that other project. Fixed in part (98b92a7, 1bf2fde, d5c08ea): example 04 and REPORT install from the repository, and the name choice is in Needs Raj; renaming deferred (see below); README note fixed (d6eec54).
- DOCS-04 (P3): artifacts/README.md claims full provenance for every artifact; E2, E3 and E0 part 1 have no git SHA, code hash or environment. Fixed (0f37c5d, 7bc3937, d5c08ea).
- DOCS-05 (P3): docs/REFERENCES.md is stale and unlinked: 7 of 24 verified references, wrong retrieval date, one dropped entry missing. Fixed (0021269, 089f706, 70a6a36, d5c08ea).
- DOCS-06 (P3, P7): `evalstats decompose` without a GLMM backend ends in a raw traceback, and the README gives no working install command for one. Fixed (e74d101, d5c08ea, d6eec54).
- DOCS-07 (P3, P7, P17): Known defect N2 in marginal rank intervals is not disclosed where users meet it (CLI --marginal, API reference, REPORT). Fixed in part (e74d101, 194d04a, d5c08ea): the --marginal help and warning, the report's caveat and REPORT's sentence; the API-reference note was not added, because P17 was not built; README line fixed (d6eec54, 4a6398d).
- DOCS-08 (P3): Jargon used before it is defined: E2/E3 and gate names in README, G5 and 'billing guard' in REPORT. Fixed (d5c08ea, d6eec54, 4a6398d).
- DOCS-09 (P3, P10): prereg/0002 is missing from the REPORT's E3 row and from the Epoch figure captions. Fixed (55b2419, d5c08ea).
- DOCS-10 (P17): The API reference points to module docstrings it neither shows nor names. Not fixed; the reference still points to the power, glmm and adapter module docstrings without showing them, because P17's generator change was not built.
- DOCS-11 (P3, P9, P12, P15): Small accuracy nits: stale Makefile comment, read_results docstring, DATA.md bucket wording, spelling, CONTRIBUTING prerequisites. Fixed (396fe54, 50b8565, 70a6a36, b209321, 87842ee, d6eec54, 4a6398d).
- HYG-01 (P7): `evalstats decompose` crashes with a raw traceback after the README's plain install. Fixed (e74d101, d6eec54).
- HYG-02 (P3): SECURITY.md describes a Docker sandbox that does not exist and says every agent is sandboxed, but the Claude arm runs on the host. Fixed (487134c, 7a855ad, d5c08ea, 07931a5, e7ce35f); turning on private vulnerability reporting is Raj's (Needs Raj).
- HYG-03 (P1, P9): CI does not run the secrets scan that rule 6 says runs in CI, nor the sub-second integrity checks the README headlines. Fixed in part (98b92a7, 22287ca): CI runs the secrets scan through make ci, on full history without persisted credentials; the separate integrity step and Dependabot deferred (see below); pinning the actions to commit SHAs is left to Raj (D-059 item 8).
- HYG-04 (P3, P12): A plain install cannot read current Inspect `.eval` logs on Python 3.11 to 3.13, and no document says so. Fixed in part (50b8565, 70a6a36, d5c08ea): read_inspect's docstring and REPORT name zstandard; the extra deferred (see below); the zstandard test split (step 4) was not done; README sentence fixed (d6eec54).
- HYG-05 (P4): tests/test_sandbox.py writes under /root whenever /root exists, so `make test` errors for non-root contributors. Fixed (9d16286).
- HYG-06 (P15): CONTRIBUTING.md does not say that 16 pinned analysis files and uv.lock are frozen until E1 is analyzed. Fixed (b209321).
- HYG-07 (P15): The sdist ships the whole research repository (4.3 MB, 374 files) under an MIT-only license label. Fixed (1bf2fde).
- HYG-08 (P3, P15): No repository map: the root's process files and the mixed tools/ directory are unexplained for newcomers. Fixed (b209321, e7ce35f, d6eec54).
- HYG-09 (P15): Package and citation metadata are thin: no project URLs or keywords, a deprecated license classifier, the research README as the PyPI page, and a CFF with no release date. Fixed (1bf2fde).
- HYG-10 (P1, P3): The distribution name `evalstats` may already be taken on PyPI, and renaming later changes the pinned lock. Fixed in part (98b92a7, 1bf2fde, d5c08ea, 14d4426): the documents outside README install from the repository, a test keeps them so, and the name choice is in Needs Raj; renaming deferred (see below); README sentence fixed (d6eec54).
- HYG-11 (P15): No CHANGELOG, no tags, and the version has stayed at 0.0.1, hard-coded in four places, while the library's interface changed. Fixed in part (1bf2fde, b209321): CHANGELOG.md with an install-at-commit line, linked from CONTRIBUTING; the version bump deferred (see below), and tags are Raj's to make; README link fixed (d6eec54).
- HYG-12 (P15): .gitignore misses Claude Code local state, Inspect's default log directory, and editor folders. Fixed (b209321).
- HYG-13 (P9): Bootstrap leftover: tools/todo.py and the Makefile's TODO variable are dead, and the Makefile header comment is stale. Fixed (396fe54).
- HYG-14 (P1, P15): Rule 9's canary requirement has no recorded reading for the committed Epoch AI snapshot, which carries no canary. Fixed in part (98b92a7, b209321): D-056 and docs/DATA.md record the reading; whether the Epoch AI source defines a canary was not checked (the package had no network access).
- REPRO-1 (P3, P6): make reproduce fails on single-CPU machines: one bootstrap critical value differs in its last digits, and the failure names no value. Fixed in part (f04ee01, 7bc3937, d5c08ea): a failed verify names each differing value and whether a claim reads it, and REPORT names the configurations checked; step 6 deferred (see below); README part fixed (d6eec54).
- REPRO-2 (P9): Windows-style checkouts (core.autocrlf=true) make prereg-verify report all six preregistrations as 'edited after freeze'. Fixed (a11ec81).
- REPRO-3 (P2, P3, P6, P9): make reproduce re-derives the artifacts behind only 99 of 190 claims and passes with a tampered E3 artifact. Fixed in part (65be1ec, f04ee01, 7bc3937, 396fe54, 70a6a36, d5c08ea, 07931a5): reproduce checks E3's bounds, the method pilots and the E0 validity outputs without writing, verify adds the cross-checks, and REPORT states the scope; the E0 part 1 coverage check joins reproduce after the rebank (REPRO-4); README part fixed (d6eec54).
- REPRO-4 (P6): The banked E0 part 1 coverage artifact is not what its recorded generator produces, and it has no synthetic label. Fixed in part (f04ee01): a check compares the banked file with its generator's output without writing; the rebank, which adds the synthetic label, waits for the banking commit (D-052 item 3).
- REPRO-5 (P3, P6, P9): Outside git (GitHub Download ZIP), make reproduce fails with a diff that looks like every figure was deleted. Fixed (55b2419, f04ee01, 22287ca, 70a6a36, d5c08ea, d6eec54).
- REPRO-6 (P9): In a depth-1 clone, prereg-verify lists seven false 'does not strictly predate' violations, and secrets-scan silently scans part of the history. Fixed (22287ca).
- REPRO-7 (P4): tests/test_sandbox.py hard-codes /root, so make test errors for non-root Linux contributors. Fixed (9d16286).
- REPRO-8 (P1, P3, P9): No single command or CI job runs the checks an outsider can verify; CLAUDE.md says secrets-scan runs in CI, but it does not. Fixed in part (98b92a7, 396fe54, 22287ca, d5c08ea): make verify runs every offline check and CI now runs the secrets scan; the new CI job and the CLAUDE.md edit deferred (see below); README part fixed (d6eec54).
- REPRO-9 (P2, P9, P17): Makefile and tools: no help target, misleading target names, and several tools act (some write tracked files) on --help. Fixed (65be1ec, 396fe54, 14d4426).
- REPRO-10 (P3, P9): make setup installs a 552 MB dev toolchain (inspect-ai, openai) that reproduce and demo do not need. Fixed (396fe54, d5c08ea, d6eec54).
- REPRO-11 (P11): The demo hides its punchline: the observed leader is not the planted leader, and the output never says so. Fixed (6a19f0c, d6eec54).
- SEC-1 (P4): Sandbox does not confine writes: the sandboxed command keeps every capability and can remount the read-only binds or leave the chroot. Fixed (9d16286).
- SEC-2 (P1, P5): Claude Code subject runs: keeping file tools inside the workspace depends on one untested flag, the allow rules are unscoped, and the whole ANSWER.txt is banked. Fixed in part (98b92a7, fa4e63b, 1e4c0f8, 925e1a5, 70a6a36): the smoke run's canary checks that the file tools stay in the workspace; scoped allow rules wait for Raj to confirm their syntax (Needs Raj); screening banked answers deferred (see below); the provenance string in orchestrate.py now names the canary check (8b0ea4f).
- SEC-3 (P5): Billing guard misses settings env blocks and $CLAUDE_CONFIG_DIR, and the stream check passes a child that reports no apiKeySource. Fixed (fa4e63b, 925e1a5).
- SEC-4 (P4): Sandbox shares the host's PID namespace, /proc, /dev/shm, and Unix sockets: sandboxed code can kill the user's host processes. Fixed in part (9d16286, 7a855ad): the sandbox has its own PID and IPC namespaces, a fresh procfs and a minimal /dev; binding only what the runner needs deferred (see below).
- SEC-5 (P1, P9): The secrets scan is not run in CI or by prepush, despite non-negotiable 6, and it misses common token formats. Fixed in part (98b92a7, 22287ca): the scan runs in make ci, and so in CI and prepush, knows more token formats, and shares one name rule with ship-check; SECURITY.md says that it runs in CI (857a1d4); a module shared with the sandbox and client stays deferred with SEC-7 step 3 (see below).
- SEC-6 (P3): SECURITY.md describes a sandbox the code does not have: there is no Docker path, and Claude subject runs are host processes with network access. Fixed (487134c, 7a855ad, d5c08ea, 07931a5).
- SEC-7 (P4, P5): Environment scrubbing uses two different substring denylists that let through git config injected via environment variables, askpass helpers, URLs with passwords, and lowercase tokens. Fixed in part (9d16286, fa4e63b): the sandbox keeps an allowlist and the client's denylist drops the named variables; the shared secret-name module deferred (see below); the client allowlist waits for a smoke run on Raj's machine.
- SEC-8 (P5): The loopback-only check for the local backend is a string prefix: http://localhost.example.com passes. Fixed (fa4e63b, 1e4c0f8).
- NEXT-01 (P1, P7, P13): evalstats gate: a CI regression gate that counts crashed tasks, uses exit codes distinct from errors, and states what a pass rules out. Fixed (98b92a7, 7e74451, 1b01c7b, 9c2728b, 4a91754, 14d4426, d6eec54).
- NEXT-02 (P2, P7): Validation status on every interval the CLI and report print: checked, outside checked designs, no cell yet, or failed. Not fixed; the coverage labels merge only after the E0 part 2 banking commit (D-054 item 2).
- NEXT-03 (P7, P14): pass@k and pass^k with task-clustered intervals and paired comparisons, plus an `evalstats score` command. Fixed (08950a0, 9c2728b, 14d4426); intervals at k above one stay exploratory until a coverage grid is preregistered (D-059 item 11); README sentence fixed (d6eec54).
- NEXT-04 (deferred, see below): Drift monitor (stretch rung 1): `evalstats drift` with a frozen monitoring plan, Bonferroni over planned looks, and the detectable drift printed at every look. Deferred (see below).
- NEXT-05 (P7, P16): Run-budget planner: cost-aware split of tasks and runs, with exact paired-t power next to the normal approximation. Fixed (fd56589, 9c2728b, 14d4426).
- NEXT-06 (deferred, see below): evalstats report: per-entry score intervals, scores under each policy, and a self-contained HTML format with inline SVG charts. Deferred (see below).
- NEXT-07 (deferred, see below): Subgroup and category breakdowns: per-group paired intervals with Holm adjustment and a heterogeneity test. Deferred (see below).
- NEXT-08 (deferred, see below): Cluster by task family (repositories, templated variants), matching Inspect's clustered standard errors, with an exploratory SWE-bench Verified sensitivity check. Deferred (see below).

Deferred parts, with the reason each waits:

- CODE-01: Edits src/evalstats/glmm.py, which is in the analysis-code pin. D-046 item 4 bars pinned changes this round, and prereg 0004 would need an analysis-code amendment. The banked and preregistered GLMM work runs on lme4 in the recorded R environment, not on the statsmodels fallback, so the library change waits for the post-E1 pinned batch. The CLI warning (PKG 7) and the docs caveat (PKG 3) ship now.
- CODE-02, STATS-6 (intervals.py change): Pinned file. No published result has fewer than two shared tasks. The CLI refuses bootstrap and bca with fewer than two shared tasks now (PKG 7); the library fix goes in the post-E1 pinned batch.
- CODE-04, STATS-5: Pinned glmm.py. The finding verified that E1's factor levels sort the same under both locale orders, so no current or planned result is affected. Post-E1 pinned batch.
- CODE-08: Pinned glmm.py. It only affects callers who rely on NumPy's global random state through the statsmodels backend. Post-E1 pinned batch.
- CODE-09 (library input guards): Touches six pinned library files, and valid inputs are unaffected. The CLI-level guards (same model passed twice, too few shared tasks) ship in PKG 7; the library guards go in the post-E1 pinned batch.
- CODE-11: Pinned files and a performance-only change; the finding measured it as adequate at 100 models by 500 tasks by 5 runs. Bundle it with the post-E1 rank.py change, which re-banks E2 anyway.
- STATS-3 (rank.py change): Pinned file. Per REVIEW_LOG N2 and D-039, the marginal intervals back no reported number. The own-critical-value rule ships unpinned in PKG 8, and the defect is disclosed by PKGs 3, 7 and 17. E2 is re-banked after E1.
- STATS-4 (power.py change): Pinned file, and its effect is a conservative MDE. A CLI note on mixed run counts (PKG 7) and a docs caveat (PKG 3) ship now; the estimator fix goes in the post-E1 pinned batch.
- ENG-04 (power.py part), ENG-05 (critical-value floor in rank.py): Pinned files. The CLI one-run fallback and the rank cautions ship in PKG 7, and the studentized module in PKG 8 replaces the floor.
- REPRO-1 step 6 (deterministic summation in rank.py): Pinned file. The verify diagnostics (PKG 6) and the documented configuration (PKG 3) ship now. Byte equality stays the criterion, with no tolerance (rules 13 and 14).
- STATS-2 step 8 (new E0 rank cells by amendment): Needs a new frozen amendment before any data, plus CPU time that E0 part 2 and E1 hold. It comes next round, informed by PKG 8's exploratory artifact.
- ENG-09 part c (demo CSV as package data, report --demo): FI-03's clone-based offline quickstart (PKG 3) covers first contact without shipping fixture data in the wheel.
- ENG-10 part a, NEXT-07, NEXT-08: Carrying Inspect metadata, subgroup breakdowns and family clustering change the adapter contract and add exploratory analyses; NEXT-08 also needs a banked artifact and claims. Deferred until after the E1 launch, so they do not add src/ churn before the run code is fixed.
- NEXT-04: A drift monitor needs a frozen monitoring plan and repeated model runs within the caps, and the brief forbids installing schedulers. Not responsibly doable this round.
- NEXT-06: The HTML report moves SVG code out of src/noisefloor/report.py while PKG 10 is changing that file, and widens the library's surface. Revisit after PKGs 10 and 7 merge.
- HYG-10, DOCS-03 (renaming the distribution): The distribution name is in uv.lock, which is pinned. The install-from-GitHub note (PKG 3) and the Needs Raj item (PKG 1) ship now.
- HYG-11 (version bump): Changes pinned uv.lock and four hard-coded places. The CHANGELOG ships in PKG 15; the bump comes after E1.
- ENG-06, HYG-04 (new inspect or zstd extra in pyproject): Adding an extra changes the pinned uv.lock. Docs notes (PKG 3) and one-line error messages (PKGs 7 and 12) cover it instead.
- SEC-4 step 5 (bind only what the runner needs): Could break the llama-server runner, which cannot be tested here without the pinned build. Do it after a local pilot batch or after the E1 arm.
- SEC-7 step 3, SEC-5 step 5 (shared secret-name module used by the tools): The sandbox moves to an allowlist and the client keeps one extended denylist, so a shared module is not needed this round, and it would couple PKGs 4, 5 and 9.
- SEC-2 step 4 (screening answers with the secrets patterns): Optional, and not needed for confinement. It would make the arm depend on tools/secrets_scan.py while PKG 9 is changing it; revisit after both merge.
- REPRO-8 (new CI job and CLAUDE.md edit): A new CI job or an every-push trigger conflicts with D-015, Raj's instruction on CI scope, until he approves; and CLAUDE.md changes only on Raj's instruction. make verify ships in PKG 9, and the approval request goes in Needs Raj.
- HYG-03 (separate CI step, Dependabot): Putting secrets-scan into make ci meets rule 6 without changing the workflow's shape (D-015). Dependabot must never cover pip or uv, because uv.lock is pinned; for actions it is enabled only if Raj asks. SHA pinning is optional in PKG 9.
- CODE-06 part (evalstats bounds subcommand): report already renders the policy bounds and gains --status-col and --ambiguous in PKG 7. A separate subcommand would add CLI surface and a required README line for little gain.

## 2026-12-23: preliminary release review of eb85572 (G12; verdict BLOCK)

An independent reviewer read eb85572 before the last packages merged. Its verdict was not banked
as artifacts/review/latest.json; the final release review reads the final commit. Blocking:

- B4: G10 passed a hand-typed number in a validation summary whose source was not banked:
  `tools/validity_summary.py --check` printed "nothing banked yet" and exited 0, which G10 read
  as a reproduction. Fixed (e637a8f, cdfee48, 5b4350b, 391113d, 2f2e254): `--check` fails on a
  summary with no banked source and writing refuses while one exists; G10 accounts for every
  artifact a claim cites and holds what a derived check copies from the bank; the G6 summary
  recounts its failed fits, which G6 checks; G8 requires E3 bounds from exactly the boards
  (D-062).
- B5: G5 and G10 did not re-derive the coverage and MCSE fields of the E0 coverage artifacts, so
  an edited coverage with its count unchanged passed every check. Fixed (847608d, a45a10a,
  c283035, d5ed4ad): G5 re-derives each cell's coverage and MCSE from its counts, holds each
  cell's params and position to its frozen grid, refuses stray coverage files, and re-derives
  each cross-check's absolute difference (D-062).
- B6: README.md still offered a cap raise as a route to G7 and said the rank intervals hold for
  every entry at once, claims that CORRECTIONS.md withdraws (D-057, D-051). Fixed (d6eec54,
  4a6398d): README says that no cap the brief allows lets the slice reach G7's count, and that
  the intervals are built to hold at once, with the caveat on their critical value.

New, non-blocking:

- N24: README.md said E0 part 2 was paused; it resumed on 2026-12-23. Fixed (0740f6e).
- N25: docs/examples/ci-gate.yml ran `evalstats gate`, which the CLI did not have. Fixed
  (9c2728b).
- N26: `make verify` ended with `VERIFY: PASS` when the cross-checks were skipped, and
  docs/INTEGRITY.md section 9 left the cross-check step out. Fixed (9d22095, 07b76da).
- N27: STATUS.md's G13 row said 24 references were verified; citecheck verifies 31. Fixed in the
  STATUS.md update before the final review.

Still open and logged: N2, N17, N18, REPRO-4.

Changes under `src/` from the audit round's base (9f4b700) to the final packages, none of them in
the analysis-code pin, which stays b6b0e09229761233, and with `uv.lock` unchanged (D-047 item 3):
in evalstats, `__init__.py`, `__main__.py`, `adapters/inspect.py`, `cli.py`, `gate.py`,
`multiplicity.py`, `passk.py`, `plan.py`, `rank_studentized.py`, `readers.py`, and `report.py`;
in noisefloor, `claims.py`, `claude_arm.py`, `client.py`, `demo.py`, `e0_crosscheck.py`,
`e0_validity.py`, `orchestrate.py`, `reanalysis/__main__.py`, `reanalysis/e2.py`,
`reanalysis/report.py`, `report.py`, and `sandbox.py`. No study row comes from this checkout's
`src/` (D-046 items 2 to 4).

## 2026-12-23: first-visit audit of ba23b1d (read-only; not a G12 review)

Four lenses read the pushed branch as a first visitor would (a cold open on phone and desktop, a
trial from a fresh clone, a senior evals engineer, a technical investor), and a completeness
critic checked what they missed. None found anything broken. Fixed:

- The gate compared task sets only, so a crashed run that left no row inside a task went
  uncounted, and the CI draft suggested a margin far below a typical MDE. Fixed (fe4b92c, D-065).
- `compare`, `rank`, and `power`, and four examples, printed synthetic results without a label.
  Fixed (da67516).
- CI did not run the claim, freshness, and preregistration checks that the README's badges
  state. Fixed (1684a4d, D-064).
- The README called the PyPI project named evalstats unrelated; led with study codes; mixed
  per-pair and simultaneous results in its headline; did not say uv is needed or that
  `make setup` replaces `.venv`; and left out the rank tie caveat and that reviews so far were by
  reviewer agents. Fixed (5b6f305).
- The hero figure's text showed below 10 px in GitHub's 324 px phone column, and the first
  screen's tables, diagram, and CLI block were clipped on a phone. Fixed (582ffc3, D-066).
- `plan` could recommend more tasks than the input has without saying so. Fixed (be6fbfe).
- The first screen did not say which data each board is, the rank intervals' task set was
  described as the tasks every entry attempted, and the status had no date. Fixed (c41fca8,
  D-067).

New, non-blocking, open:

- N28: `--ambiguous` takes one or more values, so placed before the input path it takes the path
  as a status, and argparse then reports a missing input; the option's help says to put the
  path first.
- N29: in Python, an unknown model's SchemaError does not list the models, and errors for
  non-numeric or out-of-range outcomes show pandas text; both are in pinned `schema.py`, so they
  wait for the pin to lift after E1.
- N30: `decompose` without a GLMM backend raises a bare ModuleNotFoundError in Python (pinned
  `glmm.py`); the CLI turns it into an install hint.
- N31: on small evals, `evalstats report`'s rank table can show an order that its paired interval
  does not support; the caution that says so follows the adjacent-orderings table instead of the
  rank cells.
- N32: some library messages cite this repository's internal labels (E0 part 2, decision ids),
  which mean little to a user of the library alone.
- N33: CLI help lists the reader options before each command's own, several options show no
  default, `--help` loads the analysis modules first, and `decompose` prints no progress.
- N34: the README's section order puts the build story before the results and method sections.
- N35: the gate prints its MDE note on rows that show no MDE, and its JSON gives the one-sided
  level unrounded.
- N36: the confidence reports put provenance and the reading guide before the Summary, with no
  links to jump to it.
- N37: the README's Key results and noise-floor tables are wider than a phone's README column.

Still open and logged: N2, N17, N18, REPRO-4, and N28 to N37.


## 2026-12-23: release review of 87ced15 (G12; verdict BLOCK)

The release review read 87ced15, and its verdict is banked as artifacts/review/latest.json. It was
the day's second reviewer run against a cap of one (N46, D-068). Blocking, B8 to B10 fixed with tests
and B7 with a CORRECTIONS.md entry (D-069 corrects "each fixed with a test"):

- B7: CORRECTIONS.md had no entry for the corrected description of the SWE-bench Verified rank
  task set (c41fca8). Fixed (1b925a9): the entry covers it and N38's like correction.
- B8: G12 and `make review` accepted a symbolic `reviewed_commit` such as HEAD, so a review
  appeared to cover code changed after it. Fixed (784b4b1): both require a full commit id that
  git resolves to itself.
- B9: `make test` failed at 87ced15, so G1 and G3 failed while STATUS.md reported both PASS: a
  test still pinned the CI step name from before D-064, and the doc-link checker took a line of
  docs/PLAN.md that holds an inline three-backtick code span for an opening fence, which hid a
  later heading's anchor; a README reflow put the link to that anchor on one line, where the
  checker reads links, so it failed. Fixed (784b4b1): the test follows D-064, and the checker
  follows CommonMark's fence rule (a backtick fence's info string holds no backtick).
- B10: G3 matched ci.yml as raw text, so a comment satisfied it. Fixed (784b4b1): G3 reads the
  workflow's YAML structure with comments removed, and reads the Makefile's `ci` prerequisites
  without comments (D-068 item 1). A check of the fix found layouts and Makefiles that still
  passed; G3 now pins ci.yml and reads the Makefile through make's database (D-069).

New, non-blocking:

- N38: pair intervals were described as paired on the tasks both entries attempted; on SWE-bench
  Verified a task where an entry has only errored samples drops out of that entry's pairs, so
  some pairs use fewer tasks. Fixed (1b925a9): docs/REPORT.md, both leaderboard reports, and the
  gap figures say "a scored run", and CORRECTIONS.md records it. docs/REPORT.md's Method sentence
  on `cluster_t` was missed and is fixed with D-069.
- N39: `evalstats decompose` and docs/examples/04_variance_decomposition.py printed results from
  synthetic rows without the label. Fixed (1b925a9).
- N40: README.md and docs/examples/ci-gate.yml overstated how often a candidate that changes
  nothing fails at a margin below the MDE. Fixed (1b925a9): both say how often it fails at the
  MDE and that it fails more often below it; D-069 adds that this holds for the paired t test's
  MDE (`evalstats power --exact`) and says "about".
- N41: README.md said CORRECTIONS.md withdraws the rank docstring's statement; it withdraws
  REPORT's. Fixed (1b925a9): the README says where the statement was withdrawn and that the
  pinned docstring keeps it until the fix.
- N42: G12 and `make review` passed a non-blocking item with no id, which read as the word "None".
  Fixed (784b4b1): every item needs an id such as N12 or REPRO-4.
- N43: claimcheck skipped mermaid blocks, whose text GitHub renders as a diagram. Fixed
  (784b4b1).
- N44: no check compared docs/api/evalstats.md with the output of `tools/apidoc.py`. Fixed
  (784b4b1): a test does.
- N45: prereg 0005's sentence that no commit changes `src/` or `uv.lock` while E0 part 2 runs was
  departed from without a dated amendment file. Open: D-047 records the departure, docs/REPORT.md
  reports it as a deviation, and an amendment written now would postdate it.
- N46: the usage ledger had no entry for the preliminary release review, so with this review the
  day had two reviewer runs against a cap of one. Recorded: both runs are in
  artifacts/usage/ledger.jsonl, so `make budget` reports the day as exceeded and G14 fails. The
  main session now logs each review run before it starts the reviewer, with `tools/review.py
  --log-run`, which refuses once the day's run is logged (this entry first said "used"), and
  commits the line; the reviewer's first
  step checks that HEAD logs a run that day that no review dated that day has used, and G12
  requires the reviewed commit to log a run on the review's day and counts the reviews dated that
  day against those runs (784b4b1, dc0effa, 07aa96b; D-068, D-069, D-070). How to treat the
  overrun is under Needs
  Raj.
- N47: G13 counted the claim-marker comments as REPORT words. Fixed (784b4b1): G13 counts words
  outside code blocks and HTML comments.
- N48: CHANGELOG.md did not state D-065's missing-run rule or the synthetic labels. Fixed
  (1b925a9).

Still open and logged: N2, N17, N18, REPRO-4, N28 to N37, and N45.

Changes under `src/` from the first-visit audit's base (ba23b1d) to 1b925a9, none of them in the
analysis-code pin, which stays b6b0e09229761233, and with `uv.lock` unchanged: in evalstats,
`cli.py` and `gate.py`; in noisefloor, `reanalysis/report.py` and `report.py`.

## 2026-12-23: check of the fixes for the 87ced15 review (not a G12 review; D-069)

Four finders tried to break the fixes in e316e25, and a verifier tried to refute each finding.
None of the findings changes a banked result or a reported number. Confirmed and fixed:

- The review cap: `--log-run` appended its ledger line after the reviewed commit, so the next
  review could not pass both G12 and G14; the count and the append were not locked; days were
  read from the timestamp's text rather than in UTC; and a bad ledger, setting, or latest.json
  crashed the tool. Fixed: the run is logged and committed before the review, the reviewer only
  checks it (`--check-run`), G12 requires the reviewed commit to log a run on the review's UTC
  day, and the tool locks, counts UTC days, and fails closed.
- Issue ids: G12 took any id-shaped word, such as G13 or D-068, for a logged issue. Fixed: ids
  are B, N, or an audit prefix and a number, and a non-blocking id must open a list item here.
- G3: valid YAML layouts, push filters, a job needing a skipped job, decoy text, and environment
  settings still passed the workflow reader, and the Makefile was still read as text. Fixed: G3
  pins ci.yml by SHA-256 and reads the Makefile through make's own database, refusing settings
  that let a failing check pass.
- G13's upper bound had loosened by the claim markers' words. Fixed: both bounds are at least as
  strict as before.
- Records: the README license line's change had no CORRECTIONS.md entry; "each fixed with a
  test" was false for B7; STATUS.md said the R tests ran in every prepush phase and that the
  day's review runs were logged as they ran; B9's mechanism was misstated; docs/REPORT.md's
  Method sentence on `cluster_t` still said "attempted"; the margin advice, the CHANGELOG's
  synthetic-label line, and `evalstats rank`'s dropped-task message were imprecise. Each is
  fixed; the five changes to public documents and messages have CORRECTIONS.md entries (D-069
  item 6), and the records are corrected in place. (This bullet first said every item had an
  entry; D-070.)

Refuted: that TB2's "scored run" wording is wrong (on TB2 every trial is scored, one without a
reward as a failure), and that per-ref cancellation in ci.yml breaks G3's property.

Changes under `src/` in this round: `evalstats/cli.py` (the rank message) only; the analysis-code
pin stays b6b0e09229761233, and `uv.lock` is unchanged.

## 2026-12-23: second check of the fixes for the 87ced15 review (not a G12 review; D-070)

Three finders tried to break the fixes in dc0effa (the review cap and G12, G3, and the records),
and a verifier tried to refute each finding. None of the findings changes a banked result or a
reported number. Confirmed and fixed:

- The review cap: one logged run covered any number of reviews on its day, since `--check-run`
  and G12 asked only whether the day had a logged run. Fixed: they count the reviews dated on a
  day against the runs logged that day, so one run covers one review, and every review is
  committed before the next run. `--validate` could still crash (an out-of-range date, a lone
  surrogate, deeply nested JSON); `--check-run` missed a staged, assume-unchanged, or excluded
  ledger change; the `--log-run` lock coordinates one working tree, not every worktree or clone;
  and an id in a code block or an HTML comment counted as a log entry. Each is fixed with a test,
  and the lock's scope is stated.
- G3: make's database, read as text, still passed Makefiles that let a failing check pass
  (`|| true`, a check's sub-target, a renamed or non-phony check, a condition on a runner
  variable, a GNUmakefile, `override MAKEFLAGS`, a `.SHELLFLAGS` define block, `.RECIPEPREFIX`,
  a Makefile that sets uv's Python, and multi-line values that forge the printed database), and
  failed a wrapped recipe line and a translated locale. Fixed: G3 pins the Makefile by SHA-256,
  refuses a GNUmakefile or makefile, and its hardened reading of make's database stays as a
  second check; the gates' make runs drop inherited make flags. A Makefile hardened another way
  (bash with `-eu -o pipefail`) or with a harmless `-` cleanup line in a check fails G3, a
  recorded trade-off (this entry first called the `-` line a hardening; D-071).
- Records: D-069 said a run that skips the logging steps is caught afterwards, STATUS.md said the
  reviewer refuses a used run, and GATES.md called the pinned ci.yml "the file a review read";
  GATES.md and D-069 said nothing lets a failing check pass; the workflow reader's docstring said
  unusual layouts fail closed; this log said every D-069 records item had a CORRECTIONS.md entry;
  gate.py's docstring and the API reference still gave the pass rate at the normal-approximation
  MDE as about `power`; `evalstats rank` under `--policy exclude` left tasks with every run
  excluded out of its dropped count and said "attempted" in its error; CORRECTIONS.md had no
  entries for 1b925a9's changes (N40, N41), and its D-069 entry misstated which rows set the
  synthetic label. Each is corrected, with CORRECTIONS.md entries for the public documents and
  messages.

Refuted: that G3 refusing a Makefile that hides no failure (bash with `-eu -o pipefail`, or a
harmless `-` cleanup line in a check) is a defect (this line first said a Makefile that makes
failures stricter; D-071). GATES.md states those refusals; D-070 records them as
a trade-off.

Changes under `src/` in this round: `evalstats/cli.py` (rank's messages) and `evalstats/gate.py`
(its docstring); the analysis-code pin stays b6b0e09229761233, and `uv.lock` is unchanged.

## 2026-12-23: final first-visit audit of f286b22 (read-only; not a G12 review; D-071)

Four finders read main at f286b22 as a first visitor would (the claims and links, the first
impression, a trial from a fresh install, and the records after D-070), and a verifier tried to
refute each finding. None of the findings changes a banked result or a reported number.
Confirmed and fixed:

- Claims: the README named G5 to G8 as the failing gates but not G12 (the latest review returned
  BLOCK) or G14 (a reviewer run over the daily cap, D-068); said every plan was committed before
  its data existed, though the leaderboards' data were public before prereg/0001, which discloses
  a scouting pass; said the usage caps are enforced in code; and listed paired comparisons by
  default as an addition, though the other library named evalstats on PyPI (Arawjo, now under
  Related work) also pairs them by default. Three documents left SciPy out of the cross-checks'
  references, docs/README.md said the badges load no outside service (GitHub serves the CI
  badge), and STATUS.md's test count predated D-070.
- First impression: Key results came after the usage guide; E1's row called the Claude slice
  pending; E2, E3, and decision ids were not glossed; E3's counts did not say that they come
  before sampling error; STATUS.md had no key to its ids; and the latest commit subject ended with
  a decision id (this entry first said "led with").
- Trial: the Inspect conversion command in the README, the report, and the error messages is one
  Inspect refuses; `make demo` from the Quickstart's venv needs uv and can replace that venv; the
  API reference left out `EvalResults.from_frame` and the readers' module docstrings; example 04
  ended in a traceback without a GLMM backend; on Python 3.11 and 3.12 a command run without an
  input named it twice; options had no help text; and a header separated by tabs or semicolons
  got the hint to rename columns.
- Records: G12 never compared a day's reviews with the cap, so on 2026-12-23 (two logged runs,
  one banked review) a third, unlogged run's review would pass, and it keyed reviews by commit
  and date, so two reviews sharing both counted once. Fixed: reviews are counted by content,
  against the day's logged runs and the cap, with tests; D-069 item 2 and tools/review.py say
  what still escapes. Text after an HTML comment counted as a list item, and a committed review
  that is not UTF-8 stopped the count for good; both are fixed with tests. G3's messages called
  the pinned files "the reviewed file", "used" meant "logged" in three records, four records
  cited D-069 alone, a `-` cleanup line was called a hardening, a docstring said any `define`
  is refused, and the CHANGELOG said `rank` counts the emptied tasks, which only its summary line
  does, not its JSON (this entry first said that the CHANGELOG said `rank`'s JSON counts them);
  each is corrected.

Refuted: that CITATION.cff's release date must change now (CLAIMS-6); Raj's tag sets it (Needs
Raj item 6).

Changes under `src/` in this round: `evalstats/cli.py`, `evalstats/readers.py`, and
`evalstats/adapters/inspect.py`; the analysis-code pin stays b6b0e09229761233, and `uv.lock` is
unchanged.

## 2026-12-23: check of the D-071 fixes (read-only; not a G12 review; D-072)

A code finder and a prose finder read 36047de, the fixes of the final first-visit audit, and a
verifier tried to refute each finding and corrected the proposed fixes where they were wrong.
All were confirmed, and none changes a banked result or a reported number. Fixed:

- Command line: the CHANGELOG and D-071 said that every option's help gives its default, but
  only the options that had no help text gained one. A help formatter now names every option's
  default unless its help already describes it, with a test over every subcommand. The hint for
  a semicolon-separated header named a fix that fails for a `.tsv` file, which is read with
  tabs; it now names both.
- G12's list items: D-071's comment filler made `- <!-- note --> N9: ...` stop opening with N9,
  though it renders as an item that does, and a comment that never closes still hid nothing, so
  an id after it counted though nothing after it renders. Comments are now read as CommonMark
  reads them, with tests, and docs/GATES.md states the reading.
- Records: two CORRECTIONS.md entries misquoted their sources (REPORT.md and docs/evalstats.md
  on reading `<dir>`, and "only if" quoted as "if"); this log's D-071 section misquoted the
  CHANGELOG and said the commit subject led with a decision id; D-071 item 2 said the README
  moved closer to the brief's order; REPORT's deviation from prereg 0005 did not name D-071; and
  CORRECTIONS.md rested a statement on a wheel that was read but not banked, which
  artifacts/citecheck.json now banks. Each is corrected, the records with notes of what they
  first said.

The verifier of the help finding advised narrowing the claim instead of changing `src/`; the
semicolon hint changes `src/` in any case, so the formatter adds no further departure from
prereg 0005 (D-072 item 5). Changes under `src/` in this round: `evalstats/cli.py` and
`evalstats/readers.py`; the analysis-code pin stays b6b0e09229761233, and `uv.lock` is
unchanged.

## 2026-12-23: pre-review audit of 35d765e (read-only; not a G12 review; stopped part way; D-074)

Four auditors read 35d765e with the reviewer's lenses, each followed by a verifier. Raj asked
to wrap up before the verifiers of the prereg and gate lenses returned, so those findings are
listed as reported, not verified.

- STATS-8 (blocking as found): prereg 0001 breaks score ties by entry name, but TB2's order
  follows floating-point rounding at exact ties. Confirmed; no reported number changes. Not
  fixed: reported as a deviation in REPORT, and the order is fixed at E2's next banking (D-074).
- STATS-9 (blocking as found): two REPORT sentences kept the withdrawn joint-error claim of the
  rank intervals. Confirmed. Fixed (D-074), with a CORRECTIONS.md entry.
- HYG-15: docs/DATA.md gave the TB2 test fixture no retrieval date of its own. Confirmed. Fixed.
- HYG-16: STATUS's usage line left out the E1 dry run's 48 runs. Confirmed. Fixed.
- HYG-17: artifacts/README.md did not label the pilot runs exploratory, and pilot.py's docstring
  says the rows carry `"exploratory": true`. Confirmed. The README is fixed; the docstring waits
  for the next change under `src/`.
- CODE-13 (reported, not verified): G13's first-screen checks can be met by the badge SVGs and
  the synthetic Quickstart excerpt, and full mode compares badge files that `make report` never
  writes. Not fixed.
- CODE-14 (reported, not verified): G2 reads only top-level ruff excludes and mypy overrides in
  pyproject.toml, not `[tool.ruff.lint]` excludes, `[tool.mypy]` `ignore_errors`, or separate
  ruff and mypy config files. Not fixed.
- CODE-15 (reported, not verified): G1 reads only coverage's `source` and `omit`, so
  `[tool.coverage.report]` exclusions, a `.coveragerc`, or pragmas could raise line coverage.
  Not fixed.
- SEC-9 (reported, not verified): the secrets scan reads blobs in git history but not commit or
  annotated tag messages. Not fixed.
- HYG-18 (reported, not verified): `make budget` sums signed cash entries, so a charge offset by
  a negative row reads as zero. Not fixed.
- DOCS-12 (reported, not verified): REPORT's deviation from prereg 0005's `src/` rule names
  D-045, D-047, D-071, and D-072, but commits of D-065, D-066, and D-068 to D-070 also changed
  `src/` after G6 started. Not fixed.
- REPRO-12 (reported, not verified): the E0 cross-checks appear under prereg 0003 and
  coverage.json in README's key results, but no plan fixed them and they carry no exploratory
  label. Not fixed.
- REPRO-13 (reported, not verified): prereg-verify and G11 read only an artifact's `prereg`
  field, not its `amendment` field. No current violation. Not fixed.
