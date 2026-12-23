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

Each finding, with the packages that take it (status updated as packages merge):

- FI-01 (P3): README first screen is about three screens long and buries the one-sentence finding.
- FI-02 (P10): Headline figure is 1144 px tall, does not mark zero, and does not distinguish the two separated pairs.
- FI-03 (P3): Quickstart is not the offline 60-second one section 11 requires, though a 3-line version already works in about 5 s.
- FI-04 (P11): The offline demo hides its best story: the planted top two come out reversed and evalstats refuses to call either order.
- FI-05 (P3): README never says what is new compared with Miller and the cited work, or who it is for; REPORT has no byline or contributions list.
- FI-06 (P3): Show the failing coverage cell as the library catching its own failure, with the real warning.
- FI-07 (P1, P3): E1 reads as an internal status memo; present it as a frozen design with a dated commitment.
- FI-08 (P1, P3, P15): Root listing and process files read as internal noise; add a map and make each file self-explanatory.
- FI-09 (P10): Confidence report pages linked from the headline table have no figure, unexplained terms, and the reading guide last.
- FI-10 (P3, P10): Two README statements invite a statistical misreading that only REPORT resolves.
- FI-11 (P3): Related work omits the prior art on leaderboard uncertainty and power that a reviewer will ask about first.
- FI-12 (P3): REPORT abstract is one 374-word paragraph that reads as a results dump.
- FI-13 (P3): Provenance is invisible on GitHub: README does not link the claim registry or the integrity guide.
- FI-14 (P7, P12): CLI polish: --help prints raw RST backticks; the table reader fails on the project's own canary-headed snapshot.
- ENG-01 (P3, P7): decompose's default fallback (statsmodels VB) prints 95% intervals far too narrow, with no caveat and a hard-coded converged=True.
- ENG-02 (P7): Status labels other than infra_error/timeout/flagged are treated as clean; report then says no score depends on scoring choices.
- ENG-03 (P7): compare and rank ignore run status: crashed or errored runs count as 0 without notice, and scores disagree with Inspect's own header.
- ENG-04 (P3, P7): The README's sizing recipe (design_from_results, evalstats power) refuses one-run data: every SWE-bench pair, 6 of 65 TB2 pairs.
- ENG-05 (P7, P8): Rank intervals claim sure orderings on tiny designs; the caution exists only in report, not in rank or rank_confidence.
- ENG-06 (P3, P7): Optional dependencies fail late: decompose prints a raw traceback without a GLMM backend, and current Inspect .eval logs need zstandard.
- ENG-07 (P7): --json output drops the verdicts the Markdown shows (could rank first, holds under every scoring, robust, cautions) and all warnings.
- ENG-08 (P1, P13): No CI regression gate; backlog item 1 as specified would pass any underpowered regression.
- ENG-09 (P7, P12): First contact dead-ends: one model errors out, the CLI cannot read SWE-bench, and the quickstart cannot run as written.
- ENG-10 (P7, P14): Missing team features: subgroups (Inspect metadata is dropped), pass@k and pass^k, and naming the scorer in reports.
- ENG-11 (P7, P12): Error-message and CLI papercuts: no model or column lists, broken-pipe errors, nondeterministic rank default, .csv.gz refused.
- CODE-01 (P3): decompose's statsmodels fallback (the default without R) returns intervals that are far too narrow and reports components it cannot estimate.
- CODE-02 (P7): A single shared task gives a zero-width bootstrap or BCa interval that is reported as a supported ordering.
- CODE-03 (P7): evalstats report can call an ordering not supported in one section and robust to sampling error in the next.
- CODE-04 (deferred, see below): GLMM fixed-factor contributions go to 0, or lose their interval, when R's locale sorts factor levels differently from Python.
- CODE-05 (P2): After E0 part 2 banks, failing cells would warn at every success rate and suggest the wrong alternative.
- CODE-06 (P7, P14): The CLI lags the API: no mover_wilson or score command, unseeded rank and compare, raw tracebacks.
- CODE-07 (P7, P17): The API reference leaves out the method documentation and the validity warning class.
- CODE-08 (deferred, see below): decompose with the statsmodels backend reseeds the caller's global NumPy random state.
- CODE-09 (P7): Input validation gaps in the Python API produce silent wrong answers or cryptic errors.
- CODE-10 (P12): The CSV and TSV readers turn task or model ids such as NA, None, null and nan into missing values.
- CODE-11 (deferred, see below): Fast at 100 models x 500 tasks x 5 runs, but rank_confidence memory grows with tasks times models squared.
- CODE-12 (P3, P7): The known marginal-rank defect (N2) ships behind `evalstats rank --marginal` with no notice to users.
- STATS-1 (P3, P8): Simultaneous rank critical value is too small: joint pairwise coverage 0.84 at the TB2 design, rank coverage 0.87 when true scores tie.
- STATS-2 (P3, P8): E0 rank cells cannot detect a miscalibrated critical value, yet REPORT reads their 1.000 coverage as conservativeness.
- STATS-3 (P8): Marginal rank intervals count 'surely better' entries with the other entries' critical values.
- STATS-4 (P3, P7): design_from_results inflates the between-task variance when some shared tasks have a single run.
- STATS-5 (deferred, see below): Bootstrap decomposition assumes lme4's reference level is Python's sorted()[0]; under a non-C R locale the fixed contribution is wrong.
- STATS-6 (P7): Bootstrap and BCa intervals collapse to a point with one shared task and call the gap supported; BCa gets no small-design warning.
- STATS-7 (P3, P16): mde, power_at and tasks_needed use normal quantiles while the library tests with t on T - 1 degrees of freedom.
- DOCS-01 (P1, P3): README/REPORT still imply a cap raise lets the Claude slice reach G7's 150 runs; only an end-date amendment can now.
- DOCS-02 (P3): SECURITY.md says every agent runs in a Docker or OS sandbox; there is no Docker path and the Claude arm runs on the host.
- DOCS-03 (P1, P3): The name evalstats collides with an existing PyPI package in the same field; example 04's pip commands install that other project.
- DOCS-04 (P3): artifacts/README.md claims full provenance for every artifact; E2, E3 and E0 part 1 have no git SHA, code hash or environment.
- DOCS-05 (P3): docs/REFERENCES.md is stale and unlinked: 7 of 24 verified references, wrong retrieval date, one dropped entry missing.
- DOCS-06 (P3, P7): `evalstats decompose` without a GLMM backend ends in a raw traceback, and the README gives no working install command for one.
- DOCS-07 (P3, P7, P17): Known defect N2 in marginal rank intervals is not disclosed where users meet it (CLI --marginal, API reference, REPORT).
- DOCS-08 (P3): Jargon used before it is defined: E2/E3 and gate names in README, G5 and 'billing guard' in REPORT.
- DOCS-09 (P3, P10): prereg/0002 is missing from the REPORT's E3 row and from the Epoch figure captions.
- DOCS-10 (P17): The API reference points to module docstrings it neither shows nor names.
- DOCS-11 (P3, P9, P12, P15): Small accuracy nits: stale Makefile comment, read_results docstring, DATA.md bucket wording, spelling, CONTRIBUTING prerequisites.
- HYG-01 (P7): `evalstats decompose` crashes with a raw traceback after the README's plain install.
- HYG-02 (P3): SECURITY.md describes a Docker sandbox that does not exist and says every agent is sandboxed, but the Claude arm runs on the host.
- HYG-03 (P1, P9): CI does not run the secrets scan that rule 6 says runs in CI, nor the sub-second integrity checks the README headlines.
- HYG-04 (P3, P12): A plain install cannot read current Inspect `.eval` logs on Python 3.11 to 3.13, and no document says so.
- HYG-05 (P4): tests/test_sandbox.py writes under /root whenever /root exists, so `make test` errors for non-root contributors.
- HYG-06 (P15): CONTRIBUTING.md does not say that 16 pinned analysis files and uv.lock are frozen until E1 is analyzed.
- HYG-07 (P15): The sdist ships the whole research repository (4.3 MB, 374 files) under an MIT-only license label.
- HYG-08 (P3, P15): No repository map: the root's process files and the mixed tools/ directory are unexplained for newcomers.
- HYG-09 (P15): Package and citation metadata are thin: no project URLs or keywords, a deprecated license classifier, the research README as the PyPI page, and a CFF with no release date.
- HYG-10 (P1, P3): The distribution name `evalstats` may already be taken on PyPI, and renaming later changes the pinned lock.
- HYG-11 (P15): No CHANGELOG, no tags, and the version has stayed at 0.0.1, hard-coded in four places, while the library's interface changed.
- HYG-12 (P15): .gitignore misses Claude Code local state, Inspect's default log directory, and editor folders.
- HYG-13 (P9): Bootstrap leftover: tools/todo.py and the Makefile's TODO variable are dead, and the Makefile header comment is stale.
- HYG-14 (P1, P15): Rule 9's canary requirement has no recorded reading for the committed Epoch AI snapshot, which carries no canary.
- REPRO-1 (P3, P6): make reproduce fails on single-CPU machines: one bootstrap critical value differs in its last digits, and the failure names no value.
- REPRO-2 (P9): Windows-style checkouts (core.autocrlf=true) make prereg-verify report all six preregistrations as 'edited after freeze'.
- REPRO-3 (P2, P3, P6, P9): make reproduce re-derives the artifacts behind only 99 of 190 claims and passes with a tampered E3 artifact.
- REPRO-4 (P6): The banked E0 part 1 coverage artifact is not what its recorded generator produces, and it has no synthetic label.
- REPRO-5 (P3, P6, P9): Outside git (GitHub Download ZIP), make reproduce fails with a diff that looks like every figure was deleted.
- REPRO-6 (P9): In a depth-1 clone, prereg-verify lists seven false 'does not strictly predate' violations, and secrets-scan silently scans part of the history.
- REPRO-7 (P4): tests/test_sandbox.py hard-codes /root, so make test errors for non-root Linux contributors.
- REPRO-8 (P1, P3, P9): No single command or CI job runs the checks an outsider can verify; CLAUDE.md says secrets-scan runs in CI, but it does not.
- REPRO-9 (P2, P9, P17): Makefile and tools: no help target, misleading target names, and several tools act (some write tracked files) on --help.
- REPRO-10 (P3, P9): make setup installs a 552 MB dev toolchain (inspect-ai, openai) that reproduce and demo do not need.
- REPRO-11 (P11): The demo hides its punchline: the observed leader is not the planted leader, and the output never says so.
- SEC-1 (P4): Sandbox does not confine writes: the sandboxed command keeps every capability and can remount the read-only binds or leave the chroot.
- SEC-2 (P1, P5): Claude Code subject runs: keeping file tools inside the workspace depends on one untested flag, the allow rules are unscoped, and the whole ANSWER.txt is banked.
- SEC-3 (P5): Billing guard misses settings env blocks and $CLAUDE_CONFIG_DIR, and the stream check passes a child that reports no apiKeySource.
- SEC-4 (P4): Sandbox shares the host's PID namespace, /proc, /dev/shm, and Unix sockets: sandboxed code can kill the user's host processes.
- SEC-5 (P1, P9): The secrets scan is not run in CI or by prepush, despite non-negotiable 6, and it misses common token formats.
- SEC-6 (P3): SECURITY.md describes a sandbox the code does not have: there is no Docker path, and Claude subject runs are host processes with network access.
- SEC-7 (P4, P5): Environment scrubbing uses two different substring denylists that let through git config injected via environment variables, askpass helpers, URLs with passwords, and lowercase tokens.
- SEC-8 (P5): The loopback-only check for the local backend is a string prefix: http://localhost.example.com passes.
- NEXT-01 (P1, P7, P13): evalstats gate: a CI regression gate that counts crashed tasks, uses exit codes distinct from errors, and states what a pass rules out.
- NEXT-02 (P2, P7): Validation status on every interval the CLI and report print: checked, outside checked designs, no cell yet, or failed.
- NEXT-03 (P7, P14): pass@k and pass^k with task-clustered intervals and paired comparisons, plus an `evalstats score` command.
- NEXT-04 (deferred, see below): Drift monitor (stretch rung 1): `evalstats drift` with a frozen monitoring plan, Bonferroni over planned looks, and the detectable drift printed at every look.
- NEXT-05 (P7, P16): Run-budget planner: cost-aware split of tasks and runs, with exact paired-t power next to the normal approximation.
- NEXT-06 (deferred, see below): evalstats report: per-entry score intervals, scores under each policy, and a self-contained HTML format with inline SVG charts.
- NEXT-07 (deferred, see below): Subgroup and category breakdowns: per-group paired intervals with Holm adjustment and a heterogeneity test.
- NEXT-08 (deferred, see below): Cluster by task family (repositories, templated variants), matching Inspect's clustered standard errors, with an exploratory SWE-bench Verified sensitivity check.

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
