# Gate contracts

`tools/ship_check.py` implements G1 to G14 of docs/BUILD_BRIEF.md section 6. This file records
the artifact contracts it reads and the interpretations it applies (each also in DECISIONS.md).
A gate is never passed by weakening these checks; a contract may only become stricter.

## Where checks run

- Original checkout: working tree clean, nothing under `private/` tracked, and every entry of
  `artifacts/private_manifest.json` (`{"files": {"private/...": "<sha256>"}}`) matches on disk.
- Everything else runs in a fresh clone of HEAD in a temporary directory. Sub-commands get an
  environment without the variables the secrets scan treats as secrets: `SECRET_ENV`, and every
  name that `tools/secrets_scan.py` reads as a secret or a token file (a secret word such as
  TOKEN, SECRET, PASSWORD, API_KEY, ACCESS_KEY, or PRIVATE_KEY, bounded by underscores or the
  ends of the name, or a name ending in `_TOKEN_FILE`), so the variables removed are the ones
  the scan searches for. Nothing is written inside the working tree.

## G1 Build and tests
`make setup`, then `make test` with pytest's junit and JSON coverage reports forced through
`PYTEST_ADDOPTS`. Needs: tests ran and none failed; `[tool.coverage.run] source` includes both
packages; every tracked module in both packages appears in the coverage report unless listed in
`omit`; each omitted module `x.py` has `tests/contract/test_x.py` using recorded fixtures; line
coverage (covered lines / statements) is at least 85%. No test is skipped for want of R, lme4, or
rpy2: the GLMM checks the preregistrations rely on are among those tests (D-039).

## G2 Static quality
`ruff check .`, `ruff format --check .`, `mypy --strict src/evalstats src/noisefloor`. Ruff may
not exclude `src`; no mypy override may target the packages; no `# mypy: ignore-errors`; no
file-level `# type: ignore` in `src`; every `type: ignore` in src, tests, and tools is followed by
a `#` reason; no inline `mypy:` setting comment anywhere in them (D-039).

## G3 CI parity
`.github/workflows/ci.yml` has the SHA-256 that `CI_WORKFLOW_SHA256` in tools/ship_check.py pins,
and the Makefile the SHA-256 that `MAKEFILE_SHA256` pins (D-069, D-070): YAML has layouts a short
reader cannot follow, and a Makefile can hide a check's failure where no reading of make's
database sees it, so a new workflow or Makefile needs a new pin, and that code change makes the
latest review stale, so the ship-check cannot pass G12 until a review reads it. The checkout has
no GNUmakefile or makefile, which make would read first. As a second check, ci.yml, read as YAML
structure with its comments removed, runs on pushes to main and has a job whose `steps` include
a plain `run: make ci` step (no condition, `continue-on-error`, other shell, or other working
directory), in a job with no condition whose matrix names 3.11 and 3.12, excludes no
combination, and passes its version to uv (`UV_PYTHON` in the job's or the step's env, or
setup-uv's `python-version`) (B10); some valid layouts pass this reader, which is why the file is
pinned. The Makefile is read through make's own database (`make -pq ci` in the C locale, with
`CI=true` and `GITHUB_ACTIONS=true` as on GitHub's runners and no make flags from the
environment; D-069, D-070): the prerequisites make merges for `ci` cover lint, typecheck, test,
demo, secrets-scan, claimcheck, freshness, and prereg-verify, so the scan and the integrity checks
run in CI and in prepush (brief rule 6; D-053; D-064; CI checks out full history because the
scan fails on a shallow clone); each of the eight is a phony target with a recipe of its own; and
the Makefile sets none of these: `-i`, `-n`, or `-t` in MAKEFLAGS (any word of it) or a
MAKEFLAGS override, `.IGNORE` or `.ONESHELL`, SHELL, `.SHELLFLAGS`, `.RECIPEPREFIX`, or
`UV_PYTHON` at any scope, a multi-line `define` value, a target-specific or pattern-specific
variable, or an error-ignoring recipe line in `ci` or those eight targets. That reading does not
catch every way to hide a failure (`|| true`, a sub-target, a no-op recipe, a condition on a
runner variable); the pin does. `make ci` passes in the clone, run without make flags from the
environment; fast mode instead requires the results of make test, ruff check, ruff format, mypy,
and make demo, while G10, G11, and G14 check the claims, freshness, preregistrations, and the
scan.

## G4 Offline demo
`make -s demo` under a network namespace (`unshare -rn`) when the OS allows it, otherwise with
dead proxies (evidence says `env-only`), plus `UV_OFFLINE=1`, `NOISEFLOOR_OFFLINE=1`,
`NOISEFLOOR_NO_MODELS=1`. Under 180 s, the usage ledger unchanged, stdout byte-identical to
`tests/golden/demo.txt`.

## G5 Library validity (E0)
- Every preregistration in `prereg/CHAIN.jsonl` with a ` ```json e0-grid ` block is checked: one
  base grid, and amendments of it (front matter `amends: NNNN`). The base grid's cells are banked
  in `artifacts/e0/coverage.json`, each amendment's in its own `artifacts/e0/coverage-NNNN.json`
  (D-026): `{"prereg": "prereg/NNNN-....md", "cells": [{"cell", "method", "interval_type",
  "nominal", "replicates", "covered", "coverage", "mcse"}]}`. Each artifact cites its own grid,
  lists exactly that grid's cells, each once, in the grid's order (as `e0_run bank` writes them;
  claims read cells by position), and its first commit comes strictly after the grid's (D-017).
  No other `artifacts/e0/coverage*.json` may exist: `noisefloor.e0_validity` merges every
  `coverage-*.json` into its outputs, and a claim may cite any artifact, so each one must be a
  grid's artifact that G5 checks; a failure names the file. Each cell's `method`,
  `interval_type`, `nominal`, and `params` equal its grid entry's, as the bank copies them
  (`params` is an empty object when the grid gives none; claims cite a cell's task and run counts
  from it).
- Every listed cell's `replicates` and `covered` are JSON integers with 0 <= covered <=
  replicates, and its `coverage` and `mcse` are exactly what pinned `noisefloor.e0.summarize`
  writes from them: coverage = covered / replicates, then mcse = sqrt(coverage (1 - coverage) /
  replicates), as floats, or both null when replicates is 0 (`e0_run bank` writes NaN as null).
  This holds for every kind of cell in both grids, an amendment's grouped GLMM and local-arm cells
  included (`noisefloor.recovery` writes their raw lines, and `e0_run bank` summarizes them the
  same way): the kinds differ only in what counts as covered, which the recount below checks. The
  comparison has no tolerance, because G5 repeats the bank's double-precision operations in the
  same order and JSON keeps every bit of a float. A tolerance would admit a change of one unit in
  the last place, which moves a coverage printed at three decimals when it sits on a tie, as it
  does at 2,000 replicates for every odd covered count. It compares bits, so a -0.0 (printed as
  -0.000) where the bank writes 0.0 fails too. A failure names the artifact, the cell, the field,
  and the banked and re-derived values (review B5).
- `artifacts/e0/raw/<cell>.jsonl` holds one line per replicate (`i`, `truth`, `lo`, `hi`,
  `estimate`, `hit`); G5 recounts each cell's coverage from it and requires the banked count to
  match. A replicate with a missing bound counts as not covered. The line counted for an index
  is the last one written for it. Every line of a counted index carries, for a grouped cell,
  `e0_glmm_seed(group, i)`, and, for an artifact banked with stamps, that artifact's environment
  and analysis code from a clean `src/`, stamped at or after the plan's `frozen_at`; an
  amendment's artifact must name both as 16-hex strings (D-039, D-040, D-041). For a grouped
  cell whose component has a planted value its group's configuration fixes (the preregistration's
  ` ```json recovery-config ` `planted` object with the cell's `params.planted` overrides
  replacing whole top-level keys, as `noisefloor.recovery.run_e0_glmm` builds it, read by
  `g6_planted_truths`: the task variance plus half of each task-by-factor variance, the
  model-by-task and model variances, each two-level factor's effect squared over four, and a zero
  share for a factor planted at 0), every counted line's `truth` must equal that value within
  1e-12, while a component set by a dataset's own draws stays unchecked (N22, D-041).
  Limitation: the three simultaneous rank cells (`R-*-sim`) record the
  simulator's own joint verdict per replicate (`hit`, with no truth or interval), so G5 counts
  those verdicts rather than recounting them from ranks (D-040).
- Replicates at least 2,000 per cell, or 500 when `interval_type` is a bootstrap (`bootstrap`,
  `bca`, `bootstrap_max_t`, `parametric_bootstrap`) or GLMM (`glmm`, `glmm_profile`,
  `profile_glmm`, `glmm_task_jackknife`, `glmm_plugin_share`; D-033) type.
- Rule: coverage >= nominal - 0.015 - 2 * sqrt(c(1 - c)/R), with c the observed coverage.
- Headline cells come from the frozen preregistrations: the base grid's "Headline cells (...)"
  list and every amendment's ` ```json headline ` block, less the cells an amendment frozen
  before the first confirmatory E1 run lists in a ` ```json retired-headline ` block, which it
  may do only beside new headline cells of the same kinds (its ` ```json headline-kinds `) that
  test another method (another `method` or `interval_type`; for a GLMM kind, another rule in the
  amendment's own ` ```json recovery-config ` settings: `boot_interval`; the fixed rule, the task
  jackknife or the bootstrap box with its `box_interval`, which has no effect under the
  jackknife; `share_interval`; `mde_interval`), and only when a frozen amendment of the E1
  preregistration (0004) from before that run has a ` ```json analysis-code ` block (D-034
  items 13 and 16). All
  must pass, and all must appear in `artifacts/headline_cells.json` (`{"cells": [...]}`, written
  by `python -m noisefloor.e0_validity`). Every failing cell must be in
  `evalstats.validity.UNSUPPORTED_CELLS`, and `evalstats.validity.check` with the cell's own
  function (`noisefloor.e0_validity.FUNCTIONS`), interval type, and task count must name it (the
  library warns on those).
- `artifacts/e0/crosscheck.json`: `{"checks": [{"name", "value", "reference", "tolerance",
  "reference_impl", "abs_diff"}]}`, at least one against statsmodels, each within its stated
  tolerance. Each `abs_diff` is exactly |value - reference| as `noisefloor.e0_crosscheck.check`
  writes it, compared bit for bit, because REPORT cites the largest; a failure names the check
  and both values. G5 does not rerun the checks that give `value` and `reference`
  (`make crosscheck` does, with R and statsmodels).
- Property-based suite: `pytest -m property` runs at least one test and all pass.

## G6 Orchestrator validity
`artifacts/g6/recovery.json`: `{"prereg", "nominal", "config", "environment", "analysis_code", "datasets":
[{"seed", "components": {name: {"planted", "estimate", "lo", "hi"}}, "error"}], "bias": {name:
value}}`. At least 200 datasets; seeds equal the prereg's ` ```json g6-seeds ` list; `config`
equals its ` ```json recovery-config ` block and `nominal` that block's level; the components are
exactly its ` ```json g6-components ` list, and each one's coverage meets the G5 rule (a dataset
without an interval, such as a failed fit, counts as a miss); `environment.env` names the one
environment every row ran in (`noisefloor.provenance`), and `analysis_code` the one 16-hex
analysis-code hash, which prereg 0004's analysis requires and which must equal the
`analysis_code` of `artifacts/e0/coverage-0005.json` once E0 part 2 is banked (for a rerun of G6
under an amendment of its preregistration, a replaced GLMM method, the hash that a frozen
amendment of 0004 allows in its ` ```json analysis-code ` block); reported bias
equals the recomputed mean of estimate minus planted. Each banked dataset equals its row in
`artifacts/g6/raw.jsonl`; the raw rows are exactly the preregistered seeds, each stamped with the
artifact's environment and analysis code from a clean `src/` and with a stamp time at or after
the preregistration's `frozen_at`; datasets carry `converged` and `error` as their raw rows do;
and every dataset's planted value
for a component the recovery-config fixes (the task variance plus half of each planted
task-by-factor variance, the model-by-task and model variances, each
two-level factor's contribution, effect squared over four, and a zero share for a factor planted
at 0) is that value (D-039, D-041).

## G7 Factorial study (E1)
- Prereg ` ```json e1-design ` block: `{"factors": {name: [levels]}, "models": [{"id", "family",
  "tier", "backend"}], ...}` with at least 4 non-model factors.
- `artifacts/e1/manifest.json`: `{"prereg", "files": {path: sha256}}`, hashes must match.
- `artifacts/e1/runs.jsonl`: one row per task run with `run_id`, `prereg`, `prereg_sha256`,
  `started_at`, `model_id`, `day`, `factors`, `outcome` (binary), `status`, `confirmatory`. Every
  confirmatory row cites the E1 prereg with the SHA-256 of its chain entry and started no earlier
  than that entry's `frozen_at`. Counted task runs are the confirmatory runs that ran and that
  the primary analyses use (status other than `infra_error`, no `excluded` reason such as a
  Claude run served by another model ID): at least 1,000, at least 150 with a `backend:
  claude` model, at least 3 models over at least 2 families, local-arm runs on at least 3
  days, all factor levels inside the design. A run id that appears more than once fails the gate.
- `artifacts/e1/variance_components.json` (`components`: `estimate`, `lo`, `hi`, `share`,
  `share_lo`, `share_hi`) and `artifacts/e1/mde.json` (`rows`: `mde`, `lo`, `hi`), all finite
  with lo <= estimate <= hi.
- `artifacts/e1/post_check.json`, the post-E1 check of prereg 0004 item 10 (which alone applies
  item 10's labels and item 9's batch rule): it cites the E1 preregistration with its chain
  SHA-256, which predates it, has `synthetic` true, every entry of `components` on
  `datasets` 200, a `not_validated` list, and an `analysis_code` equal to
  `variance_components.json`'s `analysis_code.hash`.
- Full mode: `python -m noisefloor.analysis.e1 --verify` recomputes the tables (four GLMM fits
  with bootstrap and jackknife, so it has its own 6-hour timeout); it refuses analysis code other
  than the code G6 and E0 part 2 ran (their `analysis_code`), unless the manifest names a frozen
  amendment of the E1 preregistration whose ` ```json analysis-code ` block allows it.

## G8 Leaderboards and bounds (E2, E3)
At least 2 `artifacts/e2/<board>/manifest.json` with `source_url`, `retrieved`, `license`,
`snapshot`, `sha256` (snapshot hash checked unless the snapshot is under `private/`, where the
private manifest covers it); `docs/leaderboards/<board>.md` for each; `artifacts/e3/bounds.json`
`entries` with `source` covering every board, each entry equal to its board's `results.json`
q3 for the entry's analysis set plus `source` and `analysis_set` (so the full mode's recompute of
`results.json` covers every E3 number; D-040); and E3 on E1, `artifacts/e1/e3_bounds.json`
(`source` `e1`, non-empty `entries`, a non-empty `rankings` object, and a non-empty `adjacent`
list), written by the E1 analysis
under the E1 preregistration, which must predate it. Full mode: `python -m noisefloor.reanalysis --verify` (E1's file is
recomputed by G7's verify).

## G9 Library shipped
`uv build --wheel` gives one `evalstats-*.whl`; it installs (with its documented `glmm` extra,
which example 04 needs for a GLMM backend) into a clean venv, imports, and
`evalstats --help` works; at least 5 `docs/examples/*.py` run with the wheel's Python and no
network; `docs/api/` is generated (says so) and names everything in `evalstats.__all__`.

## G10 Claim integrity
README.md and docs/REPORT.md exist; the `claimcheck` and `freshness` make targets name both;
both targets pass. They read `artifacts/claims.json` and `docs/claims_exempt.toml` (docs/INTEGRITY.md).

Derived checks (`DERIVED_CHECKS`): in both modes G10 runs each committed command that rebuilds
derived files from banked ones and compares them, and each must exit 0 and print no SKIPPED line
(a skipped check compared nothing; as G1 fails when R-backed tests skip, the cross-checks need
statsmodels, R with lme4, and rpy2): `tools/noise_floor.py --check`
(`artifacts/e2/noise_floor.json`); `python -m noisefloor.method_pilots --check`
(`artifacts/method_pilots/summary.json`); `tools/validity_summary.py --check` (D-039, D-043: the
two validation summaries and their text tables, `artifacts/e0/summary-0005.json` and `.txt`,
`artifacts/g6/summary.json` and `.txt`; an output whose source is not banked fails it, and its
PASS line names the files it compared); `python -m noisefloor.e0_validity --check` (D-059:
`src/evalstats/data/validity.json`, the library's warnings, and `artifacts/headline_cells.json`);
`python -m noisefloor.e0_crosscheck --check` (the rows of `checks` in
`artifacts/e0/crosscheck.json`); `tools/readme_excerpt.py --check`
(`artifacts/demo/readme-excerpt.txt`, the synthetic demo output that README.md quotes, rebuilt
from the demo fixture); and `python -m noisefloor.reanalysis --verify` (each board's
`results.json`, recomputed from the pinned snapshots, and the boards' entries of
`artifacts/e3/bounds.json`, recomputed from those results; G8's full mode runs it too).

Two of these compare a file only in part (`PARTLY_COMPARED`): they recompute some of it and hold
the rest to the banked file, so that rest is compared with itself. G10 counts such a file as
compared only when that rest holds nothing; otherwise it fails, naming what no check recomputes:
- `reanalysis --verify` recomputes the entry of each board it verifies and copies every other
  entry of `artifacts/e3/bounds.json` from the bank (`merge_bounds`), so an entry from any other
  source fails G10, as does an entry that is not an object, or one from a board whose
  `results.json` the run did not compare (E3 on E1 goes to its own file,
  `artifacts/e1/e3_bounds.json`, which G8 reads);
- `e0_crosscheck --check` compares each row of `checks` with a fresh run and derives the claims
  on the file from the fresh rows with the other top-level keys copied from the bank, so a
  top-level key other than `checks`, `generator` (the tool's command), and `python` (the Python
  version it ran under) fails G10, as does either of those two holding anything else.

Claim sources (review B4): every file that numbers in the documents come from, that is the
`artifact` of each entry of `artifacts/claims.json` and the file of each `from=artifacts/<file>`
block in README.md or docs/REPORT.md, is accounted for in one of three ways:
- a derived check above compared it in this run: the check printed its PASS line, which for
  `tools/validity_summary.py` must name the file (a check that printed "nothing banked yet"
  compared nothing), and a file it compares only in part held nothing else;
- it is the coverage artifact of a frozen E0 grid (`e0_grids`), which G5 checks against raw
  data: it recounts each cell's covered count from its raw lines, re-derives its coverage and
  MCSE from its counts exactly, holds its method, interval type, nominal level, params, and
  position to the frozen grid, and requires at least the frozen grid's replicates (and the
  500/2000 floor), with a raw line for each counted index (SHIP-CHECK passes only if G5 does).
  A claim on another field of it is held only as far as G5 holds that field (`mean_width` is
  not re-derived and backs no claim);
- it is a primary record that nothing can re-derive, listed in `PRIMARY_RECORDS` with its reason
  and its sha256 (the two E2 fetch manifests, written once from raw fetches that are not
  committed). The file's sha256 must equal that pin, which no tool rewrites (the claims' hashes
  are rewritten by `tools/freshness.py --regenerate`), so a changed record needs a new pin in
  `tools/ship_check.py`; and every claim on it carries the same sha256 as its `artifact_sha256`.

A cited file with none of these fails G10, which names it and where it is cited, so a newly
claimed artifact needs an entry first. tests/test_claim_sources.py shows that G10 runs every
derived check and reads the line its tool prints, that the rules for the two partial comparisons
accept what the tools write and name what they copy from the bank, and that G5 recounts the
artifact of every grid `e0_grids` lists. The leaderboard reports, which no claim cites, are
checked by `make reproduce` and by G1's tests (D-040).

## G11 Preregistration integrity
At least one `prereg/NNNN-*.md`; each touched by exactly one commit; every artifact JSON with a
`prereg` field has that prereg committed strictly before the artifact's first commit;
`make prereg-verify` passes (hash chain in `prereg/CHAIN.jsonl`; docs/INTEGRITY.md).

## G12 Independent review
`artifacts/review/latest.json`: verdict SHIP, no blocking issues, reviewed commit a full
40-character commit id (not HEAD, a branch, or a prefix, which would follow the code; B8) equal
to HEAD or an ancestor differing only in `artifacts/review/`, `STATUS.md`, `docs/LOG.md`; every
non-blocking issue has an id, B or N and a number or an audit prefix (CODE-, DOCS-, ENG-, FI-,
HYG-, NEXT-, REPRO-, SEC-, STATS-) and a number, so neither the word "None" (N42) nor a gate,
study, or decision name such as G13 or D-068 passes (D-069), and a list item of docs/REVIEW_LOG.md,
indented at most three spaces and outside code blocks and HTML comments, opens with it (a comment
that opens a line, or opens a list item or block quote and stays open past its line, hides every
line through the one holding `-->`, or to the end of the log if none does; D-072); the
reviewed commit's usage ledgers log a review run on the UTC day of the review's `date`, and the
reviews dated that day (each committed version of latest.json and this review, counted by
content, so one review committed twice counts once and two different reviews count twice)
outnumber neither those runs nor the daily review cap (budget.toml's `claude_review_runs_per_day`
times its `cap_share`, rounded down, without the CAP_SHARE variable; D-071), so one logged run
covers one review (D-069, D-070: the main session logs and commits each run before the review
and commits every review, BLOCK or SHIP, so the run cap is recorded where a review can be
checked against it); the stdout of `tools/review.py --validate`
ends with `REVIEW: SHIP` (D-039). The drift is computed without rename detection, so a moved file
counts at both of its paths (D-041).

## G13 Documentation
README.md is not the brief and follows section 11 (name first, headline SVG, table, interval and
quickstart on the first screen; the required sections); README.md and docs/REPORT.md have no em
dashes or hype words; REPORT.md has at least 4,000 words outside code blocks and HTML comments
(claim markers do not render; N47) and at most 8,000 words outside code blocks, comments included,
as before N47, so neither bound is looser (D-069); it has the required sections, and its figures
exist; every external
URL in either file (other than this repository) is in `artifacts/citecheck.json` with
`verified: true`; `make citecheck` passes; full mode runs `make report` and requires the headline
SVG to be reproduced byte for byte.

## G14 Hygiene
Original checkout clean and `private/` untracked (see above); LICENSE, CITATION.cff, SECURITY.md,
CONTRIBUTING.md exist; `budget.toml` has `cash_usd = 0` and no cap above the brief's defaults
(`disk_floor_gb` may only rise); `make secrets-scan` clean, run with the sensitive variables
that sub-commands otherwise lose, so it also searches for their literal values and for the
contents of the files `*_TOKEN_FILE` variables name (it prints pattern names and paths only;
D-040). The scan fails on a shallow clone (`SECRETS-SCAN: INCOMPLETE`, because history before
the boundary is missing) and outside a git clone of the project (`SECRETS-SCAN: SKIPPED`,
exit 2); `make budget` passes and prints
`cash_usd = 0`. Its turn check reads the `agent_usage` rows on which the client logs a Claude
Code run's turns, and any run above the cap fails it, including one the stream check stopped at
the first message of a turn over the cap (D-037 item 2, made strict by D-039).
