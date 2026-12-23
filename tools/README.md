# tools

Scripts that check this repository and run its studies. They are not part of the evalstats
library and are not packaged. Most run through a `make` target from the repository root; the
first group is for anyone who wants to check the results, and the rest are for maintaining the
build and running its studies.

## For readers: check the results yourself

`make verify` runs `make reproduce`, `make crosscheck`, `make claimcheck`, `make freshness`,
`make citecheck`, `make prereg-verify`, and `make secrets-scan` in one command, and ends with
`VERIFY: PASS`, or `VERIFY: FAIL` and the names of the steps that failed. `make reproduce`
recomputes each board's E2 results, the E3 bounds included, from the pinned snapshots and checks
the figures, the leaderboard reports, and the derived summaries, writing nothing;
`make crosscheck` reruns the E0 cross-checks against statsmodels, SciPy, and R's lme4
(docs/INTEGRITY.md, section 9). The scripts in this group:

- `doctor.py` (`make doctor`): what this machine can run and which model backends are usable;
  standard library only, so it runs before `make setup`, and it names environment variables
  without printing their values.
- `prereg.py` (`make prereg-verify`): checks the hash chain of the frozen preregistrations and
  that each was committed before the data that cites it. Its `freeze` command, which appends a
  preregistration to the chain, is for maintainers.
- `claimcheck.py` (`make claimcheck`): every result number in README.md and docs/REPORT.md is a
  registered claim tied to a banked artifact, or a narrow exemption.
- `freshness.py` (`make freshness`): every claimed number equals what its artifact says now.
- `citecheck.py` (`make citecheck`): validates the banked citation record,
  artifacts/citecheck.json, offline.
- `noise_floor.py` and `validity_summary.py`: build derived artifacts from banked ones (an
  exploratory noise-floor table for each reanalyzed leaderboard, and the pass or fail of each
  banked E0 part 2 cell and G6 component); with `--check`, which `make reproduce` runs, each
  fails if a fresh build differs from the banked file. `validity_summary.py --check` also fails
  on a summary whose source is not banked, and writing refuses while one exists.
- `refdoc.py` (`make refdoc`): writes docs/REFERENCES.md from the banked citation record; with
  `--check`, which `make reproduce` runs, it fails if the file is not current.
- `readme_excerpt.py`: writes artifacts/demo/readme-excerpt.txt, the part of `evalstats report`'s
  output on the demo fixture that the README quotes; with `--check`, which `make reproduce` runs,
  it writes nothing and fails if the README's excerpt is not current.

See docs/INTEGRITY.md for how the integrity checks work.

## For maintainers: gates and generators

- `ship_check.py` (`make ship-check`): the ship gates of docs/BUILD_BRIEF.md section 6 on a fresh
  clone; `--fast` skips the slow steps and does not count (docs/GATES.md).
- `prepush.py` (`make prepush`): `make setup` and `make ci` on a fresh clone of HEAD before every
  push (DECISIONS.md D-015).
- `secrets_scan.py` (`make secrets-scan`): looks for credential patterns, and for the values of
  sensitive environment variables set in the shell, in every tracked file and in the git
  history; it reports file and pattern names only, never a matched value.
- `budget.py` (`make budget`): checks that the usage ledgers respect every cap in budget.toml and
  that no cash was spent.
- `review.py` (`make review`): the independent review of docs/BUILD_BRIEF.md section 10.1
  step 8. `--log-run LABEL` logs a review run in the usage ledger, or refuses once the UTC day's
  cap is used; the main session runs it and commits the line before it starts the reviewer, whose
  first step, `--check-run`, stops the review unless HEAD logs a run for the current UTC day
  that no review dated that day has used (D-069, D-070).
- `apidoc.py` (`make apidoc`): regenerates docs/api/evalstats.md from the docstrings.
- `prereg_blocks.py`: writes the JSON blocks of the E1, E0 part 2, and G6 preregistrations from
  design parameters set in DECISIONS.md and the banked method pilots; the prose around the
  blocks is written by hand.
- `e0_coverage_check.py`: reruns the recorded bank step of E0 part 1 into a temporary
  directory and compares it with artifacts/e0/coverage.json, writing nothing in the repository.
  It joins `make reproduce` when E0 part 1 is banked again with the provenance fields it checks
  (D-052 item 3).
- `rank_calibration.py`: exploratory, not preregistered (D-051): compares the fixed-se and
  studentized critical values of the simultaneous rank intervals in simulations on synthetic
  data and on the banked leaderboards.

## Study operations: the long runs

These operate the G6 and E0 part 2 studies and, later, E1 (DECISIONS.md D-036, D-043, D-046).
A contributor does not need them.

- `e0g6_driver.sh`: runs G6, then E0 part 2; each step resumes where it stopped.
- `runcheck.py`: operating checks before and during the runs; it never starts, stops, or signals
  a run, and reads nothing a run reports as an outcome.
- `stage_rows.py`: stages row files for a commit and refuses a file whose last line was cut.

## Keep-alive helpers for the hosted build session

- `wait_e0g6.sh`, `wait_e1.sh`, and `wait_until.sh`: background waiters that keep the hosted
  session that builds this repository alive while a long run goes (or until a set UTC time),
  writing a line a minute under `runs/`; each exits when its run ends or its time comes, which
  wakes the session. They are not needed on your own machine.
