# Contributing

This repository holds two things with different rules: evalstats, the MIT-licensed library in
`src/evalstats` that the package ships, and a research study whose preregistrations, banked
results, and analysis code are frozen. Please read "What is frozen" before you change anything.

## Prerequisites

- uv, which manages the environment. `make setup` runs `uv sync --locked`, so the environment
  is exactly the one in `uv.lock`.
- Python 3.11 or later.
- Optional: R with the lme4 package, for the GLMM backend that the study uses (for example, on
  Ubuntu, the packages r-base-core and r-cran-lme4). Where `Rscript` is on the path,
  `make setup` also installs the `r` extra (rpy2). Without R, lme4, and rpy2, the tests that
  need them skip, and the full ship-check fails, because its build-and-test gate (G1) allows no
  test skipped for want of R (docs/GATES.md). CI installs no R, so CI runs with those tests
  skipped.

## Setup and checks

```bash
make setup
make doctor
make ci
```

`make setup` runs `uv sync --locked` (with the `r` extra where `Rscript` is on the path),
`make doctor` reports what this machine can run, and `make ci` runs lint, the type check, the
tests, the offline demo, the secrets scan, and the claim, freshness, and preregistration checks.

While you work, run the checks for what you touched:

| Check | Command |
|---|---|
| One test file | `uv run pytest tests/test_compare.py` |
| The tests whose names match | `uv run pytest tests/test_cli.py -k report` |
| Lint one file | `uv run ruff check src/evalstats/cli.py` |
| Formatting | `uv run ruff format --check src/evalstats/cli.py` |
| Types | `uv run mypy --strict src/evalstats` |

Before you open a pull request, run `make ci`. `make prepush` runs `make setup` and `make ci`
on a fresh clone of your last commit, which is what CI does (DECISIONS.md D-015).

Two more checks go beyond the code. `make verify` runs every offline
integrity check an outsider can run (the recomputation of the leaderboard results from the
pinned snapshots, the cross-checks of evalstats against statsmodels, SciPy, and R's lme4, the claim and
freshness checks, the citation and preregistration checks, and the secrets scan) and ends with
`VERIFY: PASS` or the names of the steps that failed; docs/INTEGRITY.md describes each.
`make ship-check` runs the ship gates on a fresh clone; gates that depend on unfinished studies
fail by design, and STATUS.md has the gate table with the reason for each failure.

## What is frozen

Always frozen:

- `docs/BUILD_BRIEF.md`, the kickoff brief; its SHA-256 is in `docs/BUILD_BRIEF.sha256`.
- `prereg/*.md`. A frozen preregistration is never edited: a change is a new, dated amendment
  file that cites the original, committed before any data it affects, and reported as a
  deviation.
- Banked artifacts under `artifacts/`. They change only when the committed script that wrote
  them runs again, never by hand.

Pinned analysis code: the files listed in `ANALYSIS_CODE` in
[src/noisefloor/provenance.py](src/noisefloor/provenance.py), together with `uv.lock` and the
library versions, make up the hash of the analysis code that G6 and E0 part 2, the studies that
validate E1's analysis, ran (`noisefloor.provenance.analysis_code`). The preregistered E1
analysis, its `--verify`, and the post-E1 check run only under that hash; other analysis code is
refused unless a frozen amendment of `prereg/0004-e1-factorial.md` allows it, which is reported
as a deviation, and the final ship-check recomputes the analysis under the same pin. The pin lasts
until the E1 analysis is banked; it has no calendar date, because E1's timing is open. Some of the
pinned files are library modules in `src/evalstats`. So a pull request
that changes a pinned file or `uv.lock`, a dependency update included, waits. Open an issue
first for anything that touches them. While a study runs, a change anywhere under `src/` can
also wait (`prereg/0005-e0-glmm-cells.md` and DECISIONS.md D-047 item 3 for E0 part 2, D-048
for E1); STATUS.md says what is running.

## Good places to contribute

- Readers for more harness outputs: `src/evalstats/adapters/`.
- The command line (`src/evalstats/cli.py`), the table readers (`src/evalstats/readers.py`),
  and the Markdown confidence report (`src/evalstats/report.py`).
- Examples on synthetic or mock data: `docs/examples/`.

A change to the library's interface gets a line under "Unreleased" in
[CHANGELOG.md](CHANGELOG.md), and a change to its public names needs `make apidoc`, which
regenerates docs/api/evalstats.md.

## Installing the library

evalstats is not published on PyPI, and the PyPI project named evalstats is a different one, so
install it from this repository (DECISIONS.md D-058), in a virtual environment. The second line
installs a fixed commit:

```bash
pip install "git+https://github.com/raj200501/noise-floor"
pip install "git+https://github.com/raj200501/noise-floor@<commit>"
```

## Issues and security

Report bugs and ask questions in [GitHub issues](https://github.com/raj200501/noise-floor/issues).
Report security problems privately, as [SECURITY.md](SECURITY.md) describes.

## Rules

- Types and docstrings on every public function; tests first. `mypy --strict` and `ruff` must be
  clean, and every `type: ignore` carries a reason after it (`# type: ignore[code]  # why`).
- No hand-typed result numbers in documents: every reported number comes from a committed script
  run on a banked artifact under `artifacts/`, and `make claimcheck` enforces this.
- Confirmatory analyses are preregistered in `prereg/` before any data exists. Frozen
  preregistrations are never edited; changes are new dated amendment files.
- Synthetic or mock data is labeled as such everywhere.
- Plain writing: precise, scoped claims, no hype words, no em dashes.
- Record substitutions and interpretations in `DECISIONS.md` before acting on them, and every
  changed or withdrawn claim in `CORRECTIONS.md`.
