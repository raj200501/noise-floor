# Artifacts

Banked results. Every reported number in README.md and docs/REPORT.md is produced by a committed
script from a file here, and `claims.json` registers each one with its file, JSON pointer, and the
file's SHA-256 (`make claimcheck` and `make freshness` check them). Contracts that the ship gates
read are in docs/GATES.md. The usage ledger is `usage/ledger.jsonl`.

## What each file records

Provenance differs from file to file; each kind of file records what is listed here.

- E2 inputs, `e2/<board>/manifest.json`: the source URL; the pin (the dataset revision for
  Terminal-Bench, the archive's SHA-256 and ETag for Epoch AI); the retrieval date; the license;
  the snapshot and file hashes; the fetch failures; and the commands that fetched the data and
  built the snapshot.
- E2 results, `e2/<board>/results.json`, and E3 on the public boards, `e3/bounds.json`: the
  preregistration, the amendment where one applies (the Epoch AI results), and the confirmatory
  flag. `results.json` also records the bootstrap seed and number of resamples.
- E0 part 1, `e0/coverage.json` (synthetic data): the generator command, the preregistration,
  and the list of amendments. Its rows, `e0/raw/<cell>.jsonl` for the part 1 cells, hold
  replicate values only.
- E0 part 2 rows in `e0/raw/` and G6 rows in `g6/raw.jsonl` (synthetic data): each row carries
  its seed and a stamp with the commit, the analysis-code hash, the environment id, the time, and
  whether `src/` was clean. `e0/raw/environments.json` and `g6/environments.json` give the
  versions behind each environment id (Python, NumPy, SciPy, pandas, R, lme4, Matrix, BLAS,
  LAPACK, the `src/` tree, and `uv.lock`).
- `e0/crosscheck.json` (synthetic data): the generator command, the Python version, and each
  check's reference implementation, with the scipy or statsmodels version where the reference
  is one of those. It records no git SHA, code hash, or R or lme4 version: the checks against
  lme4 called directly from R name no version.
  `uv run python -m noisefloor.e0_crosscheck --check` reruns the checks and compares their
  values, and the claims that read this file, with what is banked; it writes nothing.
- `e2/noise_floor.json` (exploratory): its generator script. `headline_cells.json`: its
  preregistration and the E0 cell that checked the method behind each headline number.
  `method_pilots/` (exploratory, synthetic data): each pilot's command, design, and settings in
  `manifest.json`; the rows carry their seeds.
- Pilot runs in `pilot/` (exploratory, not preregistered: the pilot p1, the screenings s2 and s3,
  and the E1 dry run, all on this project's procedurally generated mock tasks): each run row has
  a provenance block with the git commit and dirty flag, the configuration hash, the model
  repository, revision, file, and SHA-256, the runtime, the platform, and the sandbox. The dry
  run's rows carry `"exploratory": true`; the p1, s2, and s3 rows carry `"phase": "pilot"`
  instead. `pilot/e1-dry-batches.jsonl` lists the dry run's batches and has no such block.
- `demo/readme-excerpt.txt` (synthetic data): an abridged `evalstats report` run on
  fixtures/demo/synthetic_results.csv, written by tools/readme_excerpt.py; `make reproduce`
  checks that it is current.
- `citecheck.json`: for each reference, the retrieval date, the final URL, the page title, and
  the SHA-256 of the content seen. `review/latest.json`: the latest release review's verdict and
  the commit it reviewed.

The E2, E3, and E0 part 1 files record no git SHA, code hash, or environment (docs/REVIEW_LOG.md
N18; DECISIONS.md D-040); those fields are added when E2 and E3 are banked again. They reproduce
from committed inputs instead. `uv run python -m noisefloor.reanalysis verify`, which
`make reproduce` runs, recomputes every E2 result and the E3 bounds from the pinned snapshots and
requires byte-identical JSON; DECISIONS.md D-052 item 1 records the one value that differs in its
last digits on a single CPU. `uv run python tools/e0_coverage_check.py` banks E0 part 1 again
from its rows into a temporary directory and compares the bytes. E0 part 1 is banked again
through its generator, which adds its `synthetic` label, after E0 part 2 and G6 are banked
(DECISIONS.md D-052 item 3); until then that comparison reports the label and the provenance
fields the generator now writes.
