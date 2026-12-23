# Integrity checks: how to use them

Three stdlib-only tools guard section 9 rules 1 and 2 of docs/BUILD_BRIEF.md (gates G10 and
G11). Each prints one line per check and ends with a PASS or FAIL line; exit code 0 means PASS.

| Command | Tool | Guards |
|---|---|---|
| `make prereg-verify` | `tools/prereg.py verify` | Preregistrations are frozen, unedited, and committed before the data that cites them |
| `make claimcheck` | `tools/claimcheck.py README.md docs/REPORT.md` | Every number in the documents is a registered claim or a narrow exemption |
| `make freshness` | `tools/freshness.py README.md docs/REPORT.md` | Every claimed number equals what its artifact says now |

All three accept `--root <repo>`; paths are relative to the root.

## 1. Freeze a preregistration

1. Write `prereg/NNNN-<slug>.md`, where NNNN is the next unused number (`python
   tools/prereg.py show` prints it) and the slug is lowercase letters, digits, and hyphens.
   Machine-readable parts go in fenced blocks such as ` ```json e0-grid `; they must parse.
2. Freeze it: `python tools/prereg.py freeze prereg/NNNN-<slug>.md`. This appends an entry to
   `prereg/CHAIN.jsonl` with the file's SHA-256, the previous entry's hash, and the UTC time.
   Freeze refuses a wrong number, a second freeze, invalid JSON blocks, or a file that was
   committed with different content.
3. Commit the file and `prereg/CHAIN.jsonl` together, before any confirmatory data exists.
4. Never edit it again. The file must have exactly one commit, and the chain may only grow.

Do not keep drafts under `prereg/` with an `NNNN-` name: every such file must be in the chain.

## 2. Cite it from artifacts

A confirmatory artifact names its preregistration with a top-level field
`"prereg": "prereg/NNNN-<slug>.md"` (a JSON file under `artifacts/`) or the same field on every
row (a `.jsonl` file). A record with `"confirmatory": true` must have it. Verify checks that the
prereg file and its chain entry were both committed strictly before the first commit of the
artifact file, so commit the preregistration first and the data in a later commit.

## 3. Amend a preregistration

Never edit the original. Write a new file with front matter, then freeze it as above:

```markdown
---
amends: 0001
date: 2026-10-23
---
# 0002 Amendment to 0001: <what changed and why>
```

The amended number must be earlier and in the chain. Report the amendment as a deviation.

## 4. Register a claim

Result numbers come from `artifacts/claims.json`. Write the definitions (id, artifact, pointer,
and optionally derive, where, field, format), then fill in values and hashes from the artifacts.
The ids, files, and values in the examples below are illustrative, not results:

```bash
python tools/freshness.py --regenerate
```

```json
{
  "schema": "noise-floor/claims/1",
  "generator": "tools/freshness.py",
  "claims": [
    {"id": "example.vc.task", "artifact": "artifacts/example/variance_components.json",
     "pointer": "/components/task/estimate", "format": ".2f",
     "value": "0.31", "artifact_sha256": "<written by --regenerate>"},
    {"id": "example.runs.confirmatory", "artifact": "artifacts/example/runs.jsonl",
     "pointer": "", "derive": "count", "where": {"confirmatory": true}, "format": ",d",
     "value": "1,042", "artifact_sha256": "<written by --regenerate>"}
  ]
}
```

- `pointer` is a JSON pointer (RFC 6901) into the artifact; a `.jsonl` artifact is a list of rows.
- `derive` is one of `len`, `count`, `sum`, `mean`, `min`, `max`. `where` filters rows by exact
  JSON equality (keys may be pointers such as `/factors/harness`); `field` picks the row value.
- `format` is a Python format spec (`.2f`, `,d`, `.1%`). Floats need one. `value` is
  `format(x, spec)`, the exact string the document shows.
- Another committed script may write the file instead; `generator` must name it.

Statistics that need numpy (intervals, variance components) are computed by the analysis code
and banked in an artifact; the claim points at the banked number.

## 5. Mark a number in a document

Put the marker immediately before the number. It does not render. In this illustrative example
(the values are not results):

```markdown
Task variance share was <!-- claim:example.vc.task -->0.31 (interval
from <!-- claim:example.vc.task.lo -->0.12 to <!-- claim:example.vc.task.hi -->0.47).
```

- The rendered text after the marker must start with the claim's value exactly. Signs, percent
  signs, and thousands separators belong in the value (`-0.04`, `31.2%`, `1,042`).
- Put the marker inside emphasis (`**<!-- claim:x -->0.31**`), not outside it.
- Separate adjacent numbers with a space or a word (`0.12 to 0.47`).
- Never start a line with a marker (after indentation, `>`, or a list marker): CommonMark reads
  that line as raw HTML, and claimcheck fails it; put a word before the marker.
- A block of program output can be banked as a file and shown verbatim: a fence whose info
  string is `text from=artifacts/<file>` must equal that file, and its numbers are then covered.

## 6. Exempt a non-result number

Design parameters, thresholds, caps, dates, versions, gate and section numbers, and quotes from
the brief go in `docs/claims_exempt.toml`, one exact string per entry:

```toml
[[exempt]]
text = "at least 2,000 replicates per cell"
docs = ["docs/REPORT.md"]
category = "threshold"
reason = "G5 replicate floor from the brief, not a measurement"
```

The text must include surrounding words, every field is required, `brief-quote` text must occur
in docs/BUILD_BRIEF.md, and an exemption that covers nothing fails. Never exempt a result.

## 7. What the claim check skips

Code blocks tagged with a programming or config language, inline code containing a letter, HTML
comments and tags, link and image targets, reference labels and definitions, footnote markers,
bare URLs, arXiv ids, DOIs, hex digests, and ordered-list markers. Untagged and `text` code
blocks are checked. Numbers spelled as words, numbers inside images and SVG files, and numbers in
skipped code are not seen, so do not put results there; the reviewer checks those by reading.

## 8. Run the checks

```bash
make prereg-verify
make claimcheck
make freshness
uv run pytest -q tests/test_prereg.py tests/test_claimcheck.py tests/test_freshness.py
```

The tests include mutation cases (a fabricated number, an edited frozen prereg, an artifact
committed before its prereg, a tampered chain, an artifact changed after the document was
rendered); each must make its tool fail.

## 9. Verify everything in one command

`make verify` runs every offline check an outsider can run: `make reproduce`, `make crosscheck`,
`make claimcheck`, `make freshness`, `make citecheck`, `make prereg-verify`, and
`make secrets-scan`. It runs each step even after one fails, then ends with `VERIFY: PASS`;
`VERIFY: PASS except the E0 cross-checks, skipped (<why>)` when a step was skipped; or
`VERIFY: FAIL` followed by the name of each step that failed. After `make setup` it needs no
network and calls no model.

- `make reproduce` recomputes each board's E2 results (their q3 bounds included) from the
  pinned snapshots and checks the figures, the leaderboard reports, the reference list
  (docs/REFERENCES.md), the README's quickstart excerpt, and the derived summaries (the noise
  floor, any banked validation summary, the method pilots, and the E0 validity outputs), then
  lists what it re-derived.
  It does not rerun the E0 coverage simulations or the E1 study; ship-check's G5 to G7 check
  their banked rows instead.
- `make crosscheck` reruns the E0 cross-checks, which compare evalstats with reference
  implementations (statsmodels, SciPy, and lme4 called from R), and compares them with
  `artifacts/e0/crosscheck.json`, writing nothing. If statsmodels, R, or rpy2 with lme4 is
  missing, it prints `E0-CROSSCHECK: SKIPPED` and exits 0, and verify's last line names the
  skip instead of a bare `VERIFY: PASS`.
- `make prereg-verify` and `make secrets-scan` read git history, so they need a clone with full
  history. In a shallow clone (`git clone --depth 1`, or a CI checkout without `fetch-depth: 0`)
  both fail and name the remedy, `git fetch --unshallow`: prereg-verify reports check (d) as one
  skipped line, and the scan ends with `SECRETS-SCAN: INCOMPLETE`. Outside git (a source
  archive) prereg-verify cannot check commit order, the scan prints `SECRETS-SCAN: SKIPPED (not
  a git clone)` and exits 2. `make reproduce` writes nothing and compares in memory, so it runs
  outside git too.
- The secrets scan matches credential patterns in every tracked file and every blob in history,
  and searches for the values of secret-named environment variables and of the files that
  `*_TOKEN_FILE` variables name. It prints a pattern name and a path for each match, never a
  value.
- `make demo`, `make report`, and `make reproduce` run through `uv run --no-dev`: they need only
  the runtime dependencies, and they leave installed whatever `make setup` added.
