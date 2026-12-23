# GitHub repository settings: drafts for Raj

Drafts only (rule 8): Raj applies these by hand in the repository's settings and releases page.
Nothing here has been applied, tagged, or published. A first-visit audit read the live settings
through the GitHub API on 2026-12-23: an About description and topics were already set, both
different from these drafts, and private vulnerability reporting was off.

## About

Description, one line with no numbers:

> evalstats, a Python library for the statistics of AI eval results (paired comparisons, rank confidence, power, variance components), with confidence reports for public agent leaderboards and a preregistered factorial study.

Website: leave empty, so that the README stays the landing page.

The live description that the audit read quotes Terminal-Bench result numbers. No claim check
reads the About text, so such numbers would go stale silently if a result changed; the line
above keeps numbers out of it.

## Topics

`evaluation` `statistics` `llm-evaluation` `ai-agents` `benchmarking` `leaderboards` `confidence-intervals` `preregistration` `reproducibility` `python`

## Settings

- Keep issues enabled: CONTRIBUTING.md and the package metadata link to them.
- Social preview (Settings, General): without one, a shared link shows GitHub's generated card
  with the star count. Upload a 1280x640 title card with no result numbers (no check reads the
  card, so numbers on it would go stale silently), for example the question "How much of a
  leaderboard gap is the model?" and the repository name.
- Turn on private vulnerability reporting: SECURITY.md asks reporters to use it, and offers an
  issue with no details as the fallback while it is off.
- If Dependabot is turned on, leave its version and security updates for pip and uv off. A pull
  request that changes uv.lock changes the pinned analysis code, which the preregistered E1
  analysis refuses (CONTRIBUTING.md, "What is frozen").

## Sharing the link

- Link to https://github.com/raj200501/noise-floor#readme, so the page opens at the README
  rather than above the file list.
- The latest commit's subject shows above the file list. While the link is being read, make the
  last commit on main a reader-facing one, and give row check-ins subjects a reader can follow,
  for example "Coverage simulation progress: raw rows, not analyzed".

## First tagged release

Tag the commit to announce as v0.0.1, the version in pyproject.toml and CITATION.cff; it stays
0.0.1 while the analysis-code pin holds (CHANGELOG.md). Before tagging, check that
`date-released` in CITATION.cff is the date of that commit. Title: noise-floor v0.0.1.

Release notes:

```markdown
The first tagged state of noise-floor, which asks how much of a leaderboard gap is the model.

What it contains:

- evalstats, a typed Python library for eval results: task-paired and task-clustered
  comparisons, intervals, power and minimum detectable effects, simultaneous rank-confidence
  sets, GLMM variance components, and bounds over the ways of scoring ambiguous runs, with
  readers for Inspect AI logs, Harbor jobs, and SWE-bench reports, and the `evalstats` command
  line. Exploratory additions: a regression gate for CI, pass@k and pass^k with task-clustered
  intervals, a run-budget planner, and rank confidence sets with a studentized critical value.
  CHANGELOG.md lists the interface.
- Confidence reports for the reanalyzed public leaderboards (Terminal-Bench 2.0, and SWE-bench
  Verified from the Epoch AI Benchmarking Hub), which `make reproduce` recomputes from pinned
  snapshots.
- The E1 factorial study: its design and validation plan were preregistered (locked in advance,
  before any confirmatory data), and it has no results yet.

What it is not: a new benchmark, a ranking of anyone's agent, or a statement about why any
submission scored as it did.

Install from this tag; the PyPI project named evalstats is a different project:

    pip install "git+https://github.com/raj200501/noise-floor@v0.0.1"

The results and their limits are in README.md and docs/REPORT.md, and every changed or
withdrawn claim is in CORRECTIONS.md.
```
