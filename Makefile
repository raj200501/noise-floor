# noise-floor make targets (docs/BUILD_BRIEF.md section 10.1 step 7). `make` alone prints help.

UV      ?= uv
RUN     := $(UV) run
# demo, report, and reproduce need only the runtime dependencies (NumPy, SciPy, pandas). uv run
# syncs inexactly: --no-dev installs no dev tools and removes none that make setup installed.
RUN_MIN := $(UV) run --no-dev
TOOL    := $(UV) run --no-project python
PKGS    := src/evalstats src/noisefloor

.DEFAULT_GOAL := help
.PHONY: help setup doctor test lint typecheck ci demo prereg-verify claimcheck freshness \
        citecheck secrets-scan budget review report reproduce crosscheck verify ship-check \
        prepush apidoc refdoc

# The R extra (rpy2 for lme4) is installed only where R is present.
R_EXTRA := $(if $(shell command -v Rscript 2>/dev/null),--extra r,)

help:
	@echo "noise-floor: make <target>"
	@echo ""
	@echo "Use and verify:"
	@echo "  setup          install the locked environment (with the r extra where R is present)"
	@echo "  demo           offline demo on a synthetic fixture with planted effects"
	@echo "  reproduce      recompute E2 and E3 from the pinned snapshots and check the derived files"
	@echo "  verify         reproduce, crosscheck, claimcheck, freshness, citecheck, prereg-verify,"
	@echo "                 secrets-scan"
	@echo "  crosscheck     the E0 cross-checks against R's lme4 and statsmodels (SKIPPED without"
	@echo "                 R, lme4, and rpy2)"
	@echo "  claimcheck     every number in README.md and docs/REPORT.md is a registered claim"
	@echo "  freshness      every claimed number equals what its artifact says now"
	@echo "  citecheck      the banked reference checks in artifacts/citecheck.json hold"
	@echo "  prereg-verify  preregistrations are frozen, unedited, and older than their data"
	@echo "  report         redraw docs/figures from the banked artifacts"
	@echo ""
	@echo "Maintainer gates:"
	@echo "  test           pytest with coverage"
	@echo "  lint           ruff check and ruff format --check"
	@echo "  typecheck      mypy --strict on both packages"
	@echo "  ci             lint, typecheck, test, demo, secrets-scan, claimcheck, freshness,"
	@echo "                 prereg-verify (what CI runs)"
	@echo "  doctor         this machine's environment and usable backends"
	@echo "  budget         usage ledgers against budget.toml: no cash, caps respected"
	@echo "  review         validate and print the independent review"
	@echo "  secrets-scan   credential patterns in tracked files and all of git history"
	@echo "  ship-check     the ship gates on a fresh clone"
	@echo "  prepush        make setup and make ci on a fresh clone of HEAD, under Python 3.12"
	@echo "                 and 3.11 as CI runs them, before a push"
	@echo "  apidoc         regenerate docs/api/evalstats.md from docstrings"
	@echo "  refdoc         regenerate docs/REFERENCES.md from artifacts/citecheck.json"

setup:
	$(UV) sync --locked $(R_EXTRA)

doctor:
	$(TOOL) tools/doctor.py

test:
	$(RUN) pytest --cov --cov-report=term-missing

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .

typecheck:
	$(RUN) mypy --strict $(PKGS)

# CI runs `make setup` and `make ci` only (D-015), so the secrets scan runs in CI, and in
# prepush, through this rule (brief rule 6; D-053). It reads all of git history, so CI checks
# out full history; a shallow clone fails the scan. The claim, freshness, and preregistration
# checks run here too, so every push checks what the README's badges state (D-064).
ci: lint typecheck test demo secrets-scan claimcheck freshness prereg-verify

demo:
	$(RUN_MIN) python -m noisefloor.demo

prereg-verify:
	$(TOOL) tools/prereg.py verify

claimcheck:
	$(TOOL) tools/claimcheck.py README.md docs/REPORT.md

freshness:
	$(TOOL) tools/freshness.py README.md docs/REPORT.md

citecheck:
	$(TOOL) tools/citecheck.py

secrets-scan:
	$(TOOL) tools/secrets_scan.py

budget:
	$(TOOL) tools/budget.py

review:
	$(TOOL) tools/review.py

report:
	$(RUN_MIN) python -m noisefloor.report

# reproduce writes nothing: each step re-derives its outputs in memory and compares them with
# the committed files (D-052 item 2), so it also runs outside a git clone.
reproduce:
	$(RUN_MIN) python -m noisefloor.reanalysis --verify
	$(RUN_MIN) python -m noisefloor.report --check
	$(RUN_MIN) python tools/noise_floor.py --check
	$(RUN_MIN) python tools/validity_summary.py --check
	$(RUN_MIN) python -m noisefloor.method_pilots --check
	$(RUN_MIN) python -m noisefloor.e0_validity --check
	$(RUN_MIN) python -m noisefloor.reanalysis report --check
	$(RUN_MIN) python tools/refdoc.py --check
	$(RUN_MIN) python tools/readme_excerpt.py --check
	@echo "REPRODUCE: PASS"
	@echo "  re-derived: each board's E2 results.json (its q3 bounds included) from the pinned"
	@echo "  snapshots; the figures and leaderboard reports; the noise-floor, method-pilot, and"
	@echo "  E0 validity summaries, and any banked validation summary; the reference list and"
	@echo "  the README quickstart excerpt"
	@echo "  not rerun: the E0 coverage simulations and the E1 study"

# The E0 cross-checks need statsmodels (a dev dependency), R with lme4, and rpy2; where any is
# missing they print SKIPPED and exit 0. reproduce needs only the runtime dependencies.
crosscheck:
	$(RUN) python -m noisefloor.e0_crosscheck --check

# Every offline check an outsider can run, in one command. It runs every step, then reports.
VERIFY_STEPS := reproduce crosscheck claimcheck freshness citecheck prereg-verify secrets-scan

# A step that exits 0 but prints "...: SKIPPED (<why>)" (the cross-checks without their backends)
# does not fail verify, and the last line names it and why instead of a bare PASS (review N26).
verify:
	@failed=""; skipped=""; dir=$$(mktemp -d); \
	for step in $(VERIFY_STEPS); do \
		echo "== make $$step"; \
		{ $(MAKE) --no-print-directory $$step; echo $$? > "$$dir/code"; } | tee "$$dir/out"; \
		if [ "$$(cat "$$dir/code")" != 0 ]; then failed="$$failed $$step"; continue; fi; \
		why=$$(sed -n 's/^.*: SKIPPED (\(.*\))$$/\1/p' "$$dir/out" | head -n 1); \
		if [ -n "$$why" ]; then \
			case $$step in crosscheck) what="the E0 cross-checks";; *) what="make $$step";; esac; \
			skipped="$$skipped; $$what, skipped ($$why)"; \
		fi; \
	done; \
	rm -rf "$$dir"; \
	if [ "$$(git rev-parse --show-toplevel 2>/dev/null)" != "$(CURDIR)" ]; then \
		echo "not a git clone: prereg-verify and secrets-scan need one, with full history"; \
	fi; \
	if [ -n "$$failed" ]; then echo "VERIFY: FAIL$$failed"; exit 1; fi; \
	if [ -n "$$skipped" ]; then echo "VERIFY: PASS except$${skipped#;}"; else echo "VERIFY: PASS"; fi

ship-check:
	$(TOOL) tools/ship_check.py

# Fresh-clone make setup + make ci before every push (D-015).
prepush:
	$(TOOL) tools/prepush.py

# Regenerate docs/api/evalstats.md from docstrings.
apidoc:
	$(RUN) python tools/apidoc.py

# Regenerate docs/REFERENCES.md from the banked reference checks.
refdoc:
	$(RUN) python tools/refdoc.py
