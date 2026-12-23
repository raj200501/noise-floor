"""Generate the library's validity data and the headline-cell map from E0 results.

``python -m noisefloor.e0_validity`` reads ``artifacts/e0/coverage.json`` and each
amendment's ``artifacts/e0/coverage-NNNN.json``, applies the G5 rule to every cell, and
writes:

* ``src/evalstats/data/validity.json``: the failing cells, each with the function,
  interval method, and largest task count it covers (when the warning fires, which prereg
  0003 and 0005 fix), and the alternative the warning names (:func:`alternative`);
* ``artifacts/headline_cells.json``: the E0 cells behind each headline interval
  (the list frozen in prereg/0003, extended by the ```json headline``` block of each
  banked amendment, such as the E1 cells of E0 part 2).

``--check`` writes nothing: it names each output file whose text differs from a fresh
build and exits 1 if there is one, 0 if both are current.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from noisefloor.preregs import prereg_block, repo_path

REPO = Path(__file__).resolve().parents[2]
COVERAGE = REPO / "artifacts" / "e0" / "coverage.json"
VALIDITY = REPO / "src" / "evalstats" / "data" / "validity.json"
HEADLINE = REPO / "artifacts" / "headline_cells.json"
# E0 cell method -> the function whose validity check matches the cell's interval type.
FUNCTIONS = {
    "score_interval": "score_interval",
    "paired_difference": "paired_difference",
    "contrast_difference": "contrast_difference",
    "cluster_robust_mean": "cluster_robust_mean",
    "rank_simultaneous": "rank_confidence",
    "rank_marginal": "rank_confidence",
    "bounded_score": "policy_bounds",
    "glmm_component": "decompose",
    "glmm_mde": "replicate_mdes",  # noisefloor.analysis.e1.mde_tables checks it
    "sampling_discordance": "score_interval",  # the sampling table's interval
}
# Functions whose ``method=`` takes the E0 interval type's name. decompose is not one: its
# ``method`` picks lme4's intervals, and its E0 labels map to other arguments.
METHOD_ARGUMENT = frozenset({"score_interval", "paired_difference", "contrast_difference"})
# Cell parameters that configure the interval method, not the simulated design.
METHOD_SETTINGS = frozenset({"n_boot"})
MORE_TASKS = "more tasks"
# What a failing cell's warning suggests when no other interval type passed at its design,
# by (E0 cell method, interval type): more tasks for the task-clustered t and resampling
# intervals, whose coverage error shrinks as the number of tasks grows, and for the bounds
# also reading them without their interval (policy_bounds has no other method). The kinds
# not listed (the Wilson, rank, and GLMM intervals) get NO_REMEDY: the reader is told not
# to rely on the interval's nominal level.
REMEDIES: dict[tuple[str, str], str] = {
    **{
        (method, interval): MORE_TASKS
        for method in ("score_interval", "paired_difference", "contrast_difference")
        for interval in ("cluster_t", "bootstrap", "bca")
    },
    ("cluster_robust_mean", "cluster_robust"): MORE_TASKS,
    ("bounded_score", "imbens_manski"): "more tasks, or read the bounds without their interval",
}
NO_REMEDY = "not to rely on the nominal level"
# Part 1's text for a failing resampling cell whose cluster_t cell of the same design passed.
# It is kept as committed, so that part 1 alone regenerates the same file (D-054 item 1).
PART1_RESAMPLING = frozenset({"bootstrap", "bca"})
PART1_TEXT = "method='cluster_t'"
# Runs per task on each side of a local-arm contrast (noisefloor.recovery.local_intervals, by
# the kind its component names): a harness contrast compares harness level 1 with level 0 within
# one model, an hdiff compares the four groups of two models at two harness levels, and a pair
# compares two models on harness level 0 runs only. Prereg 0005's local-arm datasets have the
# GLMM cells' shape, the 16 runs of the half fraction per model and task ("Local-arm cells"),
# and the half fraction is balanced on harness, half of its runs at each level
# (recovery.half_fraction_blocks and recovery.simulate), so each side holds half of the runs per
# task and model. A score interval uses all of them.
LOCAL_SIDES = {
    "harness": "{half} runs per task at each harness level of one model",
    "hdiff": "{half} runs per task at each harness level of each model",
    "pair": "{half} harness level 0 runs per task and model",
}
# Planted fixed effects that the E0 simulators (noisefloor.e0) add to a cell's intercept: a
# model's or side's effect, and the within-tier timeout shift (besides these, ``effects`` holds
# one effect per model). Where one is not zero, or the cell is a grouped cell (its models'
# effects and the factor, day, and block effects of prereg 0005's recovery-config), the note
# calls the intercept a reference intercept: it is then not every simulated run's own.
OFFSETS = ("effect", "effect_a", "effect_b", "split_shift")
HEADLINE_SOURCES = {
    "e2 score intervals (tb2)": "S-tb2-t",
    "e2 score intervals (epoch-swebench)": "S-ep-t",
    "e2 adjacent pairs (tb2)": "P-tb2-t",
    "e2 adjacent pairs (epoch-swebench)": "P-ep-t",
    "e2 rank intervals (tb2)": "R-tb2-sim",
    "e2 rank intervals (epoch-swebench)": "R-ep-sim",
    "e3 bounds (tb2)": "B-tb2",
    "e3 bounds (epoch-swebench)": "B-ep",
}


def passes(covered: int, reps: int, nominal: float) -> bool:
    """The G5 rule."""
    c = covered / reps
    return c >= nominal - 0.015 - 2 * math.sqrt(c * (1 - c) / reps) - 1e-12


def _passes(cell: Mapping[str, Any]) -> bool:
    return passes(int(cell["covered"]), int(cell["replicates"]), float(cell["nominal"]))


def _design(cell: Mapping[str, Any]) -> str:
    """What two cells of one design share: E0 method, nominal level, and parameters."""
    params = {k: v for k, v in cell["params"].items() if k not in METHOD_SETTINGS}
    return json.dumps([cell["method"], float(cell["nominal"]), params], sort_keys=True)


def siblings(
    cell: Mapping[str, Any], cells: Sequence[Mapping[str, Any]]
) -> list[Mapping[str, Any]]:
    """The passing cells of another interval type at ``cell``'s design.

    The library's default interval type, cluster_t, comes first, then the others by name.
    """
    design = _design(cell)
    found = [
        other
        for other in cells
        if other["method"] == cell["method"]
        and other["interval_type"] != cell["interval_type"]
        and _design(other) == design
        and _passes(other)
    ]
    return sorted(
        found,
        key=lambda other: (
            other["interval_type"] != "cluster_t",
            str(other["interval_type"]),
            str(other["cell"]),
        ),
    )


def _adds_effects(params: Mapping[str, Any]) -> bool:
    """Whether the cell's simulator adds planted effects to its intercept (:data:`OFFSETS`)."""
    if "group" in params:
        return True
    values = [*(params.get(name, 0.0) for name in OFFSETS), *params.get("effects", [])]
    return any(float(value) != 0.0 for value in values)


def _group_runs(params: Mapping[str, Any], runs: int) -> str:
    """A grouped cell's runs per task, as its interval uses them (:data:`LOCAL_SIDES`)."""
    kind = str(params.get("component", "")).split(":", 1)[0]
    if params.get("analysis") == "local" and kind in LOCAL_SIDES:
        return LOCAL_SIDES[kind].format(half=runs // 2)
    return f"{runs} runs per task and model"


def design_note(cell: Mapping[str, Any], defaults: Mapping[str, Any] | None = None) -> str:
    """The cell's runs per task and logit intercept, as far as its parameters give them.

    A cell of a simulation group carries only its overrides; ``defaults`` holds its
    group's runs per task and model and its planted intercept (:func:`amendment_designs`).
    A local-arm contrast counts the runs on each side of its interval (:data:`LOCAL_SIDES`).
    The note calls the intercept a reference intercept where the simulator adds planted effects
    to it (:data:`OFFSETS`); otherwise every simulated run's logit is that intercept plus the
    run's random effects.
    """
    params = cell["params"]
    base = defaults or {}
    planted = params.get("planted") or {}
    intercept = params.get("intercept", planted.get("intercept", base.get("intercept")))
    parts = []
    if "runs" in params:
        runs = int(params["runs"])
        text = f"{runs} run{'' if runs == 1 else 's'} per task"
        if "runs_b" in params:
            text += f" against {int(params['runs_b'])}"
        elif cell["method"] == "paired_difference":
            text += " on each side"
        parts.append(text)
    elif "runs" in base:
        parts.append(_group_runs(params, int(base["runs"])))
    if intercept is not None:
        word = "reference logit intercept" if _adds_effects(params) else "logit intercept"
        parts.append(f"{word} {float(intercept):g}")
    return ", ".join(parts)


def alternative(
    cell: Mapping[str, Any],
    cells: Sequence[Mapping[str, Any]],
    defaults: Mapping[str, Any] | None = None,
) -> str:
    """The alternative a failing ``cell``'s warning names (D-054 item 1, CODE-05).

    The trigger is not chosen here: the warning fires for the cell's function and interval
    type on at most its task count, as prereg 0005 froze it. The text names the first
    interval type whose cell passed at the same design (:func:`siblings`), or else the
    remedy of the cell's kind (:data:`REMEDIES`), and then the cell's runs per task and
    logit intercept, which the warning (pinned ``evalstats.validity``) does not print.
    """
    note = design_note(cell, defaults)
    found = siblings(cell, cells)
    if found:
        best = found[0]
        kind = str(best["interval_type"])
        if cell["interval_type"] in PART1_RESAMPLING and kind == "cluster_t":
            return PART1_TEXT
        keyword = FUNCTIONS[cell["method"]] in METHOD_ARGUMENT
        name = f"method={kind!r}" if keyword else f"the {kind} interval"
        reason = f"E0 cell {best['cell']} passed at this design"
    else:
        name = REMEDIES.get((str(cell["method"]), str(cell["interval_type"])), NO_REMEDY)
        reason = "no validated alternative at this design"
    return f"{name} ({reason}: {note})" if note else f"{name} ({reason})"


def build(
    coverage: dict[str, Any],
    extra_headline: dict[str, str] | None = None,
    designs: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(validity data, headline map) from a coverage artifact.

    ``designs`` gives the grouped cells' runs per task and planted intercepts
    (:func:`amendment_designs`), for their warnings' text.
    """
    cells = coverage["cells"]
    unsupported = {}
    for cell in cells:
        if _passes(cell):
            continue
        unsupported[cell["cell"]] = {
            "function": FUNCTIONS[cell["method"]],
            "method": cell["interval_type"],
            "max_tasks": int(cell["params"]["n_tasks"]),
            "coverage": cell["covered"] / cell["replicates"],
            "nominal": cell["nominal"],
            "alternative": alternative(cell, cells, (designs or {}).get(cell["cell"])),
        }
    validity = {"source": "artifacts/e0/coverage.json", "unsupported": unsupported}
    sources = {**HEADLINE_SOURCES, **(extra_headline or {})}
    headline = {
        "prereg": coverage["prereg"],
        "sources": sources,
        "cells": sorted(set(sources.values())),
    }
    return validity, headline


def amendment_headlines(coverage: dict[str, Any], repo: Path = REPO) -> dict[str, str]:
    """Headline sources added by the banked amendments (their ```json headline``` blocks)."""
    out: dict[str, str] = {}
    for rel in coverage.get("amendments", []):
        try:
            block = prereg_block(repo / rel, "headline")
        except ValueError:  # an amendment without headline intervals
            continue
        out.update({str(k): str(v) for k, v in block.items()})
    return out


def amendment_designs(coverage: dict[str, Any], repo: Path = REPO) -> dict[str, dict[str, Any]]:
    """Runs per task and model, and the planted intercept, of each grouped cell of the amendments.

    The cells of a simulation group (GLMM and local-arm cells) carry only their overrides;
    the rest is in their amendment's ```json recovery-config``` block.
    """
    out: dict[str, dict[str, Any]] = {}
    for rel in coverage.get("amendments", []):
        try:
            config = prereg_block(repo / rel, "recovery-config")
            grid = prereg_block(repo / rel, "e0-grid")
        except ValueError:  # an amendment without grouped cells
            continue
        base = {
            "runs": int(config["design"]["runs_per_cell"]),
            "intercept": float(config["planted"]["intercept"]),
        }
        for cell in grid:
            if "group" in (cell.get("params") or {}):
                out[str(cell["cell"])] = dict(base)
    return out


def load_coverage(directory: Path = COVERAGE.parent) -> dict[str, Any]:
    """The base coverage artifact with every amendment artifact's cells merged in."""
    merged: dict[str, Any] = json.loads((directory / "coverage.json").read_text())
    merged["amendments"] = []
    for path in sorted(directory.glob("coverage-*.json")):
        part = json.loads(path.read_text())
        merged["amendments"].append(part["prereg"])
        merged["cells"] = [*merged["cells"], *part["cells"]]
    return merged


def outputs(directory: Path = COVERAGE.parent) -> dict[Path, str]:
    """The text of each output file, built from the banked coverage artifacts."""
    coverage = load_coverage(directory)
    validity, headline = build(coverage, amendment_headlines(coverage), amendment_designs(coverage))
    return {
        VALIDITY: json.dumps(validity, indent=1, sort_keys=True) + "\n",
        HEADLINE: json.dumps(headline, indent=1, sort_keys=True) + "\n",
    }


def stale(directory: Path = COVERAGE.parent) -> list[Path]:
    """Output files whose text differs from what the banked coverage gives (run main)."""
    return [p for p, text in outputs(directory).items() if not p.exists() or p.read_text() != text]


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m noisefloor.e0_validity [--check]``: write both files, or check them."""
    parser = argparse.ArgumentParser(
        prog="python -m noisefloor.e0_validity",
        description=(
            "Rebuild the library's list of failing E0 cells (src/evalstats/data/validity.json) "
            "and the headline-cell map (artifacts/headline_cells.json) from the banked "
            "coverage artifacts in artifacts/e0."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; name each output that differs from a fresh build, exit 1 if any",
    )
    args = parser.parse_args(argv)
    if args.check:
        behind = stale(COVERAGE.parent)
        for path in behind:
            print(f"e0 validity: STALE {repo_path(path)}")
        if behind:
            print("e0 validity: run python -m noisefloor.e0_validity and commit its outputs")
            return 1
        print("e0 validity: outputs current")
        return 0
    texts = outputs(COVERAGE.parent)
    VALIDITY.parent.mkdir(parents=True, exist_ok=True)
    for path, text in texts.items():
        path.write_text(text)
    validity, headline = (json.loads(texts[p]) for p in (VALIDITY, HEADLINE))
    print(
        f"unsupported cells: {sorted(validity['unsupported'])}; "
        f"headline cells: {len(headline['cells'])}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
