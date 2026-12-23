"""Offline demo (`make demo`): evalstats on a recorded synthetic fixture.

Runs with no network and no model calls. It reads the committed fixture
``fixtures/demo/synthetic_results.csv`` (synthetic data with planted effects,
labeled as such), checks its hash and planted spec against
``fixtures/demo/MANIFEST.json``, and prints a deterministic report that
``tests/golden/demo.txt`` pins byte for byte. The report's last section sets the
planted truth (design parameters of the spec below) beside what the data resolve;
each of its lines is labeled synthetic.

``python -m noisefloor.demo --write-fixture`` regenerates the fixture and manifest
from the planted spec below (only needed if the spec changes).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from evalstats import (
    EvalResults,
    ScoreInterval,
    design_from_results,
    mde,
    paired_difference,
    read_csv,
    score_interval,
)
from noisefloor.synthetic import PlantedSpec, simulate

REPO = Path(__file__).resolve().parents[2]
FIXTURE_DIR = REPO / "fixtures" / "demo"
FIXTURE = FIXTURE_DIR / "synthetic_results.csv"
MANIFEST = FIXTURE_DIR / "MANIFEST.json"
SEED = 20261023
SPEC = PlantedSpec(
    models={"synth-alpha": 0.55, "synth-beta": 0.40, "synth-gamma": 0.30, "synth-delta": -0.35},
    n_tasks=120,
    runs=3,
    intercept=0.1,
    task_sd=1.2,
    model_task_sd=0.5,
)
BOOT_SEED = 2026
N_BOOT = 2000
GH_NODES = 80  # Gauss-Hermite points for the planted rates
TAG = "   [synthetic]"  # starts every line of the planted-truth section


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _spec_record(spec: PlantedSpec) -> dict[str, object]:
    """The planted spec as the manifest records it."""
    record: dict[str, object] = {
        "models": spec.models,
        "n_tasks": spec.n_tasks,
        "runs": spec.runs,
        "intercept": spec.intercept,
        "task_sd": spec.task_sd,
        "model_task_sd": spec.model_task_sd,
    }
    if spec.factors:
        record["factors"] = spec.factors
    return record


def write_fixture() -> None:
    """Regenerate the synthetic fixture and its manifest."""
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    simulate(SPEC, SEED).to_csv(FIXTURE, index=False, lineterminator="\n")
    manifest = {
        "synthetic": True,
        "description": "Synthetic eval results with planted effects; not model results.",
        "generator": "python -m noisefloor.demo --write-fixture",
        "seed": SEED,
        "spec": _spec_record(SPEC),
        "files": {FIXTURE.name: _sha256(FIXTURE)},
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def load_fixture() -> EvalResults:
    """Load the fixture after checking its hash and planted spec against the manifest."""
    manifest = json.loads(MANIFEST.read_text())
    expected = manifest["files"][FIXTURE.name]
    if _sha256(FIXTURE) != expected:
        raise SystemExit(f"fixture hash mismatch: {FIXTURE}")
    if manifest["spec"] != _spec_record(SPEC) or manifest["seed"] != SEED:
        raise SystemExit(f"the planted spec or seed differs from {MANIFEST}")
    return read_csv(FIXTURE)


def planted_rates(spec: PlantedSpec, nodes: int = GH_NODES) -> dict[str, float]:
    """Each model's planted success rate over the task population, from the spec alone.

    The rate is computed from the spec's design parameters, not from data:
    ``E[sigmoid(intercept + model + factor effects + u)]`` with
    ``u ~ N(0, task_sd^2 + model_task_sd^2)``, the sum of the task and model-by-task
    effects that :func:`noisefloor.synthetic.simulate` draws, averaged over the
    factor-level combinations (each is run equally often), by Gauss-Hermite quadrature
    with ``nodes`` points. It is the value a model's benchmark score estimates.
    """
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    w = w / w.sum()
    u = math.hypot(spec.task_sd, spec.model_task_sd) * x
    combos = itertools.product(*(levels.values() for levels in spec.factors.values()))
    shift = np.array([sum(combo) for combo in combos], dtype=np.float64)
    rates: dict[str, float] = {}
    for model, effect in spec.models.items():
        eta = spec.intercept + effect + shift[:, None] + u[None, :]
        rates[model] = float(np.mean((1.0 / (1.0 + np.exp(-eta))) @ w))
    return rates


def report(results: EvalResults, *, spec: PlantedSpec = SPEC) -> list[str]:
    """Lines of the demo report; section 5 sets ``spec``'s planted truth beside the data."""
    runs = int(results.run_counts(results.models[0]).iloc[0])
    lines = [
        "noise-floor offline demo",
        "data: fixtures/demo/synthetic_results.csv (SYNTHETIC, planted effects, not model results)",
        f"sha256 {_sha256(FIXTURE)[:16]} matches fixtures/demo/MANIFEST.json",
        f"{len(results)} task runs: {len(results.models)} models, {len(results.tasks)} tasks, "
        f"{runs} runs per task",
        "",
        "1. Benchmark scores (mean over tasks of task means), 95% task-clustered t intervals",
        f"   {'model':<12} {'score':>6}  95% CI",
    ]
    scores = {m: score_interval(results, m) for m in results.models}
    order = sorted(results.models, key=lambda m: -scores[m].interval.estimate)
    for m in order:
        iv = scores[m].interval
        lines.append(f"   {m:<12} {iv.estimate:6.3f}  [{iv.lo:.3f}, {iv.hi:.3f}]")
    lines += ["", "2. Adjacent pairs in score order (paired on shared tasks)"]
    for a, b in itertools.pairwise(order):
        cmp = paired_difference(results, a, b)
        d = cmp.difference
        verdict = "supported" if cmp.supported else "not supported"
        p_text = "p < 0.001" if cmp.p_value < 0.001 else f"p = {cmp.p_value:.3f}"
        lines.append(
            f"   {a} - {b}: {d.estimate:+.3f} [{d.lo:+.3f}, {d.hi:+.3f}], "
            f"{p_text}, order {verdict} at 95%"
        )
    top_a, top_b = order[0], order[1]
    lines += [
        "",
        f"3. {top_a} - {top_b} by interval method "
        f"({N_BOOT} task resamples, seed {BOOT_SEED} for bootstraps)",
    ]
    for method in ("cluster_t", "bootstrap", "bca"):
        d = paired_difference(
            results, top_a, top_b, method=method, n_boot=N_BOOT, seed=BOOT_SEED
        ).difference
        lines.append(f"   {method:<10} [{d.lo:+.3f}, {d.hi:+.3f}]")
    design = design_from_results(results, top_a, top_b)
    lines += [
        "",
        f"4. Minimum detectable effect for {top_a} vs {top_b} (alpha 0.05, power 0.8)",
        f"   variances: between-task {design.between_task_var:.4f}, "
        f"within-task {design.within_task_var:.4f}",
        f"   {'tasks':>6} {'runs':>5} {'mde':>7}",
    ]
    for n_tasks in (120, 250, 500, 1000):
        for k in (1, 3, 10):
            lines.append(f"   {n_tasks:>6} {k:>5} {mde(design, n_tasks, k):7.3f}")
    lines += ["", *_planted_truth(results, spec, scores, order, runs)]
    lines += [
        "",
        "Every number above comes from the synthetic fixture and its planted spec; "
        "no model was called.",
    ]
    return lines


def _planted_truth(
    results: EvalResults,
    spec: PlantedSpec,
    scores: Mapping[str, ScoreInterval],
    order: list[str],
    runs: int,
) -> list[str]:
    """Section 5: ``spec``'s planted order and rates beside what the data resolve.

    ``scores`` and ``order`` are section 1's. Every line is labeled synthetic: the planted
    values are design parameters of the synthetic fixture, not results.
    """
    if set(spec.models) != set(results.models):
        raise ValueError("the planted spec and the results name different models")
    rates = planted_rates(spec)
    planted = sorted(spec.models, key=lambda m: -spec.models[m])
    lines = [
        "5. Planted truth (synthetic spec in src/noisefloor/demo.py: "
        "design parameters, not results)",
        f"{TAG} rate = planted success rate over the task population: what a score estimates",
        f"{TAG} planted  {'model':<12} {'logit':>6}  {'rate':>5}  observed  order    section 1 CI",
    ]
    for rank, m in enumerate(planted, start=1):
        seen = order.index(m) + 1
        mark = "same" if seen == rank else "differs"
        iv = scores[m].interval
        ci = "contains rate" if iv.lo <= rates[m] <= iv.hi else "misses rate"
        lines.append(
            f"{TAG} {rank:>7}  {m:<12} {spec.models[m]:+6.2f}  {rates[m]:5.3f}  {seen:>8}  "
            f"{mark:<7}  {ci}"
        )
    leader, top = order[0], planted[0]
    if leader == top:
        lines.append(f"{TAG} in this draw the observed leader {leader} is the planted leader")
    else:
        cmp = paired_difference(results, leader, top)
        if not cmp.supported:
            call = "includes 0: the data support neither order"
        else:
            ahead, behind = (leader, top) if cmp.difference.lo > 0 else (top, leader)
            call = f"excludes 0: the data support {ahead} over {behind}"
        lines += [
            f"{TAG} in this draw the observed leader {leader} is not the planted leader {top}",
            f"{TAG} their paired 95% CI {call}",
        ]
    pairs = list(itertools.pairwise(planted))
    width = max(len(f"{a} - {b}") for a, b in pairs)
    lines.append(f"{TAG} each planted adjacent gap beside its paired 95% CI (resolved: CI above 0)")
    for a, b in pairs:
        d = paired_difference(results, a, b).difference
        gap = rates[a] - rates[b]
        verdict = "resolved" if d.lo > 0 else "wrong sign" if d.hi < 0 else "not resolved"
        covers = "covers" if d.lo <= gap <= d.hi else "misses"
        pair = f"{a} - {b}"
        lines.append(
            f"{TAG} {pair:<{width}}  {gap:+.3f}  [{d.lo:+.3f}, {d.hi:+.3f}]  "
            f"{verdict:<12}  {covers} gap"
        )
    a, b = planted[0], planted[1]
    n_tasks = len(results.tasks)
    value = mde(design_from_results(results, a, b), n_tasks, runs)
    lines.append(
        f"{TAG} mde at {n_tasks} tasks, {runs} runs for {a} vs {b}: {value:.3f} "
        f"(planted gap {rates[a] - rates[b]:.3f})"
    )
    return lines


def main(argv: list[str] | None = None) -> int:
    """Run the demo, or regenerate the fixture with ``--write-fixture``."""
    parser = argparse.ArgumentParser(description="noise-floor offline demo")
    parser.add_argument("--write-fixture", action="store_true", help="regenerate the fixture")
    args = parser.parse_args(argv)
    if args.write_fixture:
        write_fixture()
        print(f"wrote {FIXTURE} and {MANIFEST}")
        return 0
    print("\n".join(report(load_fixture())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
