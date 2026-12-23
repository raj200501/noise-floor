"""Exploratory: calibration of the simultaneous rank intervals' critical value (not preregistered).

Post hoc (docs/BUILD_BRIEF.md section 9 rule 2), for audit findings STATS-1 to STATS-3
(DECISIONS.md D-051). It compares the fixed-se critical value of
``evalstats.rank.rank_confidence`` (the method behind E2's preregistered Q2) with the
studentized one of ``evalstats.rank_studentized``. Two parts:

1. Simulations (synthetic data only). For each design of prereg/0003's simultaneous rank cells
   (R-tb2-sim, R-ep-sim, R-small-sim: tasks, runs, intercept, task and model-by-task SDs,
   number of models, n_boot, nominal level; artifacts/headline_cells.json says which back an E2
   headline number), the true model effects are the grid's spread effects, all equal (every
   entry tied), or, at R-tb2-sim and R-ep-sim, the effects whose true scores equal that board's
   banked E2 scores. Each replicate draws a score matrix from E0's logit-normal DGP (the random
   stream of ``noisefloor.e0._draw``) and computes both critical values on the same task
   resamples. Per method it scores:
   - joint coverage: every pairwise interval ``d_jk +- c * se_jk`` contains the true difference;
   - rank coverage: every entry's rank interval contains every true rank it could hold (tied
     entries can hold any rank of their tie block; with distinct truths this is E0's rule);
   - no false ordering: every pair the method orders is ordered that way in truth (an ordering
     between tied entries is false).
   Rates carry their Monte Carlo standard error; ``max_t_quantile`` is the ``level`` quantile over
   replicates of the realized ``max |d_jk - delta_jk| / se_jk``, the critical value that gives
   nominal joint coverage.

2. An exploratory reanalysis of the pinned E2 snapshots. Each board's Q2 reference results are
   rebuilt with e2.py's loaders and rules (primary set, preregistered exclusions, TB2 as scored,
   prereg/0002's rule for SWE-bench Verified). The script checks the snapshot hashes, then checks
   that pinned ``rank_confidence`` with E2's n_boot and seed reproduces every banked Q2 value in
   ``artifacts/e2/<board>/results.json`` exactly, and stops if anything differs. Only then does it
   compute the studentized critical value, median rank-interval width, and could-rank-first count
   with the same n_boot and seed (single step and step-down; marginal intervals with each entry's
   own critical value). E2's preregistered Q2 numbers stay the confirmatory result.

Replicates are seeded from ``--seed``, the configuration's name, and the replicate index, and run
in spawned worker processes with single-threaded BLAS, so the output does not depend on
``--workers``. The reanalysis runs in the main process with the machine's BLAS threads, as E2 does;
on one CPU, OpenBLAS's single-thread path changes the last digits of one SWE-bench Verified
critical value (D-052), and the check then stops the script.

Usage: ``python tools/rank_calibration.py [--replicates 1000] [--workers 1] [--seed 20261223]
[--out PATH] [--quick]``. ``--quick`` runs a few replicates with a small simulation n_boot for
tests and writes only to another ``--out`` path. The default output,
``artifacts/method_checks/rank_calibration.json``, is written only by a full run of committed
code. The run is CPU-heavy: start it only when no study needs the CPU (D-036, D-047).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import optimize

from evalstats import EvalResults, RankConfidence, rank_confidence
from evalstats import rank as fixed_rank
from evalstats.rank import _pairwise
from evalstats.rank_studentized import rank_confidence_studentized, studentized_draws
from noisefloor import e0, provenance
from noisefloor.e0_run import grid_from_prereg
from noisefloor.reanalysis import e2

FloatArray = npt.NDArray[np.float64]

REPO = Path(__file__).resolve().parent.parent
SCRIPT = Path(__file__).resolve()
MODULE = REPO / "src" / "evalstats" / "rank_studentized.py"
OUT = REPO / "artifacts" / "method_checks" / "rank_calibration.json"
GRID = REPO / "prereg" / "0003-e0-coverage-grid-part1.md"
HEADLINE = REPO / "artifacts" / "headline_cells.json"
DESIGNS = ("R-tb2-sim", "R-ep-sim", "R-small-sim")
BANKED_TRUTH = {"R-tb2-sim": "tb2", "R-ep-sim": "epoch-swebench"}
SEED = 20261223
REPLICATES = 1000
QUICK_REPLICATES = 2
QUICK_N_BOOT = 200
BLAS_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
METHODS = ("fixed_se", "studentized")
METRICS = ("joint_coverage", "rank_coverage", "no_false_ordering")


class CalibrationError(RuntimeError):
    """A check before the calibration failed (snapshot hash, reproduction, or provenance)."""


@dataclass(frozen=True)
class Config:
    """One simulated configuration: a prereg/0003 rank design and a set of true effects."""

    name: str
    design: str
    truth: str
    effects: tuple[float, ...]
    n_tasks: int
    runs: int
    intercept: float
    task_sd: float
    model_task_sd: float
    n_boot: int
    level: float
    truth_source: str = ""

    def params(self) -> dict[str, Any]:
        """The DGP parameters in the form ``noisefloor.e0`` reads them."""
        return {
            "n_tasks": self.n_tasks,
            "runs": self.runs,
            "intercept": self.intercept,
            "task_sd": self.task_sd,
            "model_task_sd": self.model_task_sd,
        }

    def truths(self) -> FloatArray:
        """True scores (super-population, Gauss-Hermite), as E0 computes them."""
        p = self.params()
        return np.array([e0._true_score(e, p) for e in self.effects], dtype=np.float64)


# --------------------------------------------------------------------------- simulation


def draw_scores(
    rng: np.random.Generator,
    effects: Sequence[float],
    *,
    n_tasks: int,
    runs: int,
    intercept: float,
    task_sd: float,
    model_task_sd: float,
) -> FloatArray:
    """Tasks-by-models mean outcomes from E0's logit-normal DGP (synthetic).

    Makes the same random calls in the same order as ``noisefloor.e0._draw``, so for one
    generator state it gives the matrix that ``e0._rank_frame`` gives (tasks in numeric order).
    """
    task = rng.normal(0.0, task_sd, n_tasks)
    inter = rng.normal(0.0, model_task_sd, (len(effects), n_tasks))
    shift = np.zeros(runs)
    out = np.empty((n_tasks, len(effects)), dtype=np.float64)
    for m, effect in enumerate(effects):
        eta = intercept + effect + task + inter[m]
        prob = 1.0 / (1.0 + np.exp(-(eta[:, None] + shift[None, :])))
        out[:, m] = (rng.random((n_tasks, runs)) < prob).mean(axis=1)
    return out


def replicate_seeds(base: int, name: str, index: int) -> tuple[np.random.Generator, int]:
    """The data generator and the bootstrap seed of one replicate (independent of workers)."""
    key = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    data, boot = np.random.SeedSequence([base, key, index]).spawn(2)
    return np.random.default_rng(data), int(boot.generate_state(1, dtype=np.uint64)[0])


def critical_values(
    scores: FloatArray, n_boot: int, level: float, seed: int
) -> tuple[float, float]:
    """Fixed-se and studentized simultaneous critical values on the same task resamples.

    The fixed-se value is computed by ``evalstats.rank``'s own bootstrap, so it equals
    ``rank_confidence(..., n_boot=n_boot, seed=seed).critical_value`` for this score matrix.
    """
    mean, se = _pairwise(scores)
    fixed = fixed_rank._max_t(scores, mean, se, n_boot, np.random.default_rng(seed))
    stud = studentized_draws(scores, n_boot, np.random.default_rng(seed))
    return (
        float(np.quantile(fixed.max(axis=1), level)),
        float(np.quantile(stud.max(axis=1), level)),
    )


def score_claims(
    mean: FloatArray, se: FloatArray, crit: float, truth: FloatArray
) -> tuple[bool, bool, bool, float]:
    """Joint coverage, rank coverage, no false ordering, and median rank-interval width."""
    n_models = len(truth)
    off = ~np.eye(n_models, dtype=bool)
    delta = truth[:, None] - truth[None, :]
    joint = bool(np.all(np.abs(mean - delta)[off] <= crit * se[off]))
    better = (mean - crit * se > 0) & off
    best = 1 + better.sum(axis=0)
    worst = n_models - better.sum(axis=1)
    could_lo = 1 + (truth[None, :] > truth[:, None]).sum(axis=1)
    could_hi = (truth[None, :] >= truth[:, None]).sum(axis=1)
    rank_ok = bool(np.all(best <= could_lo) and np.all(worst >= could_hi))
    false_order = (truth[:, None] <= truth[None, :]) & off
    no_false = not bool(np.any(better & false_order))
    return joint, rank_ok, no_false, float(np.median(worst - best + 1))


def realized_max_t(mean: FloatArray, se: FloatArray, truth: FloatArray) -> float:
    """``max |d_jk - delta_jk| / se_jk`` over pairs (infinite if a zero se misses the truth)."""
    off = ~np.eye(len(truth), dtype=bool)
    err = np.abs(mean - (truth[:, None] - truth[None, :]))[off]
    s = se[off]
    ratio = np.where(s > 0, err / np.where(s > 0, s, 1.0), np.where(err > 0, np.inf, 0.0))
    return float(ratio.max())


def run_replicate(config: Config, base_seed: int, index: int) -> tuple[float, ...]:
    """One replicate: realized max |t|, then (c, joint, rank, no false, width) per method."""
    rng, boot_seed = replicate_seeds(base_seed, config.name, index)
    scores = draw_scores(
        rng,
        config.effects,
        n_tasks=config.n_tasks,
        runs=config.runs,
        intercept=config.intercept,
        task_sd=config.task_sd,
        model_task_sd=config.model_task_sd,
    )
    truth = config.truths()
    mean, se = _pairwise(scores)
    row: list[float] = [realized_max_t(mean, se, truth)]
    for crit in critical_values(scores, config.n_boot, config.level, boot_seed):
        joint, rank_ok, no_false, width = score_claims(mean, se, crit, truth)
        row += [crit, float(joint), float(rank_ok), float(no_false), width]
    return tuple(row)


def run_chunk(job: tuple[Config, int, int, int]) -> tuple[str, int, list[tuple[float, ...]], float]:
    """Replicates ``start`` to ``stop - 1`` of one configuration, and the seconds they took."""
    config, base_seed, start, stop = job
    began = time.perf_counter()
    rows = [run_replicate(config, base_seed, i) for i in range(start, stop)]
    return config.name, start, rows, time.perf_counter() - began


def jobs_for(
    configs: Sequence[Config], replicates: int, base_seed: int, workers: int
) -> Iterator[tuple[Config, int, int, int]]:
    """Chunks of replicates, small enough to spread over the workers."""
    size = max(1, min(25, math.ceil(replicates / (4 * workers))))
    for config in configs:
        for start in range(0, replicates, size):
            yield config, base_seed, start, min(start + size, replicates)


def simulate(
    configs: Sequence[Config], replicates: int, base_seed: int, workers: int
) -> dict[str, tuple[list[tuple[float, ...]], float]]:
    """Every configuration's replicate rows (in index order) and its summed worker seconds.

    Workers are spawned with single-threaded BLAS, whatever ``workers`` is, so each replicate
    computes the same numbers in every run.
    """
    chunks: dict[str, dict[int, list[tuple[float, ...]]]] = {c.name: {} for c in configs}
    seconds = dict.fromkeys(chunks, 0.0)
    saved = {name: os.environ.get(name) for name in BLAS_THREADS}
    os.environ.update(dict.fromkeys(BLAS_THREADS, "1"))
    began = time.perf_counter()
    try:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            futures: list[Future[tuple[str, int, list[tuple[float, ...]], float]]] = [
                pool.submit(run_chunk, job)
                for job in jobs_for(configs, replicates, base_seed, workers)
            ]
            for future in as_completed(futures):
                name, start, rows, took = future.result()
                chunks[name][start] = rows
                seconds[name] += took
                done = sum(len(r) for r in chunks[name].values())
                if done == replicates:
                    print(
                        f"{name}: {replicates} replicates, {seconds[name]:.1f} worker s "
                        f"({seconds[name] / replicates:.3f} s each); "
                        f"{time.perf_counter() - began:.0f} s elapsed",
                        file=sys.stderr,
                    )
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return {
        name: ([row for start in sorted(parts) for row in parts[start]], seconds[name])
        for name, parts in chunks.items()
    }


def rate(hits: npt.NDArray[np.float64]) -> dict[str, Any]:
    """Count, share, and Monte Carlo standard error of a 0/1 column."""
    n = len(hits)
    covered = int(hits.sum())
    share = covered / n
    return {"covered": covered, "rate": share, "mcse": math.sqrt(share * (1 - share) / n)}


def summarize(config: Config, rows: Sequence[tuple[float, ...]], headline: bool) -> dict[str, Any]:
    """The artifact entry of one configuration."""
    arr = np.array(rows, dtype=np.float64)
    truth = config.truths()
    methods = {}
    for k, method in enumerate(METHODS):
        col = 1 + 5 * k
        crit = arr[:, col]
        methods[method] = {
            "critical_value": {
                "mean": float(crit.mean()),
                "median": float(np.median(crit)),
                "p05": float(np.quantile(crit, 0.05)),
                "p95": float(np.quantile(crit, 0.95)),
            },
            **{metric: rate(arr[:, col + 1 + m]) for m, metric in enumerate(METRICS)},
            "median_width_mean": float(arr[:, col + 4].mean()),
        }
    return {
        "name": config.name,
        "design": config.design,
        "headline_cell": headline,
        "truth": config.truth,
        **({"truth_source": config.truth_source} if config.truth_source else {}),
        "params": {
            **config.params(),
            "n_models": len(config.effects),
            "n_boot": config.n_boot,
            "level": config.level,
        },
        "effects": list(config.effects),
        "true_scores": {
            "min": float(np.min(truth)),
            "max": float(np.max(truth)),
            "n_distinct": len(set(truth.tolist())),
        },
        "replicates": len(rows),
        "max_t_quantile": float(np.quantile(arr[:, 0], config.level)),
        "methods": methods,
    }


def banked_effects(scores: Sequence[float], params: Mapping[str, Any]) -> tuple[float, ...]:
    """Model effects whose true scores, under E0's DGP with ``params``, equal ``scores``."""

    def solve(target: float) -> float:
        if not 0 < target < 1:
            raise CalibrationError(f"banked score {target} has no finite effect")
        root = optimize.brentq(lambda x: e0._true_score(x, params) - target, -40.0, 40.0)
        return float(root)

    return tuple(solve(float(s)) for s in scores)


def banked_scores(board: str) -> tuple[str, list[float]]:
    """A board's banked E2 entry scores (primary set) and the artifact they come from."""
    path = e2.ARTIFACTS / "e2" / board / "results.json"
    entries = json.loads(path.read_text())["sets"]["primary"]["entries"]
    return f"{e2.rel(path)} sha256 {sha256(path)}", [float(e["score"]) for e in entries]


def configurations(n_boot: int | None = None) -> list[Config]:
    """The simulated configurations, from prereg/0003's grid (``n_boot`` overrides the cells')."""
    cells = {c.cell: c for c in grid_from_prereg(GRID)}
    out = []
    for design in DESIGNS:
        cell = cells[design]
        p = cell.params
        spread = tuple(float(e) for e in p["effects"])
        variants = [("spread", spread, ""), ("tied", (0.0,) * len(spread), "")]
        board = BANKED_TRUTH.get(design)
        if board is not None:
            source, scores = banked_scores(board)
            variants.append((f"banked-{board}", banked_effects(scores, p), source))
        for truth, effects, source in variants:
            out.append(
                Config(
                    name=f"{design}/{truth}",
                    design=design,
                    truth=truth,
                    effects=effects,
                    n_tasks=int(p["n_tasks"]),
                    runs=int(p["runs"]),
                    intercept=float(p.get("intercept", 0.0)),
                    task_sd=float(p["task_sd"]),
                    model_task_sd=float(p.get("model_task_sd", 0.0)),
                    n_boot=int(n_boot if n_boot is not None else p.get("n_boot", 2000)),
                    level=float(cell.nominal),
                    truth_source=source,
                )
            )
    return out


# --------------------------------------------------------------------------- reanalysis


def q2_reference(board: str) -> EvalResults:
    """The reference results E2's preregistered Q2 ranks for a board (its primary set).

    Built as ``e2.analyze_tb2`` and ``e2.analyze_epoch`` build them, from e2.py's loaders: TB2's
    primary set is the entries with every canonical task, after the preregistered exclusions,
    scored as the board scores them; SWE-bench Verified drops infra_error samples (prereg/0002).
    """
    if board == "tb2":
        trials, jobs = e2.tb2_tables()
        manifest = json.loads((e2.ARTIFACTS / "e2" / "tb2" / "manifest.json").read_text())
        frame, _ = e2.tb2_frame(trials, jobs, manifest.get("submissions", []))
        tasks_per = frame.groupby("submission")["task"].nunique()
        n_tasks = int(frame["task"].nunique())
        full_cov = sorted(str(s) for s, n in tasks_per.items() if n == n_tasks)
        part = frame.loc[frame["submission"].isin(full_cov)]
        return EvalResults.from_frame(part[["model", "task", "run", "outcome", "status"]])
    if board == "epoch-swebench":
        frame = e2.epoch_frame(e2.read_gz_csv(e2.EPOCH_SNAPSHOT / "samples.csv.gz"))
        return EvalResults.from_frame(frame.loc[frame["status"] != "infra_error"])
    raise ValueError(f"unknown board {board!r}")


def headline_numbers(rc: RankConfidence) -> dict[str, Any]:
    """Critical value, median rank-interval width, and the entries that could rank first."""
    widths = sorted(r.worst_rank - r.best_rank + 1 for r in rc.intervals)
    return {
        "critical_value": rc.critical_value,
        "median_width": float(pd.Series(widths).median()),
        "n_could_be_first": len(rc.top_set),
        "top_set": list(rc.top_set),
    }


def q2_block(sim: RankConfidence, marg: RankConfidence) -> dict[str, Any]:
    """The Q2 values of ``e2.board_analysis`` from a simultaneous and a marginal result."""
    marginal = {r.model: r for r in marg.intervals}
    return {
        "n_tasks": sim.n_tasks,
        "dropped_tasks": sim.dropped_tasks,
        **headline_numbers(sim),
        "intervals": [
            {
                "entry": r.model,
                "rank": r.rank,
                "best": r.best_rank,
                "worst": r.worst_rank,
                "marginal_best": marginal[r.model].best_rank,
                "marginal_worst": marginal[r.model].worst_rank,
            }
            for r in sim.intervals
        ],
    }


def reproduction_problems(
    fresh: Mapping[str, Any], banked: Mapping[str, Any], reference: EvalResults
) -> list[str]:
    """How the recomputed Q2 differs from a board's banked primary set (empty if it does not)."""
    q2 = banked["q2"]
    problems = [f"q2.{key}" for key, value in fresh.items() if q2.get(key) != value]
    if q2.get("n_boot") != e2.N_BOOT or q2.get("seed") != e2.SEED:
        problems.append("q2.n_boot or q2.seed is not E2's")
    if banked.get("n_entries") != len(reference.models):
        problems.append("n_entries")
    if banked.get("n_runs") != len(reference):
        problems.append("n_runs")
    return problems


def reanalyze(board: str) -> dict[str, Any]:
    """Both methods on one board's pinned snapshot, after the exact reproduction check."""
    manifest = json.loads((e2.ARTIFACTS / "e2" / board / "manifest.json").read_text())
    for path, digest in manifest["files"].items():
        if e2.sha256_file(e2.REPO / path) != digest:
            raise CalibrationError(f"{board}: {path} does not match its manifest hash")
    results_path = e2.ARTIFACTS / "e2" / board / "results.json"
    banked = json.loads(results_path.read_text())["sets"]["primary"]
    reference = q2_reference(board)
    kwargs: dict[str, Any] = {"level": e2.LEVEL, "n_boot": e2.N_BOOT, "seed": e2.SEED}
    fixed_sim = rank_confidence(reference, simultaneous=True, **kwargs)
    fixed_marg = rank_confidence(reference, simultaneous=False, **kwargs)
    problems = reproduction_problems(q2_block(fixed_sim, fixed_marg), banked, reference)
    if problems:
        raise CalibrationError(
            f"{board}: pinned rank_confidence does not reproduce {results_path.name}: "
            + ", ".join(problems)
        )
    stud_sim = rank_confidence_studentized(reference, simultaneous=True, **kwargs)
    stud_marg = rank_confidence_studentized(reference, simultaneous=False, **kwargs)
    stud_step = rank_confidence_studentized(reference, simultaneous=True, stepdown=True, **kwargs)
    by_model = {
        name: {r.model: r for r in rc.intervals}
        for name, rc in (
            ("studentized", stud_sim),
            ("studentized_stepdown", stud_step),
            ("marginal_fixed_se", fixed_marg),
            ("marginal_studentized", stud_marg),
        )
    }
    return {
        "source": e2.rel(results_path),
        "source_sha256": e2.sha256_file(results_path),
        "snapshot_files": dict(manifest["files"]),
        "reproduced": True,
        "n_entries": len(reference.models),
        "n_tasks": fixed_sim.n_tasks,
        "dropped_tasks": fixed_sim.dropped_tasks,
        "fixed_se": headline_numbers(fixed_sim),
        "studentized": headline_numbers(stud_sim),
        "studentized_stepdown": headline_numbers(stud_step),
        "marginal_critical_value": {
            "fixed_se": fixed_marg.critical_value,
            "studentized": stud_marg.critical_value,
        },
        "intervals": [
            {
                "entry": r.model,
                "rank": r.rank,
                "score": r.score,
                "fixed_se": [r.best_rank, r.worst_rank],
                **{
                    name: [rows[r.model].best_rank, rows[r.model].worst_rank]
                    for name, rows in by_model.items()
                },
            }
            for r in fixed_sim.intervals
        ],
    }


# --------------------------------------------------------------------------- artifact


def sha256(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_dirty(path: Path) -> bool:
    """True if ``path`` has uncommitted changes (or git cannot tell)."""
    proc = subprocess.run(
        ["git", "status", "--porcelain", "--", str(path)],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode != 0 or bool(proc.stdout.strip())


def clean(value: Any) -> Any:
    """JSON-safe values: non-finite floats become None, recursively."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [clean(v) for v in value]
    return value


def build(args: argparse.Namespace, argv: Sequence[str], env: Mapping[str, Any]) -> dict[str, Any]:
    """Run both parts and return the artifact."""
    began = time.perf_counter()
    boards = {board: reanalyze(board) for board in e2.BOARDS}
    print(f"reanalysis: {time.perf_counter() - began:.1f} s", file=sys.stderr)
    replicates = args.replicates or (QUICK_REPLICATES if args.quick else REPLICATES)
    configs = configurations(QUICK_N_BOOT if args.quick else None)
    headline = set(json.loads(HEADLINE.read_text())["cells"])
    rows = simulate(configs, replicates, args.seed, args.workers)
    return {
        "artifact": "rank_calibration",
        "label": (
            "exploratory, not preregistered (post hoc, docs/BUILD_BRIEF.md section 9 rule 2): "
            "calibration of the simultaneous rank intervals' critical value, fixed-se "
            "(evalstats.rank_confidence, the method of E2's preregistered Q2) beside studentized "
            "(evalstats.rank_studentized.rank_confidence_studentized); audit findings STATS-1 to "
            "STATS-3, DECISIONS.md D-051"
        ),
        "quick": bool(args.quick),
        "provenance": {
            "git_sha": env["commit"],
            "script": SCRIPT.relative_to(REPO).as_posix(),
            "script_sha256": sha256(SCRIPT),
            "module": MODULE.relative_to(REPO).as_posix(),
            "module_sha256": sha256(MODULE),
            "environment": dict(env),
            "command": shlex.join(["python", SCRIPT.relative_to(REPO).as_posix(), *argv]),
        },
        "settings": {
            "replicates": replicates,
            "seed": args.seed,
            "simulation_n_boot": QUICK_N_BOOT if args.quick else "each design's n_boot",
            "simulation_blas_threads": 1,
        },
        "simulations": {
            "label": (
                "synthetic: every dataset is simulated from E0's logit-normal DGP at the designs "
                "of prereg/0003's rank cells; no model or real-world results"
            ),
            "design_source": GRID.relative_to(REPO).as_posix(),
            "headline_cells": HEADLINE.relative_to(REPO).as_posix(),
            "methods": {
                "fixed_se": "evalstats.rank.rank_confidence, simultaneous (pinned; E2's Q2)",
                "studentized": "evalstats.rank_studentized.rank_confidence_studentized, "
                "simultaneous, single step, on the same task resamples",
            },
            "metrics": {
                "joint_coverage": "every pairwise interval d +- c * se contains the true "
                "difference",
                "rank_coverage": "every rank interval contains every true rank its entry could "
                "hold (tie blocks)",
                "no_false_ordering": "no pair is ordered against, or between tied, true scores",
                "max_t_quantile": "level quantile of the realized max |d - delta| / se, the "
                "critical value with nominal joint coverage",
                "median_width_mean": "mean over replicates of the median rank-interval width "
                "(worst - best + 1)",
            },
            "configurations": [
                summarize(c, rows[c.name][0], c.design in headline) for c in configs
            ],
        },
        "reanalysis": {
            "label": (
                "exploratory reanalysis of the pinned E2 snapshots, not preregistered; E2's "
                "preregistered Q2 numbers in artifacts/e2/<board>/results.json stay the "
                "confirmatory result"
            ),
            "level": e2.LEVEL,
            "n_boot": e2.N_BOOT,
            "seed": e2.SEED,
            "boards": boards,
        },
    }


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replicates", type=int, default=None, help="per configuration")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--quick", action="store_true", help="a few replicates, for tests")
    args = parser.parse_args(argv)
    if args.replicates is not None and args.replicates < 1:
        parser.error("--replicates must be at least 1")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.quick and args.out is None:
        parser.error("--quick writes only to an --out path")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    out = (args.out or OUT).resolve()
    env = provenance.environment()
    if out == OUT.resolve() and (args.quick or env["src_dirty"] or git_dirty(SCRIPT)):
        print(
            "rank_calibration: the default artifact is written only by a full run of "
            "committed code",
            file=sys.stderr,
        )
        return 1
    try:
        artifact = build(args, argv, env)
    except CalibrationError as exc:
        print(f"rank_calibration: {exc}", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(clean(artifact), indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
