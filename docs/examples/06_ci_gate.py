"""A regression gate for CI (exploratory), on synthetic data drawn in this script.

A baseline (main) and three candidates run on the same tasks: one with a planted regression,
one that crashed on some tasks (it has no rows for them), and one with no planted difference.
The gate fails only when the data support a regression, or, with a margin, when they do not show
non-inferiority within it. Tasks a candidate has no rows for count as failures unless you say
otherwise. On a pass the gate states the largest regression the interval allows and the
regression it detects with the stated power (an MDE); a smaller regression can pass.
A CI job exits with result.exit_code (0 pass, 3 fail), and exit_code_for gives 1 for bad data
and 2 for bad arguments; docs/examples/ci-gate.yml is a draft workflow to copy.
Usage: python docs/examples/06_ci_gate.py
"""

import warnings

import numpy as np
import pandas as pd

from evalstats import EvalResults
from evalstats.gate import MissingTasksWarning, gate, render_gate

rng = np.random.default_rng(6)
n_tasks, runs = 120, 3
difficulty = rng.normal(0.0, 1.5, size=n_tasks)
planted = {"main": 0.0, "pr-regress": -0.8, "pr-crash": 0.0, "pr-same": 0.0}
crashed = set(rng.choice(n_tasks, size=20, replace=False).tolist())
rows = []
for model, effect in planted.items():
    p = 1 / (1 + np.exp(-(0.5 + effect + difficulty + rng.normal(0.0, 0.5, size=n_tasks))))
    for t in range(n_tasks):
        if model == "pr-crash" and t in crashed:
            continue  # the candidate crashed on this task and left no rows
        for run in range(runs):
            rows.append((model, f"t{t:03d}", run, float(rng.random() < p[t]), True))
frame = pd.DataFrame(rows, columns=["model", "task", "run", "outcome", "synthetic"])
results = EvalResults.from_frame(frame)
print("Synthetic data drawn in this script (planted effects), not model results.")

print("\n1. Three candidates against the baseline; tasks with no rows count as failures:\n")
print(render_gate(gate(results, "main", ["pr-regress", "pr-crash", "pr-same"])))

print("\n2. The crashed candidate with missing='drop', which leaves its crashed tasks out:\n")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", MissingTasksWarning)
    dropped = gate(results, "main", "pr-crash", missing="drop")
for warning in caught:
    print(f"warning: {warning.message}")
print(render_gate(dropped))

print("\n3. Non-inferiority within a margin of 0.02 for the candidate with no planted change:\n")
print(render_gate(gate(results, "main", "pr-same", margin=0.02)))
