"""pass@k and pass^k with task-clustered intervals (synthetic data drawn here).

Two synthetic agents with similar success rates: "synth-steady" tends to pass or fail a task
on every run, while "synth-flaky" passes most tasks only some of the time. pass@k (at least
one of k runs succeeds) and pass^k (all k succeed) can order them differently. The data are
synthetic, so each line also prints the planted value that the estimate targets.
No coverage check covers these intervals for k > 1 yet (exploratory). Near 0 or 1 evalstats
warns, and every k > 1 line also shows the Wilson-type interval that the warning names.
Usage: python docs/examples/07_pass_at_k.py
"""

import numpy as np
import pandas as pd

from evalstats import EvalResults
from evalstats.passk import paired_k, pass_at_k, pass_hat_k

rng = np.random.default_rng(20261223)
skill = rng.normal(0.0, 1.0, size=60)
runs = np.where(np.arange(60) >= 56, 2, 5)  # the last four tasks kept only two runs
planted = {}
rows = []
for agent, spread in {"synth-steady": 3.0, "synth-flaky": 0.4}.items():
    p = 1 / (1 + np.exp(-(0.4 + spread * skill)))  # each task's planted success probability
    planted[agent] = p
    for t in range(60):
        rows += [(agent, f"task{t:02d}", r, float(rng.random() < p[t])) for r in range(runs[t])]
results = EvalResults.from_frame(pd.DataFrame(rows, columns=["model", "task", "run", "outcome"]))

print("Synthetic data drawn in this script (not model results).")
print("95% intervals: task-clustered t (the default) and, for k > 1, cluster_wilson.")
for agent, p in planted.items():
    for k in (1, 3, 5):
        for fn, truth in ((pass_at_k, 1 - (1 - p) ** k), (pass_hat_k, p**k)):
            s = fn(results, agent, k)
            line = (
                f"{agent} {s.label}: {s.estimate:.3f} [{s.interval.lo:.3f}, {s.interval.hi:.3f}]"
                f" on {s.n_tasks} tasks, planted {truth[runs >= k].mean():.3f}"
            )
            if s.n_dropped:
                line += f", {s.n_dropped} dropped (fewer than {k} runs)"
            if s.degenerate:
                line += ", degenerate interval"
            if s.exploratory:
                w = fn(results, agent, k, method="cluster_wilson").interval
                line += f"; cluster_wilson [{w.lo:.3f}, {w.hi:.3f}]; exploratory"
            print(line)
for metric in ("pass^k", "pass@k"):
    for method in ("cluster_t", "mover_wilson"):
        cmp = paired_k(results, "synth-steady", "synth-flaky", 5, metric=metric, method=method)
        d = cmp.difference
        verdict = "supported" if cmp.supported else "not supported"
        print(
            f"{cmp.label} steady - flaky on {cmp.n_tasks} shared tasks ({method}): "
            f"{d.estimate:+.3f} [{d.lo:+.3f}, {d.hi:+.3f}], ordering {verdict}; exploratory"
        )
