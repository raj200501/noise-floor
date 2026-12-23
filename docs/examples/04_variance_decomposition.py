"""Variance decomposition of eval outcomes with a logit GLMM (synthetic data drawn here).

Needs a GLMM backend, named in the output. lme4 through rpy2, with R and lme4 installed
(`pip install "evalstats[r] @ git+https://github.com/raj200501/noise-floor"`), gives
profile-likelihood intervals. Without R, the statsmodels fallback
(`pip install "evalstats[glmm] @ git+https://github.com/raj200501/noise-floor"`) gives
approximate variational-Bayes intervals with no coverage check, so use R with lme4 when the
intervals matter. Install from this repository: the PyPI project named evalstats is another.
Usage: python docs/examples/04_variance_decomposition.py
"""

import numpy as np
import pandas as pd

from evalstats import EvalResults, decompose

rng = np.random.default_rng(11)
models = {"m1": 0.6, "m2": 0.0, "m3": -0.6}
task = rng.normal(0.0, 1.0, size=40)
rows = []
for model, effect in models.items():
    for t in range(40):
        for run, harness in enumerate(("h0", "h1", "h0", "h1")):
            eta = effect + task[t] + (0.8 if harness == "h1" else 0.0)
            outcome = float(rng.random() < 1 / (1 + np.exp(-eta)))
            rows.append((model, f"t{t}", run, outcome, harness))
frame = pd.DataFrame(rows, columns=["model", "task", "run", "outcome", "harness"])
results = EvalResults.from_frame(frame)

try:
    decomp = decompose(results, random=("task", "model"), fixed=("harness",))
except ModuleNotFoundError as exc:  # neither backend is installed
    url = "git+https://github.com/raj200501/noise-floor"
    raise SystemExit(
        f"needs a GLMM backend ({exc.name} is not installed): pip install "
        f'"evalstats[glmm] @ {url}" for statsmodels, or install R with lme4 and then '
        f'pip install "evalstats[r] @ {url}"'
    ) from exc
print("Synthetic data drawn in this script (planted effects), not model results.")
print(decomp.formula, "|", decomp.backend)
for c in decomp.components:
    interval = "" if c.lo is None else f" [{c.lo:.3f}, {c.hi:.3f}]"
    print(f"{c.name:10s} {c.kind:9s} variance {c.variance:.3f}{interval} share {c.share:.3f}")
