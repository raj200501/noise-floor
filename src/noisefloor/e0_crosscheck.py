"""E0 cross-checks: evalstats against reference implementations on shared datasets.

``python -m noisefloor.e0_crosscheck`` writes ``artifacts/e0/crosscheck.json``: one
entry per check with evalstats' value, the reference value, the stated tolerance, and
the reference implementation. Datasets: the committed demo fixture
(``fixtures/demo/synthetic_results.csv``, synthetic) and synthetic planted data drawn
here with fixed seeds. Gate G5 requires every check to agree within its tolerance.

``python -m noisefloor.e0_crosscheck --check`` reruns every check, compares the run with the
banked file, and writes nothing. It fails if a fresh check is outside its tolerance; if the
checks' names, order, tolerances, or reference implementations (library versions aside) differ
from the banked file's; if a fresh value, reference, or difference is not within 1e-6 (relative
or absolute) of the banked one, the comparison DECISIONS.md D-040 item 3 records for the
cross-check tests, since lme4's fit moves by about 1e-7 from run to run; or if a claim in
``artifacts/claims.json`` that reads the banked file would show another value when derived from
the fresh checks (claimcheck's own derivation, with no tolerance). Each failure names the check
or claim. Without statsmodels, R, or rpy2 with lme4 it prints ``E0-CROSSCHECK: SKIPPED`` and
exits 0.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy import stats

from evalstats import (
    EvalResults,
    PairedDesign,
    bca_interval,
    cluster_robust_mean,
    cluster_wilson_interval,
    mde,
    mover_wilson_interval,
    paired_difference,
    percentile_interval,
    power_at,
    read_csv,
    t_interval,
)
from evalstats.glmm import decompose, lme4_available
from noisefloor import claims
from noisefloor.synthetic import PlantedSpec, simulate

# statsmodels comes with the dev group or the glmm extra. Without it the module still imports,
# so that --check can say what is missing; writing the artifact raises this error.
STATSMODELS_ERROR: ImportError | None = None
try:
    import statsmodels
    import statsmodels.api as sm
    from statsmodels.stats.power import NormalIndPower
    from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint
    from statsmodels.stats.weightstats import DescrStatsW
except ImportError as exc:
    STATSMODELS_ERROR = exc

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "fixtures" / "demo" / "synthetic_results.csv"
ARTIFACT = "artifacts/e0/crosscheck.json"  # the banked file, as artifacts/claims.json names it
OUT = REPO / ARTIFACT
# --check compares a fresh run with the banked file the way the cross-check tests do (D-040
# item 3): reference implementations without their library versions, which differ by
# interpreter, and values to 1e-6, relative or absolute, as pytest.approx(rel=1e-6, abs=1e-6).
VERSION = re.compile(r"\b\d+(\.\d+)+\b")
VALUE_TOLERANCE = 1e-6


def check(
    name: str, value: float, reference: float, tolerance: float, impl: str, *, note: str = ""
) -> dict[str, Any]:
    """One cross-check record."""
    return {
        "name": name,
        "value": float(value),
        "reference": float(reference),
        "tolerance": tolerance,
        "reference_impl": impl,
        "abs_diff": abs(float(value) - float(reference)),
        "note": note,
    }


def library_checks() -> list[dict[str, Any]]:
    """Checks of the analytic and bootstrap intervals on the demo fixture."""
    res = read_csv(FIXTURE)
    a, b = res.models[0], res.models[1]
    out = []
    rows = res.frame.loc[res.frame["model"] == a]
    y = rows["outcome"].to_numpy(dtype=float)
    _, se = cluster_robust_mean(y, rows["task"].to_numpy())
    fit = sm.OLS(y, np.ones_like(y)).fit(cov_type="cluster", cov_kwds={"groups": rows["task"]})
    out.append(
        check(
            "CR1 standard error of a mean (demo fixture)",
            se,
            float(fit.bse[0]),
            1e-10,
            f"statsmodels {statsmodels.__version__} OLS cluster",
        )
    )
    scores = res.task_scores(a).to_numpy()
    lo, hi = DescrStatsW(scores).tconfint_mean(alpha=0.05)
    iv = t_interval(scores, 0.95)
    out.append(
        check(
            "t interval lower bound for a score",
            iv.lo,
            lo,
            1e-10,
            f"statsmodels {statsmodels.__version__} DescrStatsW.tconfint_mean",
        )
    )
    out.append(
        check(
            "t interval upper bound for a score",
            iv.hi,
            hi,
            1e-10,
            f"statsmodels {statsmodels.__version__} DescrStatsW.tconfint_mean",
        )
    )
    cmp = paired_difference(res, a, b)
    diffs = res.paired(a, b).differences
    _, p_sm, _ = DescrStatsW(diffs).ttest_mean(0.0)
    out.append(
        check(
            "paired t-test p-value",
            cmp.p_value,
            float(p_sm),
            1e-10,
            f"statsmodels {statsmodels.__version__} DescrStatsW.ttest_mean",
        )
    )
    ref = stats.ttest_rel(res.task_scores(a), res.task_scores(b))
    out.append(
        check(
            "paired t statistic",
            cmp.t_stat,
            float(ref.statistic),
            1e-10,
            f"scipy {scipy.__version__} stats.ttest_rel",
        )
    )
    design = PairedDesign(between_task_var=0.02, within_task_var=0.3)
    for n_tasks, effect in ((100, 0.05), (400, 0.03)):
        var = design.between_task_var + design.within_task_var
        d = effect / math.sqrt(var)
        ref_power = NormalIndPower().power(effect_size=d, nobs1=n_tasks, alpha=0.05, ratio=0)
        out.append(
            check(
                f"two-sided power, {n_tasks} tasks",
                power_at(effect, design, n_tasks),
                float(ref_power),
                1e-8,
                f"statsmodels {statsmodels.__version__} NormalIndPower (one sample)",
            )
        )
    for method, fn in (("percentile", percentile_interval), ("BCa", bca_interval)):
        mine = fn(scores, 0.95, n_boot=20000, seed=11)
        theirs = stats.bootstrap(
            (scores,),
            np.mean,
            confidence_level=0.95,
            n_resamples=20000,
            method="percentile" if method == "percentile" else "BCa",
            random_state=np.random.default_rng(12),
        )
        ci = theirs.confidence_interval
        note = "independent resampling streams; tolerance covers Monte Carlo error"
        out.append(
            check(
                f"{method} bootstrap lower bound",
                mine.lo,
                ci.low,
                0.01,
                f"scipy {scipy.__version__} stats.bootstrap",
                note=note,
            )
        )
        out.append(
            check(
                f"{method} bootstrap upper bound",
                mine.hi,
                ci.high,
                0.01,
                f"scipy {scipy.__version__} stats.bootstrap",
                note=note,
            )
        )
    return out + rate_checks()


def rate_checks() -> list[dict[str, Any]]:
    """The Wilson core, unclustered MOVER, and the paired MDE against statsmodels.

    ``cluster_wilson`` is the Wilson interval at an effective sample size with a t
    quantile; statsmodels' Wilson interval at that sample size, with the level whose normal
    quantile equals the t quantile, must give the same bounds. With uncorrelated per-task
    rates, ``mover_wilson`` is Newcombe's hybrid score interval for two independent
    proportions, built from those Wilson intervals.
    """
    impl = f"statsmodels {statsmodels.__version__}"
    out = []
    rng = np.random.default_rng(20261104)
    means = rng.integers(0, 4, 40) / 3.0  # 40 tasks, 3 runs each
    runs = np.full(40, 3.0)
    mine = cluster_wilson_interval(means, runs, 0.95)
    p = float(means.mean())
    clustered = float(means.var(ddof=1)) / means.size
    n_eff = p * (1 - p) / max(clustered, p * (1 - p) / (3 * means.size))
    q = float(stats.t.ppf(0.975, means.size - 1))
    alpha = float(2 * stats.norm.sf(q))
    lo, hi = proportion_confint(p * n_eff, n_eff, alpha=alpha, method="wilson")
    for end, value, reference in (("lower", mine.lo, lo), ("upper", mine.hi, hi)):
        out.append(
            check(
                f"cluster_wilson {end} bound (Wilson core)",
                value,
                float(reference),
                1e-10,
                f"{impl} proportion_confint(method='wilson') at the design-effect n",
            )
        )
    a = np.array([1, 1, 0, 0] * 10, dtype=float)
    b = np.array([1, 0, 1, 0] * 10, dtype=float)  # uncorrelated with a by construction
    ones = np.ones(40)
    mover = mover_wilson_interval(a, ones, b, ones, 0.95)
    na = nb = 39.0  # one run per task: the clustered variance gives n_eff = T - 1
    newcombe = confint_proportions_2indep(
        a.mean() * na, na, b.mean() * nb, nb, method="newcomb", compare="diff", alpha=alpha
    )
    for end, value, reference in (
        ("lower", mover.lo, newcombe[0]),
        ("upper", mover.hi, newcombe[1]),
    ):
        out.append(
            check(
                f"mover_wilson {end} bound, uncorrelated rates (Newcombe hybrid score)",
                value,
                float(reference),
                1e-10,
                f"{impl} confint_proportions_2indep(method='newcomb')",
            )
        )
    design = PairedDesign(between_task_var=0.02, within_task_var=0.3)
    for n_tasks, k in ((40, 1), (200, 5)):
        sd = math.sqrt(design.between_task_var + design.within_task_var / k)
        d = NormalIndPower().solve_power(nobs1=n_tasks, alpha=0.05, power=0.8, ratio=0)
        out.append(
            check(
                f"paired MDE, {n_tasks} tasks x {k} runs",
                mde(design, n_tasks, k),
                float(d) * sd,
                1e-5,
                f"{impl} NormalIndPower.solve_power (one sample), times the per-task sd",
                note="statsmodels counts the far rejection tail; the formula does not",
            )
        )
    return out


R_SCRIPT = r"""
args <- commandArgs(trailingOnly = TRUE)
df <- read.csv(args[1], stringsAsFactors = TRUE)
df$harness <- factor(df$harness)
fit <- lme4::glmer(outcome ~ 1 + harness + (1 | task) + (1 | model), data = df,
                   family = binomial, control = lme4::glmerControl(optimizer = "bobyqa"))
vc <- as.data.frame(lme4::VarCorr(fit))
cat(sprintf("%.10f %.10f %.10f\n", lme4::fixef(fit)[["harnessh1"]],
            vc$vcov[vc$grp == "task"], vc$vcov[vc$grp == "model"]))
"""


def glmm_checks() -> list[dict[str, Any]]:
    """lme4 through evalstats against lme4 called directly in R, and against statsmodels."""
    spec = PlantedSpec(
        models={"m1": 0.5, "m2": 0.0, "m3": -0.5, "m4": 0.2},
        n_tasks=120,
        runs=2,
        task_sd=1.2,
        model_task_sd=0.0,
        factors={"harness": {"h0": 0.0, "h1": 0.5}},
    )
    frame = simulate(spec, seed=20261104)
    res = EvalResults.from_frame(frame)
    out = []
    sm_fit = decompose(
        res, random=("task", "model"), fixed=("harness",), intervals=False, backend="statsmodels"
    )
    if lme4_available() and shutil.which("Rscript"):
        ours = decompose(
            res, random=("task", "model"), fixed=("harness",), intervals=False, backend="lme4"
        )
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "d.csv"
            frame.to_csv(data, index=False)
            script = Path(tmp) / "fit.R"
            script.write_text(R_SCRIPT)
            proc = subprocess.run(
                ["Rscript", str(script), str(data)], capture_output=True, text=True, check=True
            )
        beta, task_var, model_var = (float(x) for x in proc.stdout.split())
        impl = "R lme4 glmer called directly with Rscript"
        out.append(
            check(
                "GLMM harness coefficient, rpy2 path versus direct R",
                ours.fixed_effects["harnessh1"],
                beta,
                1e-6,
                impl,
            )
        )
        out.append(
            check(
                "GLMM task variance, rpy2 path versus direct R",
                ours.component("task").variance,
                task_var,
                1e-6,
                impl,
            )
        )
        out.append(
            check(
                "GLMM model variance, rpy2 path versus direct R",
                ours.component("model").variance,
                model_var,
                1e-6,
                impl,
            )
        )
        out.append(
            check(
                "GLMM harness coefficient, lme4 (Laplace) versus statsmodels (variational Bayes)",
                ours.fixed_effects["harnessh1"],
                sm_fit.fixed_effects["harnessh1"],
                0.05,
                f"statsmodels {statsmodels.__version__} BinomialBayesMixedGLM",
                note="different estimators; tolerance on the logit scale",
            )
        )
        out.append(
            check(
                "GLMM task variance, lme4 versus statsmodels",
                ours.component("task").variance,
                sm_fit.component("task").variance,
                0.25,
                f"statsmodels {statsmodels.__version__} BinomialBayesMixedGLM",
                note="different estimators; tolerance on the variance scale",
            )
        )
    return out


def missing_backends() -> list[str]:
    """What the full set of checks needs that this environment lacks (empty if nothing)."""
    missing = []
    if STATSMODELS_ERROR is not None:
        missing.append("statsmodels")
    if shutil.which("Rscript") is None:
        missing.append("R (Rscript)")
    if not lme4_available():
        missing.append("rpy2 with R's lme4")
    return missing


def _unversioned(impl: object) -> str:
    return VERSION.sub("<version>", str(impl))


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _moved(banked: Any, fresh: float) -> str:
    """Why ``fresh`` is not within :data:`VALUE_TOLERANCE` of ``banked`` (empty if it is)."""
    if not _is_number(banked):
        return f"banked {banked!r} is not a number"
    gap = abs(fresh - banked)
    if gap <= max(VALUE_TOLERANCE * abs(banked), VALUE_TOLERANCE):
        return ""
    rel = f"{gap / abs(banked):.2g}" if banked else "n/a"
    allowed = f"{VALUE_TOLERANCE:g}"
    return f"banked {banked!r}, fresh {fresh!r} (abs {gap:.2g}, rel {rel}; D-040 allows {allowed})"


def compare_with_banked(
    checks: Sequence[Mapping[str, Any]], banked: Mapping[str, Any]
) -> list[str]:
    """Problems with fresh checks against the banked file, one line each (empty if none).

    A fresh check outside its tolerance; names that differ, or the same names in another order;
    and, check by check, a tolerance or reference implementation (library versions aside) unlike
    the bank's, or a value, reference, or difference beyond :data:`VALUE_TOLERANCE` of it.
    """
    problems = [
        f"{c['name']}: difference {c['abs_diff']:.3g} is outside its tolerance {c['tolerance']:g}"
        for c in checks
        if not c["abs_diff"] <= c["tolerance"]
    ]
    entries = banked.get("checks")
    rows = [c for c in entries if isinstance(c, Mapping)] if isinstance(entries, list) else []
    old, new = [str(c.get("name")) for c in rows], [str(c["name"]) for c in checks]
    gone, added = sorted(set(old) - set(new)), sorted(set(new) - set(old))
    if gone:
        problems.append(f"banked checks that did not run: {'; '.join(gone)}")
    if added:
        problems.append(f"checks that are not in the banked file: {'; '.join(added)}")
    if not gone and not added and old != new:
        problems.append("the checks ran in another order than the banked file lists them")
    by_name = {str(c.get("name")): c for c in rows}
    for c in checks:
        row = by_name.get(str(c["name"]))
        if row is None:
            continue
        if row.get("tolerance") != c["tolerance"]:
            problems.append(
                f"{c['name']}: tolerance {c['tolerance']:g}, banked {row.get('tolerance')}"
            )
        if _unversioned(row.get("reference_impl")) != _unversioned(c["reference_impl"]):
            problems.append(
                f"{c['name']}: reference implementation {c['reference_impl']!r}, "
                f"banked {row.get('reference_impl')!r}"
            )
        for key in ("value", "reference", "abs_diff"):
            why = _moved(row.get(key), float(c[key]))
            if why:
                problems.append(f"{c['name']}: {key} {why}")
    return problems


def compare_claims(
    banked: Mapping[str, Any], checks: Sequence[Mapping[str, Any]]
) -> list[claims.Comparison]:
    """Each claim that reads the banked file, derived from it and from it with the fresh checks.

    The registry is ``artifacts/claims.json`` under :data:`REPO`; claimcheck's derivation is
    used as is, so no tolerance applies. Raises :class:`noisefloor.claims.UnavailableError`
    when the registry or claimcheck cannot be used.
    """
    fresh = {**banked, "checks": [dict(c) for c in checks]}
    return claims.compare({ARTIFACT: (banked, fresh)}, REPO)


def _show(checks: Sequence[Mapping[str, Any]]) -> None:
    for c in checks:
        flag = "ok" if c["abs_diff"] <= c["tolerance"] else "OUTSIDE TOLERANCE"
        print(f"{flag:18s} {c['name']}: diff {c['abs_diff']:.3g} (tol {c['tolerance']:g})")


def _fail(problems: Sequence[str]) -> int:
    for problem in problems:
        print(f"problem: {problem}")
    print(f"E0-CROSSCHECK: FAIL {len(problems)} problems")
    return 1


def check_banked() -> int:
    """Rerun every check and compare with the banked artifact, writing nothing (``--check``)."""
    missing = missing_backends()
    if missing:
        print("the cross-checks compare with statsmodels and with lme4 called from R")
        print(f"E0-CROSSCHECK: SKIPPED (not available here: {', '.join(missing)})")
        return 0
    shown = OUT.relative_to(REPO).as_posix() if OUT.is_relative_to(REPO) else str(OUT)
    if not OUT.is_file():
        return _fail([f"{shown} does not exist"])
    try:
        banked = json.loads(OUT.read_text())
    except ValueError:
        banked = None
    if not isinstance(banked, dict):
        return _fail([f"{shown} is not a JSON object"])
    checks = library_checks() + glmm_checks()
    _show(checks)
    problems = compare_with_banked(checks, banked)
    try:
        found = compare_claims(banked, checks)
    except Exception as exc:  # a missing registry, or anything claimcheck raises: fail closed
        reason = (
            str(exc) if isinstance(exc, claims.UnavailableError) else f"{type(exc).__name__}: {exc}"
        )
        found = []
        problems.append(f"claims not compared: {reason}")
    for c in found:
        if not c.derived:
            problems.append(
                f"claim {c.claim} cannot be derived: banked {c.banked}, fresh {c.fresh}"
            )
        elif c.changed:
            problems.append(c.describe())
        else:
            print(c.describe())
    if problems:
        return _fail(problems)
    on_it = f"{len(found)} claims on it unchanged" if found else "no claim reads it"
    print(
        f"E0-CROSSCHECK: PASS {len(checks)} checks within tolerance and within "
        f"{VALUE_TOLERANCE:g} of {shown}; {on_it}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run every check and write the artifact (or, with --check, compare and write nothing).

    Exit 1 if any check is outside tolerance (or, with --check, any other problem). ``argv``
    defaults to no arguments, so ``main()`` writes the artifact as it always has.
    """
    parser = argparse.ArgumentParser(prog="python -m noisefloor.e0_crosscheck")
    parser.add_argument(
        "--check", action="store_true", help="compare with the banked artifact; write nothing"
    )
    args = parser.parse_args([] if argv is None else list(argv))
    if args.check:
        return check_banked()
    if STATSMODELS_ERROR is not None:
        raise STATSMODELS_ERROR
    checks = library_checks() + glmm_checks()
    artifact = {
        "generator": "python -m noisefloor.e0_crosscheck",
        "python": sys.version.split()[0],
        "checks": checks,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(artifact, indent=1, sort_keys=True) + "\n")
    bad = [c for c in checks if c["abs_diff"] > c["tolerance"]]
    _show(checks)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
