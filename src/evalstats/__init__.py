"""evalstats: statistics for eval results.

Paired and clustered comparisons, bootstrap and mixed-model intervals, power and
minimum detectable effects, rank-confidence sets, variance components, and
policy-sensitivity bounds for model evaluation results.

The exploratory modules ``evalstats.gate`` (a regression gate for CI), ``evalstats.passk``
(pass@k and pass^k), ``evalstats.plan`` (run budgets and exact paired-t power), and
``evalstats.rank_studentized`` export their names here too, except the function
``evalstats.gate.gate``: exporting it would rebind the name ``evalstats.gate`` from the module to
the function, so it is reached through the module. No public name here equals a submodule's.
"""

from __future__ import annotations

from evalstats.bounds import BoundedPair, BoundedScore, PolicyReport, policy_bounds
from evalstats.compare import (
    ContrastDifference,
    PairedComparison,
    ScoreInterval,
    contrast_difference,
    paired_difference,
    score_interval,
)
from evalstats.gate import (
    GateResult,
    GateRow,
    GateUsageError,
    MissingTasksWarning,
    exit_code_for,
    render_gate,
)
from evalstats.glmm import Decomposition, FitFailedError, VarianceComponent, decompose
from evalstats.intervals import (
    Interval,
    bca_interval,
    cluster_robust_mean,
    cluster_wilson_interval,
    interval_for_mean,
    mover_wilson_interval,
    percentile_interval,
    t_interval,
)
from evalstats.multiplicity import holm
from evalstats.passk import (
    KComparison,
    KScore,
    NearBoundaryWarning,
    TaskEstimates,
    paired_k,
    pass_at_k,
    pass_hat_k,
    task_estimates,
    task_pass_at_k,
    task_pass_hat_k,
)
from evalstats.plan import (
    Allocation,
    SimulatedPower,
    allocate,
    mde_t,
    power_t,
    simulate_power,
    tasks_needed_t,
)
from evalstats.power import (
    PairedDesign,
    design_from_logit,
    design_from_results,
    mde,
    power_at,
    tasks_needed,
)
from evalstats.rank import AdjacentPair, RankConfidence, RankInterval, rank_confidence
from evalstats.rank_studentized import rank_confidence_studentized
from evalstats.readers import concat, read_csv, read_jsonl, read_results
from evalstats.report import confidence_report, render_report
from evalstats.schema import EvalResults, PairedScores, SchemaError
from evalstats.validity import UnsupportedDesignWarning

__version__ = "0.0.1"

__all__ = [
    "AdjacentPair",
    "Allocation",
    "BoundedPair",
    "BoundedScore",
    "ContrastDifference",
    "Decomposition",
    "EvalResults",
    "FitFailedError",
    "GateResult",
    "GateRow",
    "GateUsageError",
    "Interval",
    "KComparison",
    "KScore",
    "MissingTasksWarning",
    "NearBoundaryWarning",
    "PairedComparison",
    "PairedDesign",
    "PairedScores",
    "PolicyReport",
    "RankConfidence",
    "RankInterval",
    "SchemaError",
    "ScoreInterval",
    "SimulatedPower",
    "TaskEstimates",
    "UnsupportedDesignWarning",
    "VarianceComponent",
    "__version__",
    "allocate",
    "bca_interval",
    "cluster_robust_mean",
    "cluster_wilson_interval",
    "concat",
    "confidence_report",
    "contrast_difference",
    "decompose",
    "design_from_logit",
    "design_from_results",
    "exit_code_for",
    "holm",
    "interval_for_mean",
    "mde",
    "mde_t",
    "mover_wilson_interval",
    "paired_difference",
    "paired_k",
    "pass_at_k",
    "pass_hat_k",
    "percentile_interval",
    "policy_bounds",
    "power_at",
    "power_t",
    "rank_confidence",
    "rank_confidence_studentized",
    "read_csv",
    "read_jsonl",
    "read_results",
    "render_gate",
    "render_report",
    "score_interval",
    "simulate_power",
    "t_interval",
    "task_estimates",
    "task_pass_at_k",
    "task_pass_hat_k",
    "tasks_needed",
    "tasks_needed_t",
]
