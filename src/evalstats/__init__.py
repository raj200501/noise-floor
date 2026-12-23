"""evalstats: statistics for eval results.

Paired and clustered comparisons, bootstrap and mixed-model intervals, power and
minimum detectable effects, rank-confidence sets, variance components, and
policy-sensitivity bounds for model evaluation results.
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
from evalstats.power import (
    PairedDesign,
    design_from_logit,
    design_from_results,
    mde,
    power_at,
    tasks_needed,
)
from evalstats.rank import AdjacentPair, RankConfidence, RankInterval, rank_confidence
from evalstats.readers import read_csv, read_jsonl, read_results
from evalstats.report import confidence_report, render_report
from evalstats.schema import EvalResults, PairedScores, SchemaError
from evalstats.validity import UnsupportedDesignWarning

__version__ = "0.0.1"

__all__ = [
    "AdjacentPair",
    "BoundedPair",
    "BoundedScore",
    "ContrastDifference",
    "Decomposition",
    "EvalResults",
    "FitFailedError",
    "Interval",
    "PairedComparison",
    "PairedDesign",
    "PairedScores",
    "PolicyReport",
    "RankConfidence",
    "RankInterval",
    "SchemaError",
    "ScoreInterval",
    "UnsupportedDesignWarning",
    "VarianceComponent",
    "__version__",
    "bca_interval",
    "cluster_robust_mean",
    "cluster_wilson_interval",
    "confidence_report",
    "contrast_difference",
    "decompose",
    "design_from_logit",
    "design_from_results",
    "interval_for_mean",
    "mde",
    "mover_wilson_interval",
    "paired_difference",
    "percentile_interval",
    "policy_bounds",
    "power_at",
    "rank_confidence",
    "read_csv",
    "read_jsonl",
    "read_results",
    "render_report",
    "score_interval",
    "t_interval",
    "tasks_needed",
]
