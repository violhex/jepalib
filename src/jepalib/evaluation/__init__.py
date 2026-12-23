"""Evaluation of frozen representations."""

from jepalib.evaluation.attentive import (
    AttentiveProbeConfig,
    AttentiveProbeResult,
    score_attentive,
)
from jepalib.evaluation.collapse import collapse_metrics, effective_rank
from jepalib.evaluation.features import (
    FeatureConfig,
    LabelledFeatures,
    collect_features,
    extract_features,
)
from jepalib.evaluation.knn import KNNConfig, KNNResult, evaluate_knn, score_knn
from jepalib.evaluation.linear import (
    LinearProbeConfig,
    LinearProbeResult,
    evaluate_linear,
    score_linear,
)
from jepalib.evaluation.retrieval import RetrievalResult, score_retrieval
from jepalib.evaluation.state import score_states
from jepalib.evaluation.surprise import SurpriseResult, score_surprise, swap_endings

__all__ = [
    "AttentiveProbeConfig",
    "AttentiveProbeResult",
    "FeatureConfig",
    "KNNConfig",
    "KNNResult",
    "LabelledFeatures",
    "LinearProbeConfig",
    "LinearProbeResult",
    "RetrievalResult",
    "SurpriseResult",
    "collapse_metrics",
    "collect_features",
    "effective_rank",
    "evaluate_knn",
    "evaluate_linear",
    "extract_features",
    "score_attentive",
    "score_knn",
    "score_linear",
    "score_retrieval",
    "score_states",
    "score_surprise",
    "swap_endings",
]
