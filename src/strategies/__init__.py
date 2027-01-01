"""Sampling strategy interface, registry, baselines, proposed hybrid, and ablations."""

from src.strategies.base import BaseStrategy, select_top_k_with_tie_break
from src.strategies.dynamic_diversity import DynamicDiversitySampling
from src.strategies.dynamic_hybrid import (
    DynamicHybridSampling,
    minmax_normalize_distances,
    update_min_distances_to_point,
)
from src.strategies.entropy_sampling import (
    EntropySampling,
    compute_normalized_entropy,
)
from src.strategies.least_confidence import (
    LeastConfidenceSampling,
    compute_least_confidence_scores,
)
from src.strategies.margin_sampling import MarginSampling, compute_margin_scores
from src.strategies.query_by_committee import (
    QueryByCommitteeSampling,
    build_class_preserving_subsamples,
    compute_vote_entropy,
)
from src.strategies.random_sampling import RandomSampling
from src.strategies.registry import StrategyRegistry
from src.strategies.static_diversity import (
    StaticDiversitySampling,
    compute_min_euclidean_distances,
)
from src.strategies.static_hybrid import StaticHybridSampling

__all__ = [
    "BaseStrategy",
    "DynamicDiversitySampling",
    "DynamicHybridSampling",
    "EntropySampling",
    "LeastConfidenceSampling",
    "MarginSampling",
    "QueryByCommitteeSampling",
    "RandomSampling",
    "StaticDiversitySampling",
    "StaticHybridSampling",
    "StrategyRegistry",
    "build_class_preserving_subsamples",
    "compute_least_confidence_scores",
    "compute_margin_scores",
    "compute_min_euclidean_distances",
    "compute_normalized_entropy",
    "compute_vote_entropy",
    "minmax_normalize_distances",
    "select_top_k_with_tie_break",
    "update_min_distances_to_point",
]
