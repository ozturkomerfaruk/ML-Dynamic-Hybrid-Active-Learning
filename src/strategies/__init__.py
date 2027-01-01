"""Sampling strategy base interface, registry, and baseline algorithms."""

from src.strategies.base import BaseStrategy, select_top_k_with_tie_break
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

__all__ = [
    "BaseStrategy",
    "EntropySampling",
    "LeastConfidenceSampling",
    "MarginSampling",
    "QueryByCommitteeSampling",
    "RandomSampling",
    "StaticDiversitySampling",
    "StrategyRegistry",
    "build_class_preserving_subsamples",
    "compute_least_confidence_scores",
    "compute_margin_scores",
    "compute_min_euclidean_distances",
    "compute_normalized_entropy",
    "compute_vote_entropy",
    "select_top_k_with_tie_break",
]
