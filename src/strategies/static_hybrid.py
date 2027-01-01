"""Static Hybrid ablation strategy: entropy + static initial diversity (no batch update)."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.strategies.base import BaseStrategy
from src.strategies.dynamic_hybrid import (
    _validate_alpha,
    _validate_chunk_size,
    minmax_normalize_distances,
)
from src.strategies.entropy_sampling import compute_normalized_entropy
from src.strategies.registry import StrategyRegistry
from src.strategies.static_diversity import compute_min_euclidean_distances


class StaticHybridSampling(BaseStrategy):
    """Ablation variant combining normalized entropy and static initial diversity.

    Computes ``S(x) = alpha * H(x) + (1 - alpha) * V(x)`` once using the initial
    labeled pool and selects the top-``batch_size`` candidates without dynamically
    updating distances within the batch.
    """

    def __init__(
        self,
        alpha: float = 0.50,
        seed: int = 42,
        distance_chunk_size: int = 512,
    ) -> None:
        super().__init__(name="static_hybrid", seed=seed)
        self.alpha = _validate_alpha(alpha)
        self.distance_chunk_size = _validate_chunk_size(distance_chunk_size)

    def get_params(self) -> dict[str, Any]:
        return {
            **super().get_params(),
            "alpha": self.alpha,
            "distance_chunk_size": self.distance_chunk_size,
        }

    def select(
        self,
        model: Any,
        X_labeled: np.ndarray,
        y_labeled: np.ndarray,
        X_unlabeled: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        """Select top ``batch_size`` samples from static hybrid scores."""
        X_lab, _, X_unlab, k = self._validate_inputs(
            X_labeled, y_labeled, X_unlabeled, batch_size
        )
        n_unlab = X_unlab.shape[0]
        if k == 0:
            self.last_diagnostics = {
                "alpha": self.alpha,
                "entropy": np.empty(0, dtype=np.float64),
                "min_distances": np.empty(0, dtype=np.float64),
                "diversity": np.empty(0, dtype=np.float64),
                "hybrid_scores": np.empty(0, dtype=np.float64),
            }
            return np.empty(0, dtype=np.int64)

        if self.alpha > 0.0:
            probabilities = model.predict_proba(X_unlab)
            entropy = compute_normalized_entropy(probabilities)
        else:
            entropy = np.zeros(n_unlab, dtype=np.float64)

        min_dists = compute_min_euclidean_distances(
            X_unlab,
            X_lab,
            chunk_size=self.distance_chunk_size,
        )
        diversity = minmax_normalize_distances(min_dists)

        if self.alpha == 1.0:
            hybrid_scores = entropy
        elif self.alpha == 0.0:
            hybrid_scores = diversity
        else:
            hybrid_scores = self.alpha * entropy + (1.0 - self.alpha) * diversity

        selected = self._select_top_k(hybrid_scores, k)
        self.last_diagnostics = {
            "alpha": self.alpha,
            "entropy": entropy,
            "min_distances": min_dists,
            "diversity": diversity,
            "hybrid_scores": hybrid_scores,
        }
        return self._validate_selected_indices(selected, n_unlab, k)


StrategyRegistry.register("static_hybrid", StaticHybridSampling, overwrite=True)
