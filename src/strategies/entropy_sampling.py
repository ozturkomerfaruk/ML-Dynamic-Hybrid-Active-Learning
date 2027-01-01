"""Entropy Sampling baseline strategy using normalized Shannon entropy."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.strategies.base import BaseStrategy
from src.strategies.registry import StrategyRegistry


def compute_normalized_entropy(probabilities: np.ndarray) -> np.ndarray:
    """Compute normalized Shannon entropy ``H(x) = -sum(p * ln p) / ln(C)`` in ``[0, 1]``."""
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError(
            f"probabilities must be 2D with at least 2 classes, got shape {probs.shape}."
        )
    if probs.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if not np.isfinite(probs).all():
        raise ValueError("probabilities must not contain NaN or infinite values.")

    num_classes = probs.shape[1]
    safe_probs = np.where(probs > 0.0, probs, 1.0)
    raw_entropy = -np.sum(np.where(probs > 0.0, probs * np.log(safe_probs), 0.0), axis=1)
    normalized = raw_entropy / np.log(float(num_classes))
    return np.ascontiguousarray(np.clip(normalized, 0.0, 1.0), dtype=np.float64)


class EntropySampling(BaseStrategy):
    """Selects unlabeled samples with the highest Shannon predictive entropy."""

    def __init__(self, seed: int = 42) -> None:
        super().__init__(name="entropy", seed=seed)

    def select(
        self,
        model: Any,
        X_labeled: np.ndarray,
        y_labeled: np.ndarray,
        X_unlabeled: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        """Rank candidates by normalized Shannon entropy and select top ``batch_size``."""
        _, _, X_unlab, k = self._validate_inputs(
            X_labeled, y_labeled, X_unlabeled, batch_size
        )
        if k == 0:
            self.last_diagnostics = {"entropy": np.empty(0, dtype=np.float64)}
            return np.empty(0, dtype=np.int64)

        probabilities = model.predict_proba(X_unlab)
        entropy_scores = compute_normalized_entropy(probabilities)
        selected = self._select_top_k(entropy_scores, k)
        self.last_diagnostics = {"entropy": entropy_scores}
        return self._validate_selected_indices(selected, X_unlab.shape[0], k)


StrategyRegistry.register("entropy", EntropySampling, overwrite=True)
