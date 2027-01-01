"""Margin Sampling baseline uncertainty sampling strategy."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.strategies.base import BaseStrategy
from src.strategies.registry import StrategyRegistry


def compute_margin_scores(probabilities: np.ndarray) -> np.ndarray:
    """Compute ``1 - (p_(1) - p_(2))`` uncertainty scores (higher = smaller margin)."""
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError(
            f"probabilities must be 2D with at least 2 classes, got shape {probs.shape}."
        )
    if probs.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if not np.isfinite(probs).all():
        raise ValueError("probabilities must not contain NaN or infinite values.")

    top_two = np.partition(probs, -2, axis=1)[:, -2:]
    margins = np.abs(top_two[:, 1] - top_two[:, 0])
    scores = 1.0 - margins
    return np.ascontiguousarray(np.clip(scores, 0.0, 1.0), dtype=np.float64)


class MarginSampling(BaseStrategy):
    """Selects samples with the smallest gap between the top two class probabilities."""

    def __init__(self, seed: int = 42) -> None:
        super().__init__(name="margin", seed=seed)

    def select(
        self,
        model: Any,
        X_labeled: np.ndarray,
        y_labeled: np.ndarray,
        X_unlabeled: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        """Select up to ``batch_size`` samples with minimum top-2 probability margin."""
        _, _, X_unlab, k = self._validate_inputs(
            X_labeled, y_labeled, X_unlabeled, batch_size
        )
        if k == 0:
            self.last_diagnostics = {"scores": np.empty(0, dtype=np.float64)}
            return np.empty(0, dtype=np.int64)

        probabilities = model.predict_proba(X_unlab)
        scores = compute_margin_scores(probabilities)
        selected = self._select_top_k(scores, k)
        self.last_diagnostics = {"scores": scores}
        return self._validate_selected_indices(selected, X_unlab.shape[0], k)


StrategyRegistry.register("margin", MarginSampling, overwrite=True)
