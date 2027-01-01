"""Random Sampling baseline strategy."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.strategies.base import BaseStrategy
from src.strategies.registry import StrategyRegistry


class RandomSampling(BaseStrategy):
    """Selects unlabeled samples uniformly at random without replacement."""

    def __init__(self, seed: int = 42) -> None:
        super().__init__(name="random", seed=seed)

    def select(
        self,
        model: Any,
        X_labeled: np.ndarray,
        y_labeled: np.ndarray,
        X_unlabeled: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        """Uniformly sample up to ``batch_size`` unique indices from ``X_unlabeled``."""
        del model
        _, _, X_unlab, k = self._validate_inputs(
            X_labeled, y_labeled, X_unlabeled, batch_size
        )
        if k == 0:
            self.last_diagnostics = {"selected_count": 0}
            return np.empty(0, dtype=np.int64)

        selected = self._rng.choice(X_unlab.shape[0], size=k, replace=False).astype(
            np.int64
        )
        self.last_diagnostics = {"selected_count": k}
        return self._validate_selected_indices(selected, X_unlab.shape[0], k)


StrategyRegistry.register("random", RandomSampling, overwrite=True)
