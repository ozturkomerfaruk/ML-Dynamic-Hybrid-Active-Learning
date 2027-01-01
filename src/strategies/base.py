"""Abstract base interface and shared invariants for all sampling strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}.")
    return seed


def select_top_k_with_tie_break(
    scores: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Select indices of the ``k`` largest scores with seed-controlled tie breaking.

    Strict score ordering is always preserved; when two candidates have identical
    scores, ``rng`` breaks ties deterministically without perturbing score values.
    """
    score_arr = np.asarray(scores, dtype=np.float64)
    if score_arr.ndim != 1:
        raise ValueError(f"scores must be 1D, got {score_arr.ndim}D.")
    if score_arr.size == 0 or k <= 0:
        return np.empty(0, dtype=np.int64)
    if not np.isfinite(score_arr).all():
        raise ValueError("scores must not contain NaN or infinite values.")

    effective_k = min(int(k), int(score_arr.size))
    tie_breaker = rng.random(score_arr.size)
    order = np.lexsort((tie_breaker, -score_arr))
    return np.ascontiguousarray(order[:effective_k], dtype=np.int64)


class BaseStrategy(ABC):
    """Common interface implemented by all baseline, hybrid, and ablation strategies."""

    def __init__(self, name: str, seed: int = 42) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Strategy name must be a non-empty string.")
        self.name = name.strip()
        self.seed = _validate_seed(seed)
        self._rng = np.random.default_rng(self.seed)
        self.last_diagnostics: dict[str, Any] | None = None

    def reset_seed(self, seed: int | None = None) -> None:
        """Reset the strategy's internal random generator to a deterministic state."""
        if seed is not None:
            self.seed = _validate_seed(seed)
        self._rng = np.random.default_rng(self.seed)

    def get_params(self) -> dict[str, Any]:
        """Return strategy name and configuration parameters."""
        return {
            "name": self.name,
            "seed": self.seed,
        }

    @staticmethod
    def _validate_inputs(
        X_labeled: np.ndarray,
        y_labeled: np.ndarray,
        X_unlabeled: np.ndarray,
        batch_size: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 0:
            raise ValueError(
                f"batch_size must be a non-negative integer, got {batch_size!r}."
            )

        X_lab = np.asarray(X_labeled, dtype=np.float64)
        y_lab = np.asarray(y_labeled)
        X_unlab = np.asarray(X_unlabeled, dtype=np.float64)

        if X_lab.ndim != 2 or X_lab.shape[0] == 0:
            raise ValueError("X_labeled must be a non-empty 2D numeric array.")
        if y_lab.ndim != 1 or y_lab.shape[0] != X_lab.shape[0]:
            raise ValueError(
                f"y_labeled must be a 1D array matching X_labeled rows "
                f"({X_lab.shape[0]}), got shape {y_lab.shape}."
            )
        if not np.issubdtype(y_lab.dtype, np.integer):
            raise ValueError(f"y_labeled must have integer dtype, got {y_lab.dtype}.")
        if X_unlab.ndim != 2:
            raise ValueError(f"X_unlabeled must be a 2D array, got {X_unlab.ndim}D.")
        if X_unlab.shape[1] != X_lab.shape[1]:
            raise ValueError(
                f"Feature count mismatch between X_labeled ({X_lab.shape[1]}) "
                f"and X_unlabeled ({X_unlab.shape[1]})."
            )
        if not np.isfinite(X_lab).all() or (
            X_unlab.shape[0] > 0 and not np.isfinite(X_unlab).all()
        ):
            raise ValueError("Input feature arrays must not contain NaN or infinite values.")

        effective_batch = min(batch_size, int(X_unlab.shape[0]))
        return (
            np.ascontiguousarray(X_lab, dtype=np.float64),
            np.ascontiguousarray(y_lab, dtype=np.int64),
            np.ascontiguousarray(X_unlab, dtype=np.float64),
            effective_batch,
        )

    @staticmethod
    def _validate_selected_indices(
        selected: np.ndarray,
        num_unlabeled: int,
        expected_count: int,
    ) -> np.ndarray:
        arr = np.asarray(selected)
        if arr.ndim != 1:
            raise ValueError(f"Selected indices must be 1D, got {arr.ndim}D.")
        if arr.size != expected_count:
            raise ValueError(
                f"Expected {expected_count} selected indices, got {arr.size}."
            )
        if expected_count == 0:
            return np.empty(0, dtype=np.int64)
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(
                f"Selected indices must have integer dtype, got {arr.dtype}."
            )
        arr_int = np.ascontiguousarray(arr, dtype=np.int64)
        if arr_int.min() < 0 or arr_int.max() >= num_unlabeled:
            raise IndexError(
                f"Selected indices must lie in [0, {num_unlabeled - 1}], "
                f"got range [{int(arr_int.min())}, {int(arr_int.max())}]."
            )
        if np.unique(arr_int).size != expected_count:
            raise ValueError("Selected indices must not contain duplicates.")
        return arr_int

    def _select_top_k(self, scores: np.ndarray, batch_size: int) -> np.ndarray:
        """Select top-k indices from ``scores`` using this strategy's seeded RNG."""
        return select_top_k_with_tie_break(scores, batch_size, self._rng)

    @abstractmethod
    def select(
        self,
        model: Any,
        X_labeled: np.ndarray,
        y_labeled: np.ndarray,
        X_unlabeled: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        """Select up to ``batch_size`` unique local indices from ``X_unlabeled``."""
