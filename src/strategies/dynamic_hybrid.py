"""Proposed Dynamic Hybrid sampling strategy combining entropy and dynamic diversity."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.strategies.base import BaseStrategy
from src.strategies.entropy_sampling import compute_normalized_entropy
from src.strategies.registry import StrategyRegistry
from src.strategies.static_diversity import compute_min_euclidean_distances


def minmax_normalize_distances(distances: np.ndarray) -> np.ndarray:
    """Normalize distances to ``[0, 1]``; return all zeros when distances are equal."""
    arr = np.asarray(distances, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"distances must be 1D, got {arr.ndim}D.")
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("distances must not contain NaN or infinite values.")

    d_min = float(arr.min())
    d_max = float(arr.max())
    span = d_max - d_min
    if span <= 1e-15 * max(1.0, abs(d_max)):
        return np.zeros(arr.shape[0], dtype=np.float64)

    normalized = (arr - d_min) / span
    return np.ascontiguousarray(np.clip(normalized, 0.0, 1.0), dtype=np.float64)


def update_min_distances_to_point(
    X_unlabeled: np.ndarray,
    remaining_indices: np.ndarray,
    selected_point: np.ndarray,
    min_distances: np.ndarray,
    chunk_size: int = 512,
) -> None:
    """Update ``min_distances[remaining_indices]`` in-place against ``selected_point``."""
    n_rem = remaining_indices.size
    if n_rem == 0:
        return

    for start in range(0, n_rem, chunk_size):
        end = min(start + chunk_size, n_rem)
        idx_slice = remaining_indices[start:end]
        diff = X_unlabeled[idx_slice] - selected_point
        sq_dists = np.einsum("ij,ij->i", diff, diff)
        np.maximum(sq_dists, 0.0, out=sq_dists)
        dist_to_point = np.sqrt(sq_dists)
        min_distances[idx_slice] = np.minimum(min_distances[idx_slice], dist_to_point)


def _validate_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError(f"alpha must be a numeric float in [0, 1], got {alpha!r}.")
    val = float(alpha)
    if not np.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"alpha must lie in [0, 1], got {alpha!r}.")
    return val


def _validate_chunk_size(chunk_size: int) -> int:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(
            f"distance_chunk_size must be an integer >= 1, got {chunk_size!r}."
        )
    return chunk_size


class DynamicHybridSampling(BaseStrategy):
    """Dynamic Hybrid active learning: fixed entropy + dynamically updated diversity.

    At each batch step, uncertainty ``H(x)`` (normalized Shannon entropy) is computed
    once from the current model and held fixed across the batch, while diversity
    ``V(x)`` (min-max normalized minimum Euclidean distance to labeled + already
    selected batch samples) is updated and re-normalized after every selection:

        S(x) = alpha * H(x) + (1 - alpha) * V(x)
    """

    def __init__(
        self,
        alpha: float = 0.50,
        seed: int = 42,
        distance_chunk_size: int = 512,
        name: str = "dynamic_hybrid",
    ) -> None:
        super().__init__(name=name, seed=seed)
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
        """Iteratively select up to ``batch_size`` samples with dynamic diversity updates."""
        X_lab, _, X_unlab, k = self._validate_inputs(
            X_labeled, y_labeled, X_unlabeled, batch_size
        )
        n_unlab = X_unlab.shape[0]
        if k == 0:
            self.last_diagnostics = {
                "alpha": self.alpha,
                "entropy": np.empty(0, dtype=np.float64),
                "initial_min_distances": np.empty(0, dtype=np.float64),
                "initial_diversity": np.empty(0, dtype=np.float64),
                "initial_hybrid_scores": np.empty(0, dtype=np.float64),
                "final_min_distances": np.empty(0, dtype=np.float64),
            }
            return np.empty(0, dtype=np.int64)

        # 1. Fixed uncertainty score H(x) over the entire batch
        if self.alpha > 0.0:
            probabilities = model.predict_proba(X_unlab)
            entropy = compute_normalized_entropy(probabilities)
        else:
            entropy = np.zeros(n_unlab, dtype=np.float64)

        # 2. Initial minimum Euclidean distance d(x) to the current labeled pool L
        min_dists = compute_min_euclidean_distances(
            X_unlab,
            X_lab,
            chunk_size=self.distance_chunk_size,
        )
        initial_min_dists = min_dists.copy()
        initial_diversity = minmax_normalize_distances(initial_min_dists)
        initial_hybrid = self.alpha * entropy + (1.0 - self.alpha) * initial_diversity

        # Draw tie-breaker once per select() call for exact seeded consistency
        tie_breaker = self._rng.random(n_unlab)

        remaining_mask = np.ones(n_unlab, dtype=bool)
        selected: list[int] = []
        selected_step_scores: list[float] = []

        for step in range(k):
            rem_idx = np.flatnonzero(remaining_mask)
            if self.alpha == 1.0:
                scores_rem = entropy[rem_idx]
            elif self.alpha == 0.0:
                scores_rem = minmax_normalize_distances(min_dists[rem_idx])
            else:
                div_rem = minmax_normalize_distances(min_dists[rem_idx])
                scores_rem = self.alpha * entropy[rem_idx] + (1.0 - self.alpha) * div_rem

            max_score = float(scores_rem.max())
            tied_pos = np.flatnonzero(scores_rem == max_score)
            if tied_pos.size == 1:
                best_pos = int(tied_pos[0])
            else:
                best_pos = int(tied_pos[np.argmin(tie_breaker[rem_idx[tied_pos]])])

            chosen_idx = int(rem_idx[best_pos])
            selected.append(chosen_idx)
            selected_step_scores.append(max_score)
            remaining_mask[chosen_idx] = False
            min_dists[chosen_idx] = 0.0

            # Dynamically update remaining candidates' minimum distances to L U B_t
            if step + 1 < k:
                rem_after = np.flatnonzero(remaining_mask)
                update_min_distances_to_point(
                    X_unlabeled=X_unlab,
                    remaining_indices=rem_after,
                    selected_point=X_unlab[chosen_idx],
                    min_distances=min_dists,
                    chunk_size=self.distance_chunk_size,
                )

        selected_arr = np.array(selected, dtype=np.int64)
        self.last_diagnostics = {
            "alpha": self.alpha,
            "entropy": entropy,
            "initial_min_distances": initial_min_dists,
            "initial_diversity": initial_diversity,
            "initial_hybrid_scores": initial_hybrid,
            "final_min_distances": min_dists,
            "selected_step_scores": np.array(selected_step_scores, dtype=np.float64),
        }
        return self._validate_selected_indices(selected_arr, n_unlab, k)


StrategyRegistry.register("dynamic_hybrid", DynamicHybridSampling, overwrite=True)
