"""Static Diversity baseline strategy using chunked minimum Euclidean distances."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.strategies.base import BaseStrategy
from src.strategies.registry import StrategyRegistry


def compute_min_euclidean_distances(
    X_candidates: np.ndarray,
    X_reference: np.ndarray,
    chunk_size: int = 512,
) -> np.ndarray:
    """Compute ``d(x) = min_{z in reference} ||x - z||_2`` with bounded memory."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be an integer >= 1, got {chunk_size!r}.")

    candidates = np.asarray(X_candidates, dtype=np.float64)
    reference = np.asarray(X_reference, dtype=np.float64)

    if candidates.ndim != 2 or reference.ndim != 2:
        raise ValueError("X_candidates and X_reference must be 2D arrays.")
    if candidates.shape[1] != reference.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: {candidates.shape[1]} vs {reference.shape[1]}."
        )
    if reference.shape[0] == 0:
        raise ValueError("X_reference must contain at least one sample.")
    if candidates.shape[0] == 0:
        return np.empty(0, dtype=np.float64)

    n_cand = candidates.shape[0]
    n_ref = reference.shape[0]
    ref_sq_norms = np.einsum("ij,ij->i", reference, reference)
    min_distances = np.empty(n_cand, dtype=np.float64)

    for cand_start in range(0, n_cand, chunk_size):
        cand_end = min(cand_start + chunk_size, n_cand)
        cand_chunk = candidates[cand_start:cand_end]
        cand_sq_norms = np.einsum("ij,ij->i", cand_chunk, cand_chunk)[:, None]
        chunk_min_sq = np.full(cand_end - cand_start, np.inf, dtype=np.float64)

        for ref_start in range(0, n_ref, chunk_size):
            ref_end = min(ref_start + chunk_size, n_ref)
            ref_chunk = reference[ref_start:ref_end]
            ref_sq_slice = ref_sq_norms[None, ref_start:ref_end]

            sq_dists = cand_sq_norms + ref_sq_slice - 2.0 * (cand_chunk @ ref_chunk.T)
            # Suppress negative or floating-point roundoff noise for identical points
            tol = 1e-15 * np.maximum(1.0, cand_sq_norms + ref_sq_slice)
            sq_dists = np.where(sq_dists <= tol, 0.0, sq_dists)
            np.minimum(chunk_min_sq, sq_dists.min(axis=1), out=chunk_min_sq)

        min_distances[cand_start:cand_end] = np.sqrt(chunk_min_sq)

    return np.ascontiguousarray(min_distances, dtype=np.float64)


class StaticDiversitySampling(BaseStrategy):
    """Selects unlabeled samples farthest from the current labeled set (static batch)."""

    def __init__(self, seed: int = 42, distance_chunk_size: int = 512) -> None:
        super().__init__(name="static_diversity", seed=seed)
        if (
            isinstance(distance_chunk_size, bool)
            or not isinstance(distance_chunk_size, int)
            or distance_chunk_size < 1
        ):
            raise ValueError(
                f"distance_chunk_size must be an integer >= 1, got {distance_chunk_size!r}."
            )
        self.distance_chunk_size = distance_chunk_size

    def get_params(self) -> dict[str, Any]:
        return {
            **super().get_params(),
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
        """Select up to ``batch_size`` candidates with largest min Euclidean distance."""
        del model
        X_lab, _, X_unlab, k = self._validate_inputs(
            X_labeled, y_labeled, X_unlabeled, batch_size
        )
        if k == 0:
            self.last_diagnostics = {"min_distances": np.empty(0, dtype=np.float64)}
            return np.empty(0, dtype=np.int64)

        min_dists = compute_min_euclidean_distances(
            X_unlab,
            X_lab,
            chunk_size=self.distance_chunk_size,
        )
        selected = self._select_top_k(min_dists, k)
        self.last_diagnostics = {"min_distances": min_dists}
        return self._validate_selected_indices(selected, X_unlab.shape[0], k)


StrategyRegistry.register("static_diversity", StaticDiversitySampling, overwrite=True)
