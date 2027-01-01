"""Query by Committee (QBC) baseline strategy using 5-model vote entropy."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from src.models import BaseClassifier, ModelFactory
from src.strategies.base import BaseStrategy
from src.strategies.registry import StrategyRegistry
from src.utils.seed import derive_seed


def compute_vote_entropy(votes: np.ndarray) -> np.ndarray:
    """Compute Shannon vote entropy across committee member predictions.

    Args:
        votes: 2D integer array of shape ``(committee_size, num_samples)``.

    Returns:
        1D ``float64`` array of shape ``(num_samples,)`` with vote entropy in
        ``[0, ln(committee_size)]``.
    """
    vote_arr = np.asarray(votes)
    if vote_arr.ndim != 2 or vote_arr.shape[0] < 2:
        raise ValueError(
            f"votes must be 2D with committee_size >= 2, got shape {vote_arr.shape}."
        )
    if vote_arr.shape[1] == 0:
        return np.empty(0, dtype=np.float64)
    if not np.issubdtype(vote_arr.dtype, np.integer):
        raise ValueError(f"votes must have integer dtype, got {vote_arr.dtype}.")

    committee_size, num_samples = vote_arr.shape
    inv_m = 1.0 / float(committee_size)
    entropies = np.zeros(num_samples, dtype=np.float64)

    for idx in range(num_samples):
        _, counts = np.unique(vote_arr[:, idx], return_counts=True)
        probs = counts.astype(np.float64) * inv_m
        entropies[idx] = float(-np.sum(probs * np.log(probs)))

    return np.ascontiguousarray(np.maximum(entropies, 0.0), dtype=np.float64)


def build_class_preserving_subsamples(
    y_labeled: np.ndarray,
    committee_size: int = 5,
    subsample_ratio: float = 0.8,
    rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    """Generate distinct class-preserving index subsamples for each committee member."""
    y = np.asarray(y_labeled)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("y_labeled must be a non-empty 1D integer array.")
    if isinstance(committee_size, bool) or not isinstance(committee_size, int) or committee_size < 2:
        raise ValueError(
            f"committee_size must be an integer >= 2, got {committee_size!r}."
        )
    if not (0.0 < subsample_ratio <= 1.0):
        raise ValueError(
            f"subsample_ratio must lie in (0, 1], got {subsample_ratio}."
        )

    generator = rng if rng is not None else np.random.default_rng(42)
    classes, class_counts = np.unique(y, return_counts=True)
    class_indices = {
        int(cls): np.flatnonzero(y == cls).astype(np.int64) for cls in classes.tolist()
    }

    # Determine whether subsampling without replacement can vary across members.
    # For each class keep at least min(2, n_c) samples so calibrated classifiers stay valid.
    per_class_k = {
        int(cls): min(
            int(cnt),
            max(min(2, int(cnt)), int(round(subsample_ratio * int(cnt)))),
        )
        for cls, cnt in zip(classes.tolist(), class_counts.tolist())
    }
    can_vary_without_replacement = any(
        per_class_k[int(cls)] < int(cnt)
        for cls, cnt in zip(classes.tolist(), class_counts.tolist())
    )

    subsamples: list[np.ndarray] = []
    seen_signatures: set[tuple[int, ...]] = set()

    for _ in range(committee_size):
        chosen_indices: np.ndarray | None = None
        for _attempt in range(25):
            parts: list[np.ndarray] = []
            if can_vary_without_replacement:
                for cls in classes.tolist():
                    pool_c = class_indices[int(cls)]
                    k_c = per_class_k[int(cls)]
                    parts.append(generator.choice(pool_c, size=k_c, replace=False))
            else:
                # Tiny pool where every class has <= 2 samples: stratified bootstrap
                # ensuring all classes remain represented while varying sample multiplicities.
                for cls in classes.tolist():
                    pool_c = class_indices[int(cls)]
                    n_c = pool_c.size
                    if n_c == 1:
                        parts.append(pool_c.copy())
                    else:
                        first_distinct = generator.choice(pool_c, size=min(2, n_c), replace=False)
                        extra = generator.choice(pool_c, size=max(0, n_c - 1), replace=True)
                        parts.append(np.concatenate([first_distinct, extra]))

            candidate = np.sort(np.concatenate(parts)).astype(np.int64)
            sig = tuple(candidate.tolist())
            chosen_indices = candidate
            if sig not in seen_signatures:
                seen_signatures.add(sig)
                break

        assert chosen_indices is not None
        subsamples.append(np.ascontiguousarray(chosen_indices, dtype=np.int64))

    return subsamples


class QueryByCommitteeSampling(BaseStrategy):
    """Selects samples with the highest vote entropy across a 5-model committee."""

    def __init__(
        self,
        seed: int = 42,
        committee_size: int = 5,
        subsample_ratio: float = 0.8,
        model_builder: Callable[[int], Any] | None = None,
    ) -> None:
        super().__init__(name="qbc", seed=seed)
        if isinstance(committee_size, bool) or not isinstance(committee_size, int) or committee_size < 2:
            raise ValueError(
                f"committee_size must be an integer >= 2, got {committee_size!r}."
            )
        if not (0.0 < subsample_ratio <= 1.0):
            raise ValueError(
                f"subsample_ratio must lie in (0, 1], got {subsample_ratio}."
            )
        self.committee_size = committee_size
        self.subsample_ratio = float(subsample_ratio)
        self._model_builder = model_builder
        self._round_counter = 0

    def reset_seed(self, seed: int | None = None) -> None:
        super().reset_seed(seed=seed)
        self._round_counter = 0

    def get_params(self) -> dict[str, Any]:
        return {
            **super().get_params(),
            "committee_size": self.committee_size,
            "subsample_ratio": self.subsample_ratio,
        }

    def _instantiate_member(self, template_model: Any, member_seed: int) -> Any:
        if self._model_builder is not None:
            return self._model_builder(member_seed)
        if isinstance(template_model, BaseClassifier):
            member_params = dict(template_model.params)
            # Committee members only produce discrete class votes via predict(),
            # avoiding redundant 5-fold Platt calibration inside QBC for SVM.
            if template_model.name == "svm":
                member_params["probability"] = False
            return ModelFactory.create(
                name=template_model.name,
                seed=member_seed,
                num_classes=template_model.num_classes,
                **member_params,
            )
        raise TypeError(
            "QueryByCommitteeSampling requires either a BaseClassifier model or an "
            "explicit model_builder callable."
        )

    def select(
        self,
        model: Any,
        X_labeled: np.ndarray,
        y_labeled: np.ndarray,
        X_unlabeled: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        """Train committee on class-preserving subsamples and rank by vote entropy."""
        X_lab, y_lab, X_unlab, k = self._validate_inputs(
            X_labeled, y_labeled, X_unlabeled, batch_size
        )
        if k == 0:
            self.last_diagnostics = {
                "vote_entropy": np.empty(0, dtype=np.float64),
                "subsamples": [],
            }
            return np.empty(0, dtype=np.int64)

        self._round_counter += 1
        subsamples = build_class_preserving_subsamples(
            y_labeled=y_lab,
            committee_size=self.committee_size,
            subsample_ratio=self.subsample_ratio,
            rng=self._rng,
        )

        votes = np.empty((self.committee_size, X_unlab.shape[0]), dtype=np.int64)
        for member_idx, sub_idx in enumerate(subsamples):
            member_seed = derive_seed(
                self.seed, "qbc", self._round_counter, member_idx
            )
            member = self._instantiate_member(model, member_seed)
            member.fit(X_lab[sub_idx], y_lab[sub_idx])
            preds = np.asarray(member.predict(X_unlab), dtype=np.int64).reshape(-1)
            votes[member_idx] = preds

        vote_entropy = compute_vote_entropy(votes)
        selected = self._select_top_k(vote_entropy, k)
        self.last_diagnostics = {
            "vote_entropy": vote_entropy,
            "votes": votes,
            "subsamples": subsamples,
        }
        return self._validate_selected_indices(selected, X_unlab.shape[0], k)


StrategyRegistry.register("qbc", QueryByCommitteeSampling, overwrite=True)
