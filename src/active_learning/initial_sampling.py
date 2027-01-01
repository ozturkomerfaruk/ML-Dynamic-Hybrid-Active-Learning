"""Deterministic stratified initial pool sampling with guaranteed class coverage."""

from __future__ import annotations

import numpy as np


def sample_initial_indices(
    y_train: np.ndarray,
    initial_ratio: float = 0.05,
    seed: int = 42,
    min_per_class: int = 1,
) -> np.ndarray:
    """Select an initial labeled index subset preserving every class deterministically.

    For a fixed ``(y_train, initial_ratio, seed, min_per_class)``, this function
    always returns the exact same sorted ``int64`` index array so that all active
    learning strategies evaluated under the same seed start from an identical
    initial labeled pool.
    """
    y = np.asarray(y_train)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("y_train must be a non-empty 1D integer array.")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"y_train must have integer dtype, got {y.dtype}.")
    if not (0.0 < initial_ratio < 1.0):
        raise ValueError(f"initial_ratio must lie in (0, 1), got {initial_ratio}.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}.")
    if isinstance(min_per_class, bool) or not isinstance(min_per_class, int) or min_per_class < 1:
        raise ValueError(
            f"min_per_class must be an integer >= 1, got {min_per_class!r}."
        )

    n_total = int(y.shape[0])
    classes, class_counts = np.unique(y, return_counts=True)
    num_classes = int(classes.size)

    if int(class_counts.min()) < min_per_class:
        raise ValueError(
            f"Every class must have at least {min_per_class} sample(s); "
            f"minimum class count is {int(class_counts.min())}."
        )

    requested = int(round(n_total * initial_ratio))
    min_required = num_classes * min_per_class
    target_size = max(requested, min_required)
    if target_size >= n_total:
        raise ValueError(
            f"Initial sample size ({target_size}) must be strictly smaller than "
            f"total training samples ({n_total})."
        )

    # Start with guaranteed minimum per class, then allocate remaining budget
    # proportionally to remaining per-class capacity (largest-remainder method).
    alloc = np.full(num_classes, min_per_class, dtype=np.int64)
    remaining_budget = target_size - int(alloc.sum())

    rng = np.random.default_rng(seed)

    if remaining_budget > 0:
        capacity = class_counts - alloc
        raw_shares = remaining_budget * (capacity / capacity.sum())
        extra_floor = np.minimum(np.floor(raw_shares).astype(np.int64), capacity)
        alloc += extra_floor
        leftover = target_size - int(alloc.sum())

        if leftover > 0:
            remainders = raw_shares - extra_floor
            # Break exact ties deterministically via rng jitter on a copy
            available_mask = alloc < class_counts
            tie_break = rng.random(num_classes) * 1e-12
            priority = np.where(available_mask, remainders + tie_break, -1.0)
            order = np.argsort(priority)[::-1]
            for cls_pos in order:
                if leftover == 0:
                    break
                if alloc[cls_pos] < class_counts[cls_pos]:
                    alloc[cls_pos] += 1
                    leftover -= 1

    selected_parts: list[np.ndarray] = []
    for cls_pos, cls_label in enumerate(classes.tolist()):
        cls_indices = np.flatnonzero(y == cls_label)
        chosen = rng.choice(cls_indices, size=int(alloc[cls_pos]), replace=False)
        selected_parts.append(chosen.astype(np.int64))

    selected = np.sort(np.concatenate(selected_parts)).astype(np.int64)

    # Final invariant verification
    if selected.shape[0] != target_size or np.unique(selected).size != target_size:
        raise RuntimeError("Initial sampling failed uniqueness or target-size invariant.")
    if np.unique(y[selected]).size != num_classes:
        raise RuntimeError("Initial sampling failed full class coverage invariant.")

    return np.ascontiguousarray(selected, dtype=np.int64)
