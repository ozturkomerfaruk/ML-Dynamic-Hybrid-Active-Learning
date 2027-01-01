"""Isolated Oracle holding ground-truth labels for active learning simulation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class Oracle:
    """Encapsulates ground-truth training labels and reveals only queried indices."""

    def __init__(self, y_train: np.ndarray) -> None:
        arr = np.asarray(y_train)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("Oracle requires a non-empty 1D integer label array.")
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"Oracle labels must have integer dtype, got {arr.dtype}.")
        if arr.min() < 0:
            raise ValueError(f"Oracle labels must be non-negative, got min={int(arr.min())}.")

        labels_copy = np.ascontiguousarray(arr, dtype=np.int64).copy()
        labels_copy.setflags(write=False)
        self.__ground_truth: np.ndarray = labels_copy
        self._queried: set[int] = set()

    @property
    def num_samples(self) -> int:
        """Total number of training instances known to the Oracle."""
        return int(self.__ground_truth.shape[0])

    @property
    def queried_count(self) -> int:
        """Number of unique sample indices whose labels have been revealed."""
        return len(self._queried)

    @property
    def queried_indices(self) -> np.ndarray:
        """Sorted copy of all sample indices queried so far."""
        return np.array(sorted(self._queried), dtype=np.int64)

    def has_queried(self, index: int) -> bool:
        """Return True if ``index`` has already been queried."""
        return int(index) in self._queried

    def query(self, indices: Sequence[int] | np.ndarray) -> np.ndarray:
        """Reveal ground-truth labels strictly for the requested unique indices."""
        idx_arr = np.asarray(indices)
        if idx_arr.ndim != 1:
            raise ValueError(f"indices must be 1D, got {idx_arr.ndim}D.")
        if idx_arr.size == 0:
            return np.empty(0, dtype=np.int64)
        if idx_arr.dtype == np.bool_ or not np.issubdtype(idx_arr.dtype, np.integer):
            raise ValueError(f"indices must have integer dtype, got {idx_arr.dtype}.")

        idx_int = idx_arr.astype(np.int64, copy=False)
        if idx_int.min() < 0 or idx_int.max() >= self.num_samples:
            raise IndexError(
                f"Queried indices must lie in [0, {self.num_samples - 1}], "
                f"got range [{int(idx_int.min())}, {int(idx_int.max())}]."
            )

        idx_list = idx_int.tolist()
        if len(set(idx_list)) != len(idx_list):
            raise ValueError("Duplicate indices are not allowed in a single Oracle query.")

        already_queried = [idx for idx in idx_list if idx in self._queried]
        if already_queried:
            raise ValueError(
                f"Indices already queried from Oracle cannot be re-queried: {already_queried[:10]}"
            )

        self._queried.update(idx_list)
        return np.ascontiguousarray(self.__ground_truth[idx_int].copy(), dtype=np.int64)

    def __repr__(self) -> str:
        return (
            f"Oracle(num_samples={self.num_samples}, "
            f"queried_count={self.queried_count})"
        )
