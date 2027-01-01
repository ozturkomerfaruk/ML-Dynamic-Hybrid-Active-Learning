"""PoolManager separating labeled and unlabeled pools without label leakage."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.active_learning.initial_sampling import sample_initial_indices
from src.active_learning.oracle import Oracle


class PoolManager:
    """Manages labeled/unlabeled training pools and enforces non-duplicate updates."""

    def __init__(
        self,
        X_train: np.ndarray,
        initial_indices: Sequence[int] | np.ndarray,
        initial_labels: Sequence[int] | np.ndarray,
    ) -> None:
        X_arr = np.asarray(X_train, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError("X_train must be a non-empty 2D numeric array.")
        if not np.isfinite(X_arr).all():
            raise ValueError("X_train must not contain NaN or infinite values.")

        self._X_pool = np.ascontiguousarray(X_arr, dtype=np.float64).copy()
        self._X_pool.setflags(write=False)

        self._num_total = int(self._X_pool.shape[0])
        self._labeled_indices: list[int] = []
        self._labeled_labels: list[int] = []
        self._labeled_set: set[int] = set()
        self._unlabeled_mask = np.ones(self._num_total, dtype=bool)

        init_idx = self._validate_new_indices(initial_indices)
        init_lbl = self._validate_labels(initial_labels, expected_len=init_idx.size)
        if init_idx.size == 0:
            raise ValueError("PoolManager requires at least one initial labeled sample.")

        self._initial_indices = init_idx.copy()
        self._apply_update(init_idx, init_lbl)

    def _validate_new_indices(self, indices: Sequence[int] | np.ndarray) -> np.ndarray:
        idx_arr = np.asarray(indices)
        if idx_arr.ndim != 1:
            raise ValueError(f"indices must be 1D, got {idx_arr.ndim}D.")
        if idx_arr.size == 0:
            return np.empty(0, dtype=np.int64)
        if idx_arr.dtype == np.bool_ or not np.issubdtype(idx_arr.dtype, np.integer):
            raise ValueError(f"indices must have integer dtype, got {idx_arr.dtype}.")

        idx_int = np.ascontiguousarray(idx_arr, dtype=np.int64)
        if idx_int.min() < 0 or idx_int.max() >= self._num_total:
            raise IndexError(
                f"Pool indices must lie in [0, {self._num_total - 1}], "
                f"got range [{int(idx_int.min())}, {int(idx_int.max())}]."
            )

        idx_list = idx_int.tolist()
        if len(set(idx_list)) != len(idx_list):
            raise ValueError("Duplicate indices are not allowed when updating the pool.")

        duplicates = [idx for idx in idx_list if idx in self._labeled_set]
        if duplicates:
            raise ValueError(
                f"Samples are already in the labeled pool and cannot be re-added: {duplicates[:10]}"
            )
        return idx_int

    @staticmethod
    def _validate_labels(
        labels: Sequence[int] | np.ndarray,
        expected_len: int,
    ) -> np.ndarray:
        lbl_arr = np.asarray(labels)
        if lbl_arr.ndim != 1:
            raise ValueError(f"labels must be 1D, got {lbl_arr.ndim}D.")
        if lbl_arr.size != expected_len:
            raise ValueError(
                f"indices and labels lengths do not match: {expected_len} vs {lbl_arr.size}."
            )
        if lbl_arr.size == 0:
            return np.empty(0, dtype=np.int64)
        if lbl_arr.dtype == np.bool_ or not np.issubdtype(lbl_arr.dtype, np.integer):
            raise ValueError(f"labels must have integer dtype, got {lbl_arr.dtype}.")
        lbl_int = np.ascontiguousarray(lbl_arr, dtype=np.int64)
        if lbl_int.min() < 0:
            raise ValueError(f"labels must be non-negative, got min={int(lbl_int.min())}.")
        return lbl_int

    def _apply_update(self, indices: np.ndarray, labels: np.ndarray) -> None:
        if indices.size == 0:
            return
        self._labeled_indices.extend(indices.tolist())
        self._labeled_labels.extend(labels.tolist())
        self._labeled_set.update(indices.tolist())
        self._unlabeled_mask[indices] = False

    @property
    def num_total(self) -> int:
        """Total number of training samples in the pool."""
        return self._num_total

    @property
    def num_labeled(self) -> int:
        """Current number of labeled samples."""
        return len(self._labeled_indices)

    @property
    def num_unlabeled(self) -> int:
        """Current number of remaining unlabeled samples."""
        return self._num_total - len(self._labeled_indices)

    @property
    def initial_indices(self) -> np.ndarray:
        """Copy of the initial labeled global indices."""
        return self._initial_indices.copy()

    def is_labeled(self, index: int) -> bool:
        """Return True if global pool ``index`` is currently labeled."""
        return int(index) in self._labeled_set

    def get_labeled_indices(self) -> np.ndarray:
        """Return global pool indices of all labeled samples in acquisition order."""
        return np.array(self._labeled_indices, dtype=np.int64)

    def get_labeled_data(self) -> tuple[np.ndarray, np.ndarray]:
        """Return copies of ``(X_labeled, y_labeled)`` for model training."""
        idx = np.array(self._labeled_indices, dtype=np.int64)
        X_labeled = np.ascontiguousarray(self._X_pool[idx].copy(), dtype=np.float64)
        y_labeled = np.array(self._labeled_labels, dtype=np.int64)
        return X_labeled, y_labeled

    def get_unlabeled_indices(self) -> np.ndarray:
        """Return sorted global pool indices of all remaining unlabeled samples."""
        return np.ascontiguousarray(np.flatnonzero(self._unlabeled_mask), dtype=np.int64)

    def get_unlabeled_data(self) -> np.ndarray:
        """Return feature matrix ``X_unlabeled`` aligned with ``get_unlabeled_indices()``."""
        unlabeled_idx = self.get_unlabeled_indices()
        return np.ascontiguousarray(
            self._X_pool[unlabeled_idx].copy(), dtype=np.float64
        )

    def resolve_unlabeled_positions(
        self,
        local_positions: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        """Map local positions inside ``X_unlabeled`` to global pool indices."""
        pos_arr = np.asarray(local_positions)
        if pos_arr.ndim != 1:
            raise ValueError(f"local_positions must be 1D, got {pos_arr.ndim}D.")
        if pos_arr.size == 0:
            return np.empty(0, dtype=np.int64)
        if pos_arr.dtype == np.bool_ or not np.issubdtype(pos_arr.dtype, np.integer):
            raise ValueError(
                f"local_positions must have integer dtype, got {pos_arr.dtype}."
            )

        unlabeled_idx = self.get_unlabeled_indices()
        pos_int = pos_arr.astype(np.int64, copy=False)
        if pos_int.min() < 0 or pos_int.max() >= unlabeled_idx.size:
            raise IndexError(
                f"Unlabeled local positions must lie in [0, {unlabeled_idx.size - 1}], "
                f"got range [{int(pos_int.min())}, {int(pos_int.max())}]."
            )
        if np.unique(pos_int).size != pos_int.size:
            raise ValueError("Duplicate local positions returned by sampling strategy.")
        return np.ascontiguousarray(unlabeled_idx[pos_int], dtype=np.int64)

    def add_labeled_samples(
        self,
        indices: Sequence[int] | np.ndarray,
        labels: Sequence[int] | np.ndarray,
    ) -> None:
        """Move global ``indices`` from unlabeled to labeled pool with Oracle ``labels``."""
        idx_int = self._validate_new_indices(indices)
        lbl_int = self._validate_labels(labels, expected_len=idx_int.size)
        self._apply_update(idx_int, lbl_int)

    def get_labeled_ratio(self) -> float:
        """Return the fraction of training samples currently in the labeled pool."""
        return float(self.num_labeled / self._num_total)


def initialize_active_learning_pool(
    X_train: np.ndarray,
    y_train: np.ndarray,
    initial_ratio: float = 0.05,
    seed: int = 42,
    min_per_class: int = 1,
) -> tuple[PoolManager, Oracle, np.ndarray]:
    """Build synchronized initial ``(PoolManager, Oracle, initial_indices)`` for a seed."""
    initial_indices = sample_initial_indices(
        y_train=y_train,
        initial_ratio=initial_ratio,
        seed=seed,
        min_per_class=min_per_class,
    )
    oracle = Oracle(y_train)
    initial_labels = oracle.query(initial_indices)
    pool = PoolManager(
        X_train=X_train,
        initial_indices=initial_indices,
        initial_labels=initial_labels,
    )
    return pool, oracle, initial_indices
