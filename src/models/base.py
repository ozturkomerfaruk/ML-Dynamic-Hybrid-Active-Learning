"""Common abstract classifier interface shared by all Phase 5 models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from copy import deepcopy
from typing import Any, Self

import numpy as np


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}.")
    return seed


class BaseClassifier(ABC):
    """Unified wrapper guaranteeing fit/predict/predict_proba across classifiers."""

    def __init__(
        self,
        name: str,
        seed: int = 42,
        params: Mapping[str, Any] | None = None,
        num_classes: int | None = None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Classifier name must be a non-empty string.")
        if num_classes is not None and (
            isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2
        ):
            raise ValueError(f"num_classes must be an integer >= 2, got {num_classes!r}.")

        self.name = name
        self.seed = _validate_seed(seed)
        self.params: dict[str, Any] = deepcopy(dict(params)) if params is not None else {}
        self.num_classes = num_classes

        self._estimator: Any = None
        self._classes: np.ndarray | None = None
        self._total_classes: int | None = num_classes
        self._label_to_encoded: dict[int, int] | None = None

    @property
    def is_fitted(self) -> bool:
        """Return True once ``fit`` has completed."""
        return self._estimator is not None and self._classes is not None

    @property
    def classes_(self) -> np.ndarray:
        """Sorted original class labels observed during ``fit``."""
        if self._classes is None:
            raise RuntimeError(f"Model '{self.name}' is not fitted yet.")
        return self._classes.copy()

    @property
    def estimator(self) -> Any:
        """Underlying fitted estimator instance."""
        if self._estimator is None:
            raise RuntimeError(f"Model '{self.name}' is not fitted yet.")
        return self._estimator

    def get_params(self) -> dict[str, Any]:
        """Return configured hyperparameters along with model name and seed."""
        return {
            "name": self.name,
            "seed": self.seed,
            "num_classes": self.num_classes,
            **deepcopy(self.params),
        }

    @abstractmethod
    def _build_estimator(self, y_encoded: np.ndarray, num_present_classes: int) -> Any:
        """Instantiate an unfitted underlying estimator for the training labels."""

    def _validate_features(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"X must be a 2D array, got {arr.ndim}D.")
        if arr.shape[0] == 0:
            raise ValueError("X must contain at least one sample.")
        if not np.isfinite(arr).all():
            raise ValueError("X must not contain NaN or infinite values.")
        return np.ascontiguousarray(arr, dtype=np.float64)

    def _validate_labels(self, y: np.ndarray, n_samples: int) -> np.ndarray:
        arr = np.asarray(y)
        if arr.ndim != 1:
            raise ValueError(f"y must be a 1D array, got {arr.ndim}D.")
        if arr.shape[0] != n_samples:
            raise ValueError(
                f"X and y sample counts do not match: {n_samples} vs {arr.shape[0]}."
            )
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"y must have integer dtype, got {arr.dtype}.")
        if arr.min() < 0:
            raise ValueError(f"y labels must be non-negative, got min={int(arr.min())}.")
        return np.ascontiguousarray(arr, dtype=np.int64)

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        """Fit the underlying estimator on features ``X`` and integer labels ``y``."""
        X_arr = self._validate_features(X)
        y_arr = self._validate_labels(y, X_arr.shape[0])

        present_classes = np.unique(y_arr)
        if present_classes.size < 2:
            raise ValueError(
                f"Model '{self.name}' requires at least 2 classes to fit, "
                f"got {present_classes.tolist()}."
            )

        inferred_total = int(present_classes.max()) + 1
        if self.num_classes is not None:
            if inferred_total > self.num_classes:
                raise ValueError(
                    f"Label {int(present_classes.max())} exceeds num_classes={self.num_classes}."
                )
            total_classes = self.num_classes
        else:
            total_classes = inferred_total

        # Map observed labels to contiguous [0..k-1] so estimators like XGBoost never fail
        # if a small active-learning or QBC subset omits a label index.
        is_contiguous = np.array_equal(present_classes, np.arange(present_classes.size))
        if is_contiguous:
            y_encoded = y_arr
            label_to_encoded = None
        else:
            label_to_encoded = {
                int(orig): idx for idx, orig in enumerate(present_classes.tolist())
            }
            y_encoded = np.array(
                [label_to_encoded[int(lbl)] for lbl in y_arr], dtype=np.int64
            )

        estimator = self._build_estimator(
            y_encoded=y_encoded,
            num_present_classes=int(present_classes.size),
        )
        estimator.fit(X_arr, y_encoded)

        self._estimator = estimator
        self._classes = present_classes.astype(np.int64, copy=True)
        self._total_classes = total_classes
        self._label_to_encoded = label_to_encoded
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict integer class labels for samples ``X``."""
        if not self.is_fitted or self._classes is None:
            raise RuntimeError(f"Model '{self.name}' must be fitted before predict().")

        X_arr = self._validate_features(X)
        raw_pred = np.asarray(self._estimator.predict(X_arr), dtype=np.int64).reshape(-1)
        if self._label_to_encoded is None:
            return np.ascontiguousarray(raw_pred, dtype=np.int64)
        return np.ascontiguousarray(self._classes[raw_pred], dtype=np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities of shape ``(n_samples, num_classes)``."""
        if not self.is_fitted or self._classes is None or self._total_classes is None:
            raise RuntimeError(
                f"Model '{self.name}' must be fitted before predict_proba()."
            )

        X_arr = self._validate_features(X)
        if not hasattr(self._estimator, "predict_proba"):
            raise RuntimeError(
                f"Model '{self.name}' does not support probability estimates."
            )

        raw_proba = np.asarray(self._estimator.predict_proba(X_arr), dtype=np.float64)
        if raw_proba.ndim != 2 or raw_proba.shape[0] != X_arr.shape[0]:
            raise RuntimeError(
                f"Unexpected probability shape from '{self.name}': {raw_proba.shape}."
            )

        # Align probabilities to full [0..total_classes-1] column space
        if (
            self._label_to_encoded is None
            and raw_proba.shape[1] == self._total_classes
        ):
            proba = raw_proba
        else:
            proba = np.zeros((X_arr.shape[0], self._total_classes), dtype=np.float64)
            proba[:, self._classes] = raw_proba

        proba = np.clip(proba, 0.0, 1.0)
        row_sums = proba.sum(axis=1, keepdims=True)
        if np.any(row_sums <= 0.0):
            raise RuntimeError(
                f"Model '{self.name}' produced zero-sum probability rows."
            )
        proba = proba / row_sums
        return np.ascontiguousarray(proba, dtype=np.float64)
