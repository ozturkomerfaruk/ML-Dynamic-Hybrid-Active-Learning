"""Shared dataset data model used across all datasets and experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Dataset:
    """Unified container for train/test feature matrices, labels, and metadata."""

    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    num_classes: int
    feature_names: tuple[str, ...] | None = None
    class_names: tuple[str, ...] | None = None
    train_subjects: np.ndarray | None = None
    test_subjects: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Dataset name must be a non-empty string.")

        self.X_train = np.asarray(self.X_train)
        self.y_train = np.asarray(self.y_train)
        self.X_test = np.asarray(self.X_test)
        self.y_test = np.asarray(self.y_test)

        if self.X_train.ndim != 2 or self.X_test.ndim != 2:
            raise ValueError(
                "X_train and X_test must be 2D arrays, got "
                f"{self.X_train.ndim}D and {self.X_test.ndim}D."
            )
        if self.X_train.shape[1] != self.X_test.shape[1]:
            raise ValueError(
                "X_train and X_test must have the same number of features, got "
                f"{self.X_train.shape[1]} and {self.X_test.shape[1]}."
            )
        if self.y_train.ndim != 1 or self.y_test.ndim != 1:
            raise ValueError(
                "y_train and y_test must be 1D arrays, got "
                f"{self.y_train.ndim}D and {self.y_test.ndim}D."
            )
        if self.X_train.shape[0] != self.y_train.shape[0]:
            raise ValueError(
                "X_train and y_train sample counts do not match: "
                f"{self.X_train.shape[0]} vs {self.y_train.shape[0]}."
            )
        if self.X_test.shape[0] != self.y_test.shape[0]:
            raise ValueError(
                "X_test and y_test sample counts do not match: "
                f"{self.X_test.shape[0]} vs {self.y_test.shape[0]}."
            )
        if self.X_train.shape[0] == 0 or self.X_test.shape[0] == 0:
            raise ValueError("Train and test splits must both be non-empty.")

        if isinstance(self.num_classes, bool) or not isinstance(self.num_classes, int) or self.num_classes < 2:
            raise ValueError(f"num_classes must be an integer >= 2, got {self.num_classes!r}.")

        if not np.issubdtype(self.y_train.dtype, np.integer) or not np.issubdtype(
            self.y_test.dtype, np.integer
        ):
            raise ValueError("y_train and y_test must have integer dtypes.")

        for split_name, labels in (("y_train", self.y_train), ("y_test", self.y_test)):
            if labels.min() < 0 or labels.max() >= self.num_classes:
                raise ValueError(
                    f"{split_name} labels must lie in [0, {self.num_classes - 1}], "
                    f"got [{int(labels.min())}, {int(labels.max())}]."
                )

        if self.feature_names is not None:
            self.feature_names = tuple(self.feature_names)
            if len(self.feature_names) != self.num_features:
                raise ValueError(
                    f"feature_names length ({len(self.feature_names)}) must match "
                    f"num_features ({self.num_features})."
                )

        if self.class_names is not None:
            self.class_names = tuple(self.class_names)
            if len(self.class_names) != self.num_classes:
                raise ValueError(
                    f"class_names length ({len(self.class_names)}) must match "
                    f"num_classes ({self.num_classes})."
                )

        if self.train_subjects is not None:
            self.train_subjects = np.asarray(self.train_subjects)
            if self.train_subjects.ndim != 1 or self.train_subjects.shape[0] != self.num_train:
                raise ValueError("train_subjects must be a 1D array matching X_train rows.")
        if self.test_subjects is not None:
            self.test_subjects = np.asarray(self.test_subjects)
            if self.test_subjects.ndim != 1 or self.test_subjects.shape[0] != self.num_test:
                raise ValueError("test_subjects must be a 1D array matching X_test rows.")
        if self.train_subjects is not None and self.test_subjects is not None:
            overlap = np.intersect1d(self.train_subjects, self.test_subjects)
            if overlap.size > 0:
                raise ValueError(
                    f"Subject leakage detected between train and test splits: {overlap.tolist()}"
                )

    @property
    def num_features(self) -> int:
        """Number of input features."""
        return int(self.X_train.shape[1])

    @property
    def num_train(self) -> int:
        """Number of training samples."""
        return int(self.X_train.shape[0])

    @property
    def num_test(self) -> int:
        """Number of test samples."""
        return int(self.X_test.shape[0])

    @property
    def total_samples(self) -> int:
        """Total number of samples across train and test splits."""
        return self.num_train + self.num_test
