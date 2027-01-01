"""Digits dataset loader with deterministic stratified 80/20 train/test splitting."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from src.datasets.base import Dataset


def load_digits_dataset(
    test_size: float = 0.2,
    split_seed: int = 42,
    stratify: bool = True,
) -> Dataset:
    """Load scikit-learn's Digits dataset as a 64-feature stratified train/test split."""
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must lie in (0, 1), got {test_size}.")

    bunch = load_digits()
    X = np.asarray(bunch.data, dtype=np.float64)
    y = np.asarray(bunch.target, dtype=np.int64)

    stratify_labels = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=split_seed,
        stratify=stratify_labels,
    )

    feature_names = tuple(str(name) for name in bunch.feature_names)
    class_names = tuple(str(label) for label in bunch.target_names)

    return Dataset(
        name="digits",
        X_train=np.ascontiguousarray(X_train, dtype=np.float64),
        y_train=np.ascontiguousarray(y_train, dtype=np.int64),
        X_test=np.ascontiguousarray(X_test, dtype=np.float64),
        y_test=np.ascontiguousarray(y_test, dtype=np.int64),
        num_classes=len(class_names),
        feature_names=feature_names,
        class_names=class_names,
    )
