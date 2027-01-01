"""Random Forest classifier wrapper with controlled seed and CPU thread limit."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.models.base import BaseClassifier


class RandomForestClassifierModel(BaseClassifier):
    """Random Forest classifier with configurable tree count, seed, and n_jobs."""

    def __init__(
        self,
        seed: int = 42,
        params: Mapping[str, Any] | None = None,
        num_classes: int | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "n_estimators": 200,
            "max_depth": None,
            "n_jobs": 2,
        }
        merged = {**defaults, **(dict(params) if params is not None else {})}
        super().__init__(
            name="random_forest",
            seed=seed,
            params=merged,
            num_classes=num_classes,
        )

    def _build_estimator(
        self,
        y_encoded: np.ndarray,
        num_present_classes: int,
    ) -> RandomForestClassifier:
        del y_encoded, num_present_classes
        n_estimators = int(self.params.get("n_estimators", 200))
        max_depth = self.params.get("max_depth", None)
        if max_depth is not None:
            max_depth = int(max_depth)
        n_jobs = int(self.params.get("n_jobs", 2))
        if n_estimators < 1:
            raise ValueError(f"n_estimators must be >= 1, got {n_estimators}.")
        if n_jobs < 1:
            raise ValueError(f"n_jobs must be >= 1, got {n_jobs}.")

        kwargs: dict[str, Any] = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "n_jobs": n_jobs,
            "random_state": self.seed,
        }
        if "min_samples_split" in self.params:
            kwargs["min_samples_split"] = int(self.params["min_samples_split"])
        if "min_samples_leaf" in self.params:
            kwargs["min_samples_leaf"] = int(self.params["min_samples_leaf"])

        return RandomForestClassifier(**kwargs)
