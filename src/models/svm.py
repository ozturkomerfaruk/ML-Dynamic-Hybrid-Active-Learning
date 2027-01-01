"""RBF-kernel SVM classifier wrapper with calibrated probability estimation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from src.models.base import BaseClassifier


class SVMClassifier(BaseClassifier):
    """RBF SVM producing calibrated class probabilities via Platt scaling."""

    def __init__(
        self,
        seed: int = 42,
        params: Mapping[str, Any] | None = None,
        num_classes: int | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "kernel": "rbf",
            "C": 1.0,
            "gamma": "scale",
            "probability": True,
            "cv": 5,
        }
        merged = {**defaults, **(dict(params) if params is not None else {})}
        super().__init__(
            name="svm",
            seed=seed,
            params=merged,
            num_classes=num_classes,
        )

    def _build_estimator(
        self,
        y_encoded: np.ndarray,
        num_present_classes: int,
    ) -> Any:
        del num_present_classes
        kernel = str(self.params.get("kernel", "rbf"))
        c_val = float(self.params.get("C", 1.0))
        gamma = self.params.get("gamma", "scale")
        probability = bool(self.params.get("probability", True))
        requested_cv = int(self.params.get("cv", 5))

        if c_val <= 0.0:
            raise ValueError(f"SVM C must be > 0, got {c_val}.")

        base_svc = SVC(
            kernel=kernel,
            C=c_val,
            gamma=gamma,
            random_state=self.seed,
        )

        if not probability:
            return base_svc

        class_counts = np.bincount(y_encoded)
        min_class_count = int(class_counts[class_counts > 0].min())
        if min_class_count < 2:
            raise ValueError(
                "Calibrated SVM probability estimation requires at least 2 samples per class."
            )

        n_splits = min(requested_cv, min_class_count)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
        return CalibratedClassifierCV(
            estimator=base_svc,
            method="sigmoid",
            cv=cv,
            ensemble=False,
        )
