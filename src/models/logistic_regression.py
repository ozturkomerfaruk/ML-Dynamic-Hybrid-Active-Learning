"""Logistic Regression classifier wrapper configured from YAML parameters."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.models.base import BaseClassifier

_LR_SUPPORTS_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


class LogisticRegressionClassifier(BaseClassifier):
    """Multi-class Logistic Regression with warning-free scikit-learn 1.10+ support."""

    def __init__(
        self,
        seed: int = 42,
        params: Mapping[str, Any] | None = None,
        num_classes: int | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "C": 1.0,
            "max_iter": 1000,
            "solver": "lbfgs",
        }
        merged = {**defaults, **(dict(params) if params is not None else {})}
        super().__init__(
            name="logistic_regression",
            seed=seed,
            params=merged,
            num_classes=num_classes,
        )

    def _build_estimator(
        self,
        y_encoded: np.ndarray,
        num_present_classes: int,
    ) -> LogisticRegression:
        del y_encoded, num_present_classes
        max_iter = int(self.params.get("max_iter", 1000))
        solver = str(self.params.get("solver", "lbfgs"))
        tol = float(self.params.get("tol", 1e-4))

        kwargs: dict[str, Any] = {
            "max_iter": max_iter,
            "solver": solver,
            "tol": tol,
            "random_state": self.seed,
        }

        if _LR_SUPPORTS_ALPHA:
            if "alpha" in self.params and self.params["alpha"] is not None:
                alpha = float(self.params["alpha"])
            else:
                c_val = float(self.params.get("C", 1.0))
                if c_val <= 0.0:
                    raise ValueError(f"LogisticRegression C must be > 0, got {c_val}.")
                alpha = 1.0 / c_val
            kwargs["alpha"] = alpha
        else:
            c_val = float(self.params.get("C", 1.0))
            if c_val <= 0.0:
                raise ValueError(f"LogisticRegression C must be > 0, got {c_val}.")
            kwargs["C"] = c_val

        return LogisticRegression(**kwargs)
