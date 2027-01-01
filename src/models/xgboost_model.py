"""CPU XGBoost multi-class classifier wrapper configured from YAML parameters."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from xgboost import XGBClassifier

from src.models.base import BaseClassifier


class XGBoostClassifierModel(BaseClassifier):
    """XGBoost classifier configured for CPU multi-class probability prediction."""

    def __init__(
        self,
        seed: int = 42,
        params: Mapping[str, Any] | None = None,
        num_classes: int | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.1,
            "tree_method": "hist",
            "device": "cpu",
            "n_jobs": 2,
            "eval_metric": "mlogloss",
        }
        merged = {**defaults, **(dict(params) if params is not None else {})}
        super().__init__(
            name="xgboost",
            seed=seed,
            params=merged,
            num_classes=num_classes,
        )

    def _build_estimator(
        self,
        y_encoded: np.ndarray,
        num_present_classes: int,
    ) -> XGBClassifier:
        del y_encoded
        n_estimators = int(self.params.get("n_estimators", 200))
        max_depth = int(self.params.get("max_depth", 6))
        learning_rate = float(self.params.get("learning_rate", 0.1))
        tree_method = str(self.params.get("tree_method", "hist"))
        device = str(self.params.get("device", "cpu"))
        n_jobs = int(self.params.get("n_jobs", 2))

        if n_estimators < 1:
            raise ValueError(f"n_estimators must be >= 1, got {n_estimators}.")
        if max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {max_depth}.")
        if learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {learning_rate}.")
        if n_jobs < 1:
            raise ValueError(f"n_jobs must be >= 1, got {n_jobs}.")

        kwargs: dict[str, Any] = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "tree_method": tree_method,
            "device": device,
            "n_jobs": n_jobs,
            "random_state": self.seed,
            "verbosity": 0,
        }

        if num_present_classes > 2:
            kwargs["objective"] = "multi:softprob"
            kwargs["num_class"] = num_present_classes
            kwargs["eval_metric"] = str(self.params.get("eval_metric", "mlogloss"))
        else:
            kwargs["objective"] = "binary:logistic"
            eval_metric = str(self.params.get("eval_metric", "logloss"))
            kwargs["eval_metric"] = (
                "logloss" if eval_metric == "mlogloss" else eval_metric
            )

        if "subsample" in self.params:
            kwargs["subsample"] = float(self.params["subsample"])
        if "colsample_bytree" in self.params:
            kwargs["colsample_bytree"] = float(self.params["colsample_bytree"])

        return XGBClassifier(**kwargs)
