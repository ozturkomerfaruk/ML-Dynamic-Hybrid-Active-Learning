"""ModelFactory providing unified creation of all four benchmark classifiers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.models.base import BaseClassifier
from src.models.logistic_regression import LogisticRegressionClassifier
from src.models.random_forest import RandomForestClassifierModel
from src.models.svm import SVMClassifier
from src.models.xgboost_model import XGBoostClassifierModel


class ModelFactory:
    """Factory creating configured classifiers under a shared BaseClassifier API."""

    _REGISTRY: dict[str, type[BaseClassifier]] = {
        "logistic_regression": LogisticRegressionClassifier,
        "random_forest": RandomForestClassifierModel,
        "svm": SVMClassifier,
        "xgboost": XGBoostClassifierModel,
    }

    SUPPORTED_MODELS: tuple[str, ...] = tuple(_REGISTRY.keys())

    @classmethod
    def available_models(cls) -> tuple[str, ...]:
        """Return names of all supported classifiers."""
        return cls.SUPPORTED_MODELS

    @classmethod
    def create(
        cls,
        name: str,
        seed: int = 42,
        config: Mapping[str, Any] | None = None,
        num_classes: int | None = None,
        **overrides: Any,
    ) -> BaseClassifier:
        """Instantiate a classifier by name using YAML config and optional overrides."""
        normalized = name.strip().lower()
        if normalized not in cls._REGISTRY:
            raise ValueError(
                f"Unsupported model {name!r}. Supported models: {cls.SUPPORTED_MODELS}."
            )

        params: dict[str, Any] = {}
        if config is not None:
            models_cfg = config.get("models", {})
            if isinstance(models_cfg, Mapping) and normalized in models_cfg:
                model_section = models_cfg[normalized]
                if isinstance(model_section, Mapping):
                    params.update(dict(model_section))

            hardware_cfg = config.get("hardware", {})
            if (
                normalized in {"random_forest", "xgboost"}
                and "n_jobs" not in params
                and isinstance(hardware_cfg, Mapping)
                and "n_jobs" in hardware_cfg
            ):
                params["n_jobs"] = int(hardware_cfg["n_jobs"])

        params.update(overrides)
        model_cls = cls._REGISTRY[normalized]
        return model_cls(seed=seed, params=params, num_classes=num_classes)
