"""Result aggregation, EDA, and statistical analysis package."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "analyze_dataset": ("src.analysis.eda", "analyze_dataset"),
    "compute_correlation_analysis": ("src.analysis.eda", "compute_correlation_analysis"),
    "compute_feature_statistics": ("src.analysis.eda", "compute_feature_statistics"),
    "compute_pca_2d": ("src.analysis.eda", "compute_pca_2d"),
    "run_eda": ("src.analysis.eda", "run_eda"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
