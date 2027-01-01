"""Experiment runner and management utilities."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "run_prototype_experiment": (
        "src.experiments.prototype",
        "run_prototype_experiment",
    ),
    "run_supervised_smoke_test": (
        "src.experiments.supervised_smoke_test",
        "run_supervised_smoke_test",
    ),
    "verify_probabilities": (
        "src.experiments.supervised_smoke_test",
        "verify_probabilities",
    ),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
