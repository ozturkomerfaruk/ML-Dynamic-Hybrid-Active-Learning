"""Feature preprocessing and scaling utilities."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "PreprocessedResult": ("src.preprocessing.preprocessor", "PreprocessedResult"),
    "load_processed_dataset": ("src.preprocessing.preprocessor", "load_processed_dataset"),
    "prepare_processed_datasets": (
        "src.preprocessing.preprocessor",
        "prepare_processed_datasets",
    ),
    "preprocess_dataset": ("src.preprocessing.preprocessor", "preprocess_dataset"),
    "save_processed_dataset": ("src.preprocessing.preprocessor", "save_processed_dataset"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
