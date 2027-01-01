"""Shared utilities for configuration, logging, seed control, and environment checks."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ConfigError": ("src.utils.config", "ConfigError"),
    "DEFAULT_CONFIG_PATH": ("src.utils.config", "DEFAULT_CONFIG_PATH"),
    "ensure_project_directories": ("src.utils.config", "ensure_project_directories"),
    "load_config": ("src.utils.config", "load_config"),
    "merge_configs": ("src.utils.config", "merge_configs"),
    "save_config": ("src.utils.config", "save_config"),
    "validate_config": ("src.utils.config", "validate_config"),
    "REQUIRED_PACKAGES": ("src.utils.environment", "REQUIRED_PACKAGES"),
    "check_environment": ("src.utils.environment", "check_environment"),
    "close_logger_handlers": ("src.utils.logging_utils", "close_logger_handlers"),
    "setup_logger": ("src.utils.logging_utils", "setup_logger"),
    "setup_logging_from_config": ("src.utils.logging_utils", "setup_logging_from_config"),
    "SeedManager": ("src.utils.seed", "SeedManager"),
    "derive_seed": ("src.utils.seed", "derive_seed"),
    "get_rng": ("src.utils.seed", "get_rng"),
    "set_seed": ("src.utils.seed", "set_seed"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
