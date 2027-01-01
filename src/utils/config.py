"""YAML configuration loading, merging, validation, and directory management."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/experiment.yaml")

REQUIRED_SECTIONS: tuple[str, ...] = (
    "project",
    "hardware",
    "paths",
    "logging",
    "datasets",
    "preprocessing",
    "active_learning",
    "models",
    "strategies",
)

VALID_LOG_LEVELS: frozenset[str] = frozenset(
    {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
)


class ConfigError(ValueError):
    """Raised when a YAML configuration file is malformed or fails validation."""


def merge_configs(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
) -> dict[str, Any]:
    """Recursively merge ``override`` onto a deep copy of ``base``."""
    merged: dict[str, Any] = deepcopy(dict(base))
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], Mapping)
            and isinstance(value, Mapping)
        ):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _require_bool_free_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"'{field_name}' must be an integer, got {value!r}.")
    return value


def _require_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"'{field_name}' must be numeric, got {value!r}.")
    return float(value)


def validate_config(config: Mapping[str, Any]) -> None:
    """Validate required sections and parameter invariants of a project config."""
    if not isinstance(config, Mapping):
        raise ConfigError("Configuration root must be a mapping.")

    for section in REQUIRED_SECTIONS:
        if section not in config or not isinstance(config[section], Mapping):
            raise ConfigError(
                f"Missing or invalid required configuration section: '{section}'."
            )

    project = config["project"]
    seed = _require_bool_free_int(project.get("seed"), "project.seed")
    if seed < 0:
        raise ConfigError("'project.seed' must be non-negative.")

    seeds = project.get("seeds")
    if not isinstance(seeds, list) or not seeds:
        raise ConfigError("'project.seeds' must be a non-empty list of integers.")
    parsed_seeds = [
        _require_bool_free_int(item, "project.seeds[]") for item in seeds
    ]
    if any(item < 0 for item in parsed_seeds):
        raise ConfigError("All entries in 'project.seeds' must be non-negative.")
    if len(set(parsed_seeds)) != len(parsed_seeds):
        raise ConfigError("'project.seeds' must not contain duplicate values.")

    hardware = config["hardware"]
    n_jobs = _require_bool_free_int(hardware.get("n_jobs"), "hardware.n_jobs")
    if n_jobs < 1:
        raise ConfigError("'hardware.n_jobs' must be >= 1.")
    chunk_size = _require_bool_free_int(
        hardware.get("distance_chunk_size"), "hardware.distance_chunk_size"
    )
    if chunk_size < 1:
        raise ConfigError("'hardware.distance_chunk_size' must be >= 1.")

    log_cfg = config["logging"]
    level = str(log_cfg.get("level", "")).upper()
    if level not in VALID_LOG_LEVELS:
        raise ConfigError(
            f"'logging.level' must be one of {sorted(VALID_LOG_LEVELS)}, got {level!r}."
        )

    al_cfg = config["active_learning"]
    initial_ratio = _require_number(
        al_cfg.get("initial_labeled_ratio"),
        "active_learning.initial_labeled_ratio",
    )
    target_ratio = _require_number(
        al_cfg.get("target_budget_ratio"),
        "active_learning.target_budget_ratio",
    )
    batch_ratio = _require_number(
        al_cfg.get("batch_ratio"),
        "active_learning.batch_ratio",
    )
    alpha = _require_number(al_cfg.get("alpha"), "active_learning.alpha")
    qbc_size = _require_bool_free_int(
        al_cfg.get("qbc_committee_size"),
        "active_learning.qbc_committee_size",
    )

    if not (0.0 < initial_ratio < 1.0):
        raise ConfigError(
            "'active_learning.initial_labeled_ratio' must lie in (0, 1)."
        )
    if not (initial_ratio <= target_ratio <= 1.0):
        raise ConfigError(
            "'active_learning.target_budget_ratio' must satisfy "
            "initial_labeled_ratio <= target_budget_ratio <= 1.0."
        )
    if not (0.0 < batch_ratio <= 1.0):
        raise ConfigError("'active_learning.batch_ratio' must lie in (0, 1].")
    if not (0.0 <= alpha <= 1.0):
        raise ConfigError("'active_learning.alpha' must lie in [0, 1].")
    if qbc_size < 2:
        raise ConfigError("'active_learning.qbc_committee_size' must be >= 2.")

    paths = config["paths"]
    if not paths:
        raise ConfigError("'paths' section must define at least one directory.")
    for path_key, path_value in paths.items():
        if not isinstance(path_value, str) or not path_value.strip():
            raise ConfigError(
                f"'paths.{path_key}' must be a non-empty path string."
            )


def load_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    overrides: Mapping[str, Any] | None = None,
    validate: bool = True,
) -> dict[str, Any]:
    """Load a YAML configuration file, apply optional overrides, and validate."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as handle:
            raw_data = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML file '{path}': {exc}") from exc

    if not isinstance(raw_data, Mapping):
        raise ConfigError(
            f"Configuration file '{path}' must contain a top-level YAML mapping."
        )

    config: dict[str, Any] = dict(raw_data)
    if overrides is not None:
        config = merge_configs(config, overrides)

    if validate:
        validate_config(config)

    return config


def save_config(config: Mapping[str, Any], output_path: str | Path) -> Path:
    """Serialize a configuration mapping to a YAML file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(
            dict(config),
            handle,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )
    return path


def ensure_project_directories(
    config: Mapping[str, Any],
    root: str | Path | None = None,
) -> dict[str, Path]:
    """Create all project directories declared in ``config['paths']``."""
    paths_cfg = config.get("paths")
    if not isinstance(paths_cfg, Mapping):
        raise ConfigError("Configuration must contain a 'paths' mapping.")

    base_dir = Path(root) if root is not None else Path.cwd()
    created: dict[str, Path] = {}
    for key, rel_or_abs in paths_cfg.items():
        target = Path(rel_or_abs)
        if not target.is_absolute():
            target = base_dir / target
        target.mkdir(parents=True, exist_ok=True)
        created[key] = target
    return created
