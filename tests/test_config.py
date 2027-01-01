"""Unit tests for YAML configuration loading, merging, validation, and directory creation."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.utils.config import (
    DEFAULT_CONFIG_PATH,
    ConfigError,
    ensure_project_directories,
    load_config,
    merge_configs,
    save_config,
    validate_config,
)


def test_load_default_experiment_config() -> None:
    config = load_config(DEFAULT_CONFIG_PATH)

    assert config["project"]["name"] == "ML-Dynamic-Hybrid-Active-Learning"
    assert config["project"]["seed"] == 42
    assert len(config["project"]["seeds"]) == 10
    assert config["active_learning"]["initial_labeled_ratio"] == pytest.approx(0.05)
    assert config["active_learning"]["target_budget_ratio"] == pytest.approx(0.50)
    assert config["active_learning"]["batch_ratio"] == pytest.approx(0.01)
    assert config["active_learning"]["alpha"] == pytest.approx(0.50)
    assert config["active_learning"]["qbc_committee_size"] == 5
    assert set(config["models"].keys()) == {
        "logistic_regression",
        "random_forest",
        "svm",
        "xgboost",
    }


def test_merge_configs_does_not_mutate_inputs() -> None:
    base = {"project": {"seed": 42, "name": "demo"}, "active_learning": {"alpha": 0.5}}
    override = {"active_learning": {"alpha": 0.75}, "hardware": {"n_jobs": 1}}

    merged = merge_configs(base, override)

    assert merged["project"]["seed"] == 42
    assert merged["active_learning"]["alpha"] == 0.75
    assert merged["hardware"]["n_jobs"] == 1
    assert base["active_learning"]["alpha"] == 0.5
    assert "hardware" not in base


def test_load_config_with_overrides_and_save_roundtrip(tmp_path: Path) -> None:
    config = load_config(
        DEFAULT_CONFIG_PATH,
        overrides={"active_learning": {"alpha": 0.25}, "hardware": {"n_jobs": 1}},
    )
    assert config["active_learning"]["alpha"] == pytest.approx(0.25)
    assert config["hardware"]["n_jobs"] == 1

    saved_path = save_config(config, tmp_path / "nested" / "saved.yaml")
    reloaded = load_config(saved_path)
    assert reloaded == config


def test_load_config_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("project: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad_yaml)

    non_mapping = tmp_path / "list.yaml"
    non_mapping.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(non_mapping)


@pytest.mark.parametrize(
    "override",
    [
        {"project": {"seed": -1}},
        {"project": {"seed": True}},
        {"project": {"seeds": [42, 42]}},
        {"hardware": {"n_jobs": 0}},
        {"logging": {"level": "VERBOSE"}},
        {"active_learning": {"alpha": 1.5}},
        {"active_learning": {"initial_labeled_ratio": 0.6, "target_budget_ratio": 0.5}},
        {"active_learning": {"qbc_committee_size": 1}},
    ],
)
def test_validate_config_rejects_invalid_values(override: dict) -> None:
    base = load_config(DEFAULT_CONFIG_PATH)
    invalid = merge_configs(base, override)
    with pytest.raises(ConfigError):
        validate_config(invalid)


def test_ensure_project_directories_creates_all_paths(tmp_path: Path) -> None:
    config = load_config(DEFAULT_CONFIG_PATH)
    created = ensure_project_directories(config, root=tmp_path)

    assert set(created.keys()) == set(config["paths"].keys())
    for directory in created.values():
        assert directory.is_dir()
