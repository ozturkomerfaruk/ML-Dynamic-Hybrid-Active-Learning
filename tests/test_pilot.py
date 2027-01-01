"""Unit and integration tests for Phase 14 Pilot Experiment and Optimization."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.experiments.pilot import (
    ALL_PILOT_STRATEGIES,
    create_strategy_from_config,
    evaluate_models_within_train_cv,
    freeze_benchmark_config,
    get_memory_usage_mb,
    run_pilot_matrix,
)
from src.utils.config import DEFAULT_CONFIG_PATH, load_config


def test_memory_usage_and_all_strategies_factory() -> None:
    mem = get_memory_usage_mb()
    assert mem["current_rss_mb"] > 0.0
    assert mem["peak_rss_mb"] >= mem["current_rss_mb"] * 0.5

    cfg = load_config(DEFAULT_CONFIG_PATH)
    for strat_name in ALL_PILOT_STRATEGIES:
        strat = create_strategy_from_config(strat_name, seed=42, config=cfg)
        assert strat.name == strat_name


def test_frozen_benchmark_config_is_valid_and_marked_frozen(tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    frozen_dict, saved_path = freeze_benchmark_config(
        cfg,
        output_path=tmp_path / "frozen_test.yaml",
    )
    assert saved_path.is_file()
    reloaded = load_config(saved_path)
    assert reloaded["project"]["config_frozen"] is True
    assert reloaded["project"]["frozen_at_phase"] == 14
    assert reloaded["hardware"]["n_jobs"] == frozen_dict["hardware"]["n_jobs"]

    # Also verify the repository's frozen_benchmark.yaml matches experiment.yaml
    repo_frozen = Path("configs/frozen_benchmark.yaml")
    if repo_frozen.is_file():
        loaded_repo = load_config(repo_frozen)
        assert loaded_repo["project"]["config_frozen"] is True
        assert loaded_repo["models"] == cfg["models"]
        assert loaded_repo["hardware"] == cfg["hardware"]


def test_within_train_cv_and_mini_pilot_matrix_on_digits() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    cv_df = evaluate_models_within_train_cv(
        config=cfg,
        datasets=("digits",),
        models=("logistic_regression",),
        param_grids={"logistic_regression": [{"C": 1.0, "max_iter": 1000, "solver": "lbfgs"}]},
        seed=42,
    )
    assert len(cv_df) == 1
    assert cv_df["cv_macro_f1_mean"].iloc[0] >= 0.95

    pilot_df = run_pilot_matrix(
        config=cfg,
        datasets=("digits",),
        models=("logistic_regression",),
        strategies=ALL_PILOT_STRATEGIES,
        seed=42,
        initial_ratio=0.05,
        target_budget_ratio=0.07,
        batch_ratio=0.01,
    )
    assert len(pilot_df) == 9
    assert set(pilot_df["strategy"].tolist()) == set(ALL_PILOT_STRATEGIES)
    assert (pilot_df["total_training_time_s"] > 0.0).all()
    assert (pilot_df["peak_rss_mb"] > 0.0).all()
    # All 9 strategies share identical Round 0 F1 on Digits seed=42
    r0_f1s = pilot_df["round0_f1"].tolist()
    assert all(val == pytest.approx(r0_f1s[0]) for val in r0_f1s)
