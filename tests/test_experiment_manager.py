"""Comprehensive unit tests for Phase 15 Experiment Management System."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.experiments.experiment_manager import (
    ExperimentManager,
    ExperimentSpec,
    strategy_folder_name,
)
from src.utils.config import DEFAULT_CONFIG_PATH, load_config


def test_experiment_spec_unique_ids_and_folder_naming() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)

    s_rand = ExperimentSpec("digits", "logistic_regression", "random", 42).normalized(cfg)
    s_dh50 = ExperimentSpec("digits", "logistic_regression", "dynamic_hybrid", 42).normalized(cfg)
    s_dh25 = ExperimentSpec(
        "digits", "logistic_regression", "dynamic_hybrid", 42, alpha=0.25
    ).normalized(cfg)
    s_seed2 = ExperimentSpec("digits", "logistic_regression", "random", 123).normalized(cfg)

    assert s_rand.strategy_folder == "random"
    assert s_dh50.strategy_folder == "dynamic_hybrid"
    assert s_dh25.strategy_folder == "dynamic_hybrid_alpha_0.25"
    assert strategy_folder_name("static_hybrid", 0.50) == "static_hybrid"
    assert strategy_folder_name("static_hybrid", 0.75) == "static_hybrid_alpha_0.75"

    ids = {
        s_rand.experiment_id,
        s_dh50.experiment_id,
        s_dh25.experiment_id,
        s_seed2.experiment_id,
    }
    assert len(ids) == 4
    # Deterministic on repeated creation
    assert s_dh50.experiment_id == ExperimentSpec(
        "digits", "logistic_regression", "dynamic_hybrid", 42, alpha=0.50
    ).normalized(cfg).experiment_id


def test_run_grid_folder_structure_skip_completed_and_consolidation(
    tmp_path: Path,
) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    manager = ExperimentManager(config=cfg, results_root=tmp_path / "results")

    summary_1 = manager.run_grid(
        datasets=("digits",),
        models=("logistic_regression",),
        strategies=("random", "entropy", "dynamic_hybrid"),
        seeds=(42, 123),
        initial_labeled_ratio=0.05,
        target_budget_ratio=0.07,
        batch_ratio=0.01,
        suite_name="test_suite",
    )

    assert summary_1["total_specs"] == 6
    assert summary_1["executed_completed"] == 6
    assert summary_1["skipped_completed"] == 0
    assert summary_1["failed"] == 0

    # Verify directory layout matches results/<dataset>/<model>/<strategy>/seed_<seed>/
    sample_dir = (
        tmp_path
        / "results"
        / "digits"
        / "logistic_regression"
        / "dynamic_hybrid"
        / "seed_42"
    )
    assert (sample_dir / "metrics.csv").is_file()
    assert (sample_dir / "run_details.json").is_file()
    assert (sample_dir / "params.yaml").is_file()
    assert (sample_dir / "status.json").is_file()

    status_doc = json.loads((sample_dir / "status.json").read_text(encoding="utf-8"))
    assert status_doc["status"] == "completed"
    assert status_doc["started_at"] is not None
    assert status_doc["finished_at"] is not None
    assert status_doc["duration_s"] >= 0.0
    assert status_doc["completed_rounds"] == 3  # 5%, 6%, 7%

    params_doc = yaml.safe_load((sample_dir / "params.yaml").read_text(encoding="utf-8"))
    assert params_doc["experiment_id"] == status_doc["experiment_id"]
    assert params_doc["alpha"] == pytest.approx(0.50)

    # Consolidation check
    cons = summary_1["consolidation"]
    assert cons is not None
    assert cons["completed_runs"] == 6
    assert cons["missing_or_incomplete_runs"] == 0
    assert cons["total_rows"] == 18  # 6 runs x 3 rounds
    assert Path(cons["consolidated_csv"]).is_file()
    assert Path(cons["manifest_csv"]).is_file()

    # Re-running the same grid must skip all 6 completed experiments
    summary_2 = manager.run_grid(
        datasets=("digits",),
        models=("logistic_regression",),
        strategies=("random", "entropy", "dynamic_hybrid"),
        seeds=(42, 123),
        initial_labeled_ratio=0.05,
        target_budget_ratio=0.07,
        batch_ratio=0.01,
        suite_name="test_suite",
    )
    assert summary_2["executed_completed"] == 0
    assert summary_2["skipped_completed"] == 6
    assert summary_2["failed"] == 0

    # Verify original started_at timestamp was untouched on skip
    status_after = json.loads((sample_dir / "status.json").read_text(encoding="utf-8"))
    assert status_after["started_at"] == status_doc["started_at"]


def test_restart_incomplete_run_and_log_failed_run(tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    manager = ExperimentManager(config=cfg, results_root=tmp_path / "results")

    # First run one valid experiment
    st1 = manager.run_experiment(
        dataset="digits",
        model="logistic_regression",
        strategy="entropy",
        seed=42,
        initial_labeled_ratio=0.05,
        target_budget_ratio=0.07,
        batch_ratio=0.01,
    )
    assert st1.status == "completed"
    run_dir = Path(st1.run_dir)

    # Simulate an interrupted/half-finished experiment: status="running" and truncated CSV
    status_doc = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    status_doc["status"] = "running"
    status_doc["finished_at"] = None
    (run_dir / "status.json").write_text(json.dumps(status_doc), encoding="utf-8")
    pd.read_csv(run_dir / "metrics.csv").iloc[:1].to_csv(run_dir / "metrics.csv", index=False)

    # Manager must detect incomplete state and restart cleanly
    st_resumed = manager.run_experiment(
        dataset="digits",
        model="logistic_regression",
        strategy="entropy",
        seed=42,
        initial_labeled_ratio=0.05,
        target_budget_ratio=0.07,
        batch_ratio=0.01,
    )
    assert st_resumed.status == "completed"
    assert st_resumed.restarted_from_incomplete is True
    assert st_resumed.completed_rounds == 3
    assert len(pd.read_csv(run_dir / "metrics.csv")) == 3

    # Test failure logging + continue_on_error inside a multi-spec suite
    specs = [
        ExperimentSpec(
            "digits", "logistic_regression", "random", 42,
            initial_labeled_ratio=0.05, target_budget_ratio=0.06, batch_ratio=0.01,
        ),
        ExperimentSpec(
            "digits", "logistic_regression", "nonexistent_strategy", 42,
            initial_labeled_ratio=0.05, target_budget_ratio=0.06, batch_ratio=0.01,
        ),
        ExperimentSpec(
            "digits", "logistic_regression", "margin", 42,
            initial_labeled_ratio=0.05, target_budget_ratio=0.06, batch_ratio=0.01,
        ),
    ]
    suite_res = manager.run_specs(
        specs=specs,
        suite_name="mixed_suite",
        continue_on_error=True,
    )
    assert suite_res["executed_completed"] == 2
    assert suite_res["failed"] == 1
    assert manager.failure_log_path.is_file()
    failure_lines = manager.failure_log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(failure_lines) == 1
    failed_entry = json.loads(failure_lines[0])
    assert failed_entry["status"] == "failed"
    assert failed_entry["strategy"] == "nonexistent_strategy"
    assert "Unsupported strategy" in failed_entry["error_message"]

    # Consolidation accurately flags the 1 missing/failed run while merging the 2 completed runs
    cons = suite_res["consolidation"]
    assert cons["completed_runs"] == 2
    assert cons["missing_or_incomplete_runs"] == 1
    assert cons["total_rows"] == 4  # 2 completed runs x 2 rounds
