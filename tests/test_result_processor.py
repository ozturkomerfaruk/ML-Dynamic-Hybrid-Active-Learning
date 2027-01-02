"""Unit and integrity tests for Phase 20 Result Processing module."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.analysis.result_processor import (
    analyze_batch_redundancy,
    analyze_selected_class_distributions,
    collect_expected_experiment_registry,
    compute_per_run_metrics,
    run_result_processing,
)
from src.experiments.experiment_manager import ExperimentManager, ExperimentSpec
from src.experiments.full_supervised import FROZEN_CONFIG_PATH
from src.utils.config import load_config


def test_collect_expected_experiment_registry_counts() -> None:
    cfg = load_config(FROZEN_CONFIG_PATH)
    reg = collect_expected_experiment_registry(cfg)
    assert len(reg["main_benchmark"]) == 560
    assert len(reg["sensitivity"]) == 400
    assert len(reg["ablation"]) == 320
    # 560 (Main) + 240 (Sensitivity new: a=0, 0.25, 0.75) + 80 (Ablation new: static_hybrid) = 880
    assert len(reg["unique_specs"]) == 880
    assert len({s.experiment_id for s in reg["unique_specs"]}) == 880


def test_per_run_aulc_and_budget10_ratio_exact_math() -> None:
    # Linear ramp f1 = 0.80 at 0.05 -> 0.90 at 0.10 -> 0.95 at 0.50
    df = pd.DataFrame(
        [
            {
                "experiment_id": "exp1",
                "dataset": "digits",
                "model": "logistic_regression",
                "strategy": "entropy",
                "strategy_folder": "entropy",
                "alpha": np.nan,
                "seed": 42,
                "round": 0,
                "labeled_count": 72,
                "target_budget_ratio": 0.05,
                "is_reporting_budget": True,
                "batch_size_acquired": 0,
                "accuracy": 0.80,
                "precision": 0.80,
                "recall": 0.80,
                "f1_score": 0.80,
                "training_time": 0.1,
                "selection_time": 0.0,
                "inference_time": 0.01,
            },
            {
                "experiment_id": "exp1",
                "dataset": "digits",
                "model": "logistic_regression",
                "strategy": "entropy",
                "strategy_folder": "entropy",
                "alpha": np.nan,
                "seed": 42,
                "round": 1,
                "labeled_count": 144,
                "target_budget_ratio": 0.10,
                "is_reporting_budget": True,
                "batch_size_acquired": 72,
                "accuracy": 0.90,
                "precision": 0.90,
                "recall": 0.90,
                "f1_score": 0.90,
                "training_time": 0.2,
                "selection_time": 0.05,
                "inference_time": 0.01,
            },
            {
                "experiment_id": "exp1",
                "dataset": "digits",
                "model": "logistic_regression",
                "strategy": "entropy",
                "strategy_folder": "entropy",
                "alpha": np.nan,
                "seed": 42,
                "round": 2,
                "labeled_count": 718,
                "target_budget_ratio": 0.50,
                "is_reporting_budget": True,
                "batch_size_acquired": 574,
                "accuracy": 0.96,
                "precision": 0.96,
                "recall": 0.96,
                "f1_score": 0.96,
                "training_time": 0.3,
                "selection_time": 0.10,
                "inference_time": 0.01,
            },
        ]
    )
    fs_df = pd.DataFrame(
        [
            {
                "dataset": "digits",
                "model": "logistic_regression",
                "seed": 42,
                "f1_score": 1.00,
                "accuracy": 1.00,
            }
        ]
    )
    out = compute_per_run_metrics(df, full_supervised_df=fs_df)
    assert len(out) == 1
    row = out.iloc[0]

    # Exact trapezoidal area over [0.05, 0.10, 0.50]:
    # 0.5*(0.80+0.90)*0.05 + 0.5*(0.90+0.96)*0.40 = 0.0425 + 0.3720 = 0.4145; / 0.45 = 0.921111...
    assert row["aulc_macro_f1"] == pytest.approx(0.4145 / 0.45, abs=1e-12)
    assert row["f1_at_10_to_full_ratio"] == pytest.approx(0.90, abs=1e-12)
    assert row["f1_at_50_to_full_ratio"] == pytest.approx(0.96, abs=1e-12)
    assert row["min_budget_95pct_full_f1"] == pytest.approx(0.50, abs=1e-12)
    assert pd.isna(row["min_budget_98pct_full_f1"])
    assert row["total_training_time"] == pytest.approx(0.6, abs=1e-12)
    assert row["total_selection_time"] == pytest.approx(0.15, abs=1e-12)


def test_class_distribution_and_batch_redundancy_exact_behavior() -> None:
    # 4 well-separated clusters of 20 points each (80 points total, 4 classes),
    # with indices 0..3 forming a near-duplicate sub-cluster inside cluster 0
    rng = np.random.default_rng(7)
    centers = np.array([[0.0, 0.0], [50.0, 0.0], [0.0, 50.0], [50.0, 50.0]])
    X_parts = [c + rng.normal(scale=0.5, size=(20, 2)) for c in centers]
    X_train = np.vstack(X_parts)
    X_train[:4] = np.array([[0.0, 0.0], [0.001, 0.0], [0.0, 0.001], [0.001, 0.001]])
    y_train = np.repeat(np.arange(4, dtype=np.int64), 20)
    ds_mock = SimpleNamespace(X_train=X_train, y_train=y_train, num_classes=4)

    # Strategy A ("clustered"): picks 4 points all from cluster 0 (indices 0,1,2,3) -> redundant + imbalanced
    # Strategy B ("diverse"): picks 1 point from each cluster (indices 0,20,40,60) -> zero redundancy + uniform
    cons_df = pd.DataFrame(
        [
            {
                "dataset": "toy",
                "model": "lr",
                "strategy": "clustered",
                "strategy_folder": "clustered",
                "seed": 42,
                "acquired_indices": "0;1;2;3",
                "acquired_labels": "0;0;0;0",
            },
            {
                "dataset": "toy",
                "model": "lr",
                "strategy": "diverse",
                "strategy_folder": "diverse",
                "seed": 42,
                "acquired_indices": "0;20;40;60",
                "acquired_labels": "0;1;2;3",
            },
        ]
    )

    cls_sum, cls_det = analyze_selected_class_distributions(cons_df, {"toy": ds_mock})
    assert len(cls_sum) == 2
    assert len(cls_det) == 8

    row_div_cls = cls_sum[cls_sum["strategy_folder"] == "diverse"].iloc[0]
    row_clu_cls = cls_sum[cls_sum["strategy_folder"] == "clustered"].iloc[0]
    assert row_div_cls["acquired_class_entropy_norm_mean"] == pytest.approx(1.0, abs=1e-12)
    assert row_div_cls["tv_distance_from_train_prior_mean"] == pytest.approx(0.0, abs=1e-12)
    assert row_clu_cls["acquired_class_entropy_norm_mean"] == pytest.approx(0.0, abs=1e-12)
    assert row_clu_cls["tv_distance_from_train_prior_mean"] == pytest.approx(0.75, abs=1e-12)

    red_df, _ = analyze_batch_redundancy(cons_df, {"toy": ds_mock}, seed=42)
    row_div_red = red_df[red_df["strategy_folder"] == "diverse"].iloc[0]
    row_clu_red = red_df[red_df["strategy_folder"] == "clustered"].iloc[0]
    assert row_clu_red["near_neighbor_co_selection_rate_mean"] == pytest.approx(1.0, abs=1e-12)
    assert row_clu_red["same_class_nn_rate_mean"] == pytest.approx(1.0, abs=1e-12)
    assert row_div_red["near_neighbor_co_selection_rate_mean"] == pytest.approx(0.0, abs=1e-12)
    assert row_div_red["same_class_nn_rate_mean"] == pytest.approx(0.0, abs=1e-12)
    assert row_div_red["batch_mean_pairwise_dist_mean"] > 100.0 * row_clu_red["batch_mean_pairwise_dist_mean"]


def test_run_result_processing_detects_missing_and_writes_artifacts(tmp_path: Path) -> None:
    cfg = load_config(FROZEN_CONFIG_PATH)
    res_root = tmp_path / "results"
    mgr = ExperimentManager(config=cfg, results_root=res_root)

    # Execute 2 runs, leave 1 expected spec intentionally missing
    mgr.run_experiment(
        dataset="digits",
        model="logistic_regression",
        strategy="random",
        seed=42,
        initial_labeled_ratio=0.05,
        target_budget_ratio=0.08,
        batch_ratio=0.01,
    )
    mgr.run_experiment(
        dataset="digits",
        model="logistic_regression",
        strategy="dynamic_hybrid",
        seed=42,
        alpha=0.50,
        initial_labeled_ratio=0.05,
        target_budget_ratio=0.08,
        batch_ratio=0.01,
    )

    fs_path = res_root / "tables" / "full_supervised_runs.csv"
    fs_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "dataset": "digits",
                "model": "logistic_regression",
                "seed": 42,
                "accuracy": 0.9722,
                "f1_score": 0.9719,
            }
        ]
    ).to_csv(fs_path, index=False)

    specs = [
        ExperimentSpec("digits", "logistic_regression", "random", 42, None, 0.05, 0.08, 0.01),
        ExperimentSpec("digits", "logistic_regression", "dynamic_hybrid", 42, 0.50, 0.05, 0.08, 0.01),
        ExperimentSpec("digits", "logistic_regression", "entropy", 42, None, 0.05, 0.08, 0.01),
    ]

    out = run_result_processing(
        config=cfg,
        results_root=res_root,
        specs=specs,
        full_supervised_runs_path=fs_path,
        expected_full_supervised_runs=1,
    )

    audit = out["summary"]["audit"]
    assert audit["expected_unique_al_runs"] == 3
    assert audit["completed_unique_al_runs"] == 2
    assert audit["missing_runs_count"] == 1
    assert audit["all_complete"] is False
    for path in out["artifact_paths"].values():
        assert Path(path).is_file()


def test_phase20_repo_outputs_integrity_if_present() -> None:
    summary_path = Path("results/tables/phase20_result_processing_summary.json")
    if not summary_path.is_file():
        pytest.skip("Phase 20 result processing artifacts not generated yet.")

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["audit"]["all_complete"] is True
    assert payload["audit"]["expected_unique_al_runs"] == 880
    assert payload["audit"]["completed_unique_al_runs"] == 880
    assert payload["audit"]["missing_runs_count"] == 0
    assert payload["audit"]["incomplete_runs_count"] == 0
    assert payload["audit"]["failed_runs_count"] == 0
    assert payload["audit"]["full_supervised_audit"]["found_runs"] == 80
    assert payload["audit"]["full_supervised_audit"]["all_complete"] is True

    per_run = pd.read_csv(payload["artifacts"]["per_run_metrics_csv"])
    curves = pd.read_csv(payload["artifacts"]["budget_curves_csv"])
    strat_sum = pd.read_csv(payload["artifacts"]["strategy_summary_csv"])
    timing = pd.read_csv(payload["artifacts"]["timing_comparison_csv"])
    b10 = pd.read_csv(payload["artifacts"]["budget10_vs_full_csv"])
    cls_df = pd.read_csv(payload["artifacts"]["class_distribution_csv"])
    red_df = pd.read_csv(payload["artifacts"]["batch_redundancy_csv"])

    assert len(per_run) == 880
    assert len(curves) == 88 * 46  # 4,048 rows
    assert len(strat_sum) == 88
    assert len(timing) == 88
    assert len(b10) == 88
    assert len(cls_df) == 88
    assert len(red_df) == 88
    assert per_run[["aulc_macro_f1", "f1_at_10_to_full_ratio"]].notna().all().all()
    assert red_df[["batch_mean_pairwise_dist_mean", "near_neighbor_co_selection_rate_mean"]].notna().all().all()
