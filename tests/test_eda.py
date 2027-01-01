"""Unit and integration tests for Phase 3 Exploratory Data Analysis (EDA)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.analysis.eda import (
    analyze_dataset,
    compute_correlation_analysis,
    compute_pca_2d,
    run_eda,
)
from src.datasets import Dataset, DatasetFactory
from src.utils.config import DEFAULT_CONFIG_PATH, load_config


def test_eda_detects_missing_infinite_and_imbalance_on_synthetic_data() -> None:
    X_train = np.array(
        [
            [1.0, 2.0, 5.0],
            [2.0, 4.0, 5.0],
            [np.nan, 6.0, 5.0],
            [4.0, np.inf, 5.0],
            [5.0, 10.0, 5.0],
        ],
        dtype=np.float64,
    )
    y_train = np.array([0, 0, 0, 0, 1], dtype=np.int64)
    X_test = np.array([[1.5, 3.0, 5.0], [2.5, 5.0, 5.0]], dtype=np.float64)
    y_test = np.array([0, 1], dtype=np.int64)

    ds_dirty = Dataset(
        name="synthetic_dirty",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        num_classes=2,
        feature_names=("f0", "f1_double", "f2_const"),
    )
    dirty_summary = analyze_dataset(ds_dirty, seed=42)["summary"]
    assert dirty_summary["missing_values"]["train"] == 1
    assert dirty_summary["missing_values"]["total"] == 1
    assert dirty_summary["infinite_values"]["train"] == 1
    assert dirty_summary["infinite_values"]["total"] == 1
    assert dirty_summary["class_distribution"]["train"]["imbalance_ratio"] == 4.0

    # Clean version for full analyze_dataset check including constant column & PCA
    X_clean = np.array(
        [
            [1.0, 2.0, 5.0],
            [2.0, 4.0, 5.0],
            [3.0, 6.0, 5.0],
            [4.0, 8.0, 5.0],
            [5.0, 10.0, 5.0],
        ],
        dtype=np.float64,
    )
    ds = Dataset(
        name="synthetic",
        X_train=X_clean,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        num_classes=2,
        feature_names=("f0", "f1_double", "f2_const"),
    )
    result = analyze_dataset(ds, seed=42)
    summary = result["summary"]

    assert summary["missing_values"]["total"] == 0
    assert summary["infinite_values"]["total"] == 0
    assert summary["class_distribution"]["train"]["imbalance_ratio"] == 4.0
    assert summary["feature_value_summary"]["constant_features_train"] == 1
    assert summary["correlation_summary"]["num_active_features"] == 2
    assert summary["correlation_summary"]["num_constant_features"] == 1
    assert summary["correlation_summary"]["max_abs_corr"] >= 0.999999


def test_pca_2d_is_visualization_only_and_preserves_original_data() -> None:
    ds = DatasetFactory.load("digits")
    X_train_before = ds.X_train.copy()
    X_test_before = ds.X_test.copy()

    pca_info = compute_pca_2d(ds, seed=42)
    assert pca_info["train_projection"].shape == (ds.num_train, 2)
    assert pca_info["test_projection"].shape == (ds.num_test, 2)
    assert np.isfinite(pca_info["train_projection"]).all()
    assert np.isfinite(pca_info["test_projection"]).all()
    assert 0.0 < pca_info["cumulative_explained_variance"] <= 1.0

    # Original dataset dimensions and values must remain intact
    assert ds.num_features == 64
    assert np.array_equal(ds.X_train, X_train_before)
    assert np.array_equal(ds.X_test, X_test_before)


def test_har_correlation_analysis_handles_all_561_features() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    har = DatasetFactory.load("har", config=cfg)
    corr = compute_correlation_analysis(har.X_train, feature_names=har.feature_names)

    assert corr["num_active_features"] == 561
    assert corr["num_constant_features"] == 0
    assert corr["num_pairs"] == 561 * 560 // 2
    assert corr["summary"]["pairs_ge_090"] > 0
    assert corr["heatmap_matrix"].shape == (30, 30)
    assert len(corr["top_pairs"]) == 25


def test_run_eda_creates_expected_artifacts(tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    output = run_eda(
        config=cfg,
        datasets_to_run=("digits",),
        output_dir=tmp_path,
    )

    summary_path = output["summary_path"]
    assert summary_path.is_file()
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "digits" in loaded
    assert loaded["digits"]["total_samples"] == 1797
    assert loaded["digits"]["missing_values"]["total"] == 0
    assert loaded["digits"]["infinite_values"]["total"] == 0

    expected_files = [
        "digits_feature_stats.csv",
        "digits_top_correlations.csv",
        "digits_class_distribution.png",
        "digits_class_distribution.pdf",
        "digits_feature_distributions.png",
        "digits_feature_distributions.pdf",
        "digits_pca_2d.png",
        "digits_pca_2d.pdf",
        "digits_correlation_analysis.png",
        "digits_correlation_analysis.pdf",
    ]
    for fname in expected_files:
        file_path = tmp_path / fname
        assert file_path.is_file() and file_path.stat().st_size > 0
