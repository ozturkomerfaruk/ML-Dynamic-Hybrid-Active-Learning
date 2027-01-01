"""Unit and integration tests for Phase 4 Data Preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.datasets import Dataset, DatasetFactory
from src.preprocessing import (
    load_processed_dataset,
    prepare_processed_datasets,
    preprocess_dataset,
    save_processed_dataset,
)
from src.utils.config import DEFAULT_CONFIG_PATH, load_config


def test_scaler_fits_strictly_on_train_without_test_leakage() -> None:
    X_train = np.array(
        [[1.0, 10.0, 5.0], [2.0, 20.0, 5.0], [3.0, 30.0, 5.0], [4.0, 40.0, 5.0]],
        dtype=np.float32,
    )
    y_train = np.array([0, 1, 0, 1], dtype=np.int32)
    X_test_a = np.array([[2.5, 25.0, 5.0], [5.0, 50.0, 5.0]], dtype=np.float32)
    X_test_b = X_test_a + 1000.0
    y_test = np.array([0, 1], dtype=np.int32)

    ds_a = Dataset(
        name="toy",
        X_train=X_train.copy(),
        y_train=y_train.copy(),
        X_test=X_test_a.copy(),
        y_test=y_test.copy(),
        num_classes=2,
    )
    ds_b = Dataset(
        name="toy",
        X_train=X_train.copy(),
        y_train=y_train.copy(),
        X_test=X_test_b.copy(),
        y_test=y_test.copy(),
        num_classes=2,
    )

    res_a = preprocess_dataset(ds_a)
    res_b = preprocess_dataset(ds_b)

    # Fitted scaler parameters and scaled X_train must be identical regardless of X_test
    assert np.array_equal(res_a.scaler.mean_, res_b.scaler.mean_)
    assert np.array_equal(res_a.scaler.scale_, res_b.scaler.scale_)
    assert np.array_equal(res_a.dataset.X_train, res_b.dataset.X_train)

    # Dtypes enforced to float64 / int64; input Dataset untouched
    assert res_a.dataset.X_train.dtype == np.float64
    assert res_a.dataset.X_test.dtype == np.float64
    assert res_a.dataset.y_train.dtype == np.int64
    assert res_a.dataset.y_test.dtype == np.int64
    assert ds_a.X_train.dtype == np.float32

    # Constant feature stays 0.0 without NaN or Inf
    assert np.allclose(res_a.dataset.X_train[:, 2], 0.0)
    assert np.allclose(res_a.dataset.X_test[:, 2], 0.0)
    assert res_a.stats["constant_features"] == 1
    assert res_a.stats["active_features"] == 2
    assert np.isfinite(res_a.dataset.X_train).all()
    assert np.isfinite(res_a.dataset.X_test).all()

    # Active columns on train have mean=0, std=1
    assert np.allclose(res_a.dataset.X_train[:, :2].mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(res_a.dataset.X_train[:, :2].std(axis=0), 1.0, atol=1e-12)


def test_preprocess_rejects_leakage_flag_and_non_finite_values() -> None:
    ds_ok = Dataset(
        name="ok",
        X_train=np.array([[1.0, 2.0], [3.0, 4.0]]),
        y_train=np.array([0, 1]),
        X_test=np.array([[2.0, 3.0]]),
        y_test=np.array([0]),
        num_classes=2,
    )
    with pytest.raises(ValueError, match="fit_on_train_only"):
        preprocess_dataset(ds_ok, fit_on_train_only=False)

    ds_nan = Dataset(
        name="dirty",
        X_train=np.array([[1.0, np.nan], [3.0, 4.0]]),
        y_train=np.array([0, 1]),
        X_test=np.array([[2.0, 3.0]]),
        y_test=np.array([0]),
        num_classes=2,
    )
    with pytest.raises(ValueError, match="NaN or infinite"):
        preprocess_dataset(ds_nan)


def test_save_and_load_processed_dataset_roundtrip(tmp_path: Path) -> None:
    digits = DatasetFactory.load("digits")
    result = preprocess_dataset(digits)
    paths = save_processed_dataset(result, output_dir=tmp_path)

    for artifact in paths.values():
        assert artifact.is_file() and artifact.stat().st_size > 0

    reloaded, scaler = load_processed_dataset("digits", processed_dir=tmp_path)
    assert reloaded.name == "digits"
    assert reloaded.num_classes == 10
    assert reloaded.feature_names == digits.feature_names
    assert reloaded.class_names == digits.class_names
    assert np.array_equal(reloaded.X_train, result.dataset.X_train)
    assert np.array_equal(reloaded.y_train, result.dataset.y_train)
    assert np.array_equal(reloaded.X_test, result.dataset.X_test)
    assert np.array_equal(reloaded.y_test, result.dataset.y_test)
    assert np.allclose(scaler.transform(digits.X_test), reloaded.X_test)


def test_prepare_processed_datasets_digits_and_har(tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    summaries = prepare_processed_datasets(config=cfg, output_dir=tmp_path)

    assert set(summaries.keys()) == {"digits", "har"}

    d_stats = summaries["digits"]
    assert d_stats["train_shape"] == [1437, 64]
    assert d_stats["test_shape"] == [360, 64]
    assert d_stats["constant_features"] == 3
    assert d_stats["active_features"] == 61
    assert d_stats["missing_values_after"]["total"] == 0
    assert d_stats["infinite_values_after"]["total"] == 0
    assert d_stats["train_scaled_max_abs_mean"] < 1e-12
    assert d_stats["train_scaled_active_std_min"] == pytest.approx(1.0, abs=1e-12)
    assert d_stats["train_scaled_active_std_max"] == pytest.approx(1.0, abs=1e-12)
    assert d_stats["roundtrip_verified"] is True

    h_stats = summaries["har"]
    assert h_stats["train_shape"] == [7352, 561]
    assert h_stats["test_shape"] == [2947, 561]
    assert h_stats["constant_features"] == 0
    assert h_stats["active_features"] == 561
    assert h_stats["missing_values_after"]["total"] == 0
    assert h_stats["infinite_values_after"]["total"] == 0
    assert h_stats["train_scaled_max_abs_mean"] < 1e-12
    assert h_stats["train_scaled_active_std_min"] == pytest.approx(1.0, abs=1e-12)
    assert h_stats["train_scaled_active_std_max"] == pytest.approx(1.0, abs=1e-12)
    assert h_stats["roundtrip_verified"] is True

    har_ds, _ = load_processed_dataset("har", processed_dir=tmp_path)
    assert har_ds.train_subjects is not None and har_ds.test_subjects is not None
    assert np.intersect1d(har_ds.train_subjects, har_ds.test_subjects).size == 0
