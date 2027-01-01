"""Leak-free feature preprocessing, StandardScaler fitting, and persistence."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from src.datasets import Dataset, DatasetFactory
from src.utils.config import DEFAULT_CONFIG_PATH, load_config
from src.utils.logging_utils import setup_logging_from_config

logger = logging.getLogger(__name__)


@dataclass
class PreprocessedResult:
    """Container holding a preprocessed Dataset, its fitted scaler, and diagnostics."""

    dataset: Dataset
    scaler: StandardScaler
    stats: dict[str, Any]


def preprocess_dataset(
    dataset: Dataset,
    fit_on_train_only: bool = True,
) -> PreprocessedResult:
    """Convert dtypes, fit StandardScaler strictly on X_train, and transform train/test."""
    if not fit_on_train_only:
        raise ValueError(
            "fit_on_train_only must be True to prevent test-set data leakage."
        )

    X_train_raw = np.ascontiguousarray(np.asarray(dataset.X_train, dtype=np.float64))
    X_test_raw = np.ascontiguousarray(np.asarray(dataset.X_test, dtype=np.float64))
    y_train = np.ascontiguousarray(np.asarray(dataset.y_train, dtype=np.int64))
    y_test = np.ascontiguousarray(np.asarray(dataset.y_test, dtype=np.int64))

    if not np.isfinite(X_train_raw).all() or not np.isfinite(X_test_raw).all():
        raise ValueError(
            f"Dataset '{dataset.name}' contains NaN or infinite values before scaling."
        )

    scaler = StandardScaler()
    X_train_scaled = np.ascontiguousarray(
        scaler.fit_transform(X_train_raw), dtype=np.float64
    )
    X_test_scaled = np.ascontiguousarray(
        scaler.transform(X_test_raw), dtype=np.float64
    )

    # Verify shape preservation and absence of NaN / Inf values after scaling
    if X_train_scaled.shape != X_train_raw.shape:
        raise RuntimeError(
            f"Scaled X_train shape mismatch: {X_train_scaled.shape} vs {X_train_raw.shape}"
        )
    if X_test_scaled.shape != X_test_raw.shape:
        raise RuntimeError(
            f"Scaled X_test shape mismatch: {X_test_scaled.shape} vs {X_test_raw.shape}"
        )

    nan_train = int(np.isnan(X_train_scaled).sum())
    nan_test = int(np.isnan(X_test_scaled).sum())
    inf_train = int(np.isinf(X_train_scaled).sum())
    inf_test = int(np.isinf(X_test_scaled).sum())
    if nan_train or nan_test or inf_train or inf_test:
        raise RuntimeError(
            f"Non-finite values introduced during scaling for '{dataset.name}': "
            f"nan=({nan_train}, {nan_test}), inf=({inf_train}, {inf_test})."
        )

    processed = Dataset(
        name=dataset.name,
        X_train=X_train_scaled,
        y_train=y_train,
        X_test=X_test_scaled,
        y_test=y_test,
        num_classes=dataset.num_classes,
        feature_names=dataset.feature_names,
        class_names=dataset.class_names,
        train_subjects=(
            dataset.train_subjects.copy() if dataset.train_subjects is not None else None
        ),
        test_subjects=(
            dataset.test_subjects.copy() if dataset.test_subjects is not None else None
        ),
    )

    raw_train_stds = X_train_raw.std(axis=0)
    active_mask = raw_train_stds > 0.0
    constant_count = int(np.sum(~active_mask))
    active_count = int(np.sum(active_mask))

    scaled_train_means = X_train_scaled.mean(axis=0)
    scaled_train_stds = X_train_scaled.std(axis=0)
    scaled_test_means = X_test_scaled.mean(axis=0)
    scaled_test_stds = X_test_scaled.std(axis=0)

    active_train_std_min = (
        float(scaled_train_stds[active_mask].min()) if active_count > 0 else 0.0
    )
    active_train_std_max = (
        float(scaled_train_stds[active_mask].max()) if active_count > 0 else 0.0
    )

    stats: dict[str, Any] = {
        "name": processed.name,
        "scaler": "StandardScaler",
        "fit_on_train_only": True,
        "train_shape": list(processed.X_train.shape),
        "test_shape": list(processed.X_test.shape),
        "feature_dtype": str(processed.X_train.dtype),
        "label_dtype": str(processed.y_train.dtype),
        "num_classes": processed.num_classes,
        "active_features": active_count,
        "constant_features": constant_count,
        "missing_values_after": {"train": nan_train, "test": nan_test, "total": 0},
        "infinite_values_after": {"train": inf_train, "test": inf_test, "total": 0},
        "train_scaled_max_abs_mean": float(np.abs(scaled_train_means).max()),
        "train_scaled_active_std_min": active_train_std_min,
        "train_scaled_active_std_max": active_train_std_max,
        "train_scaled_min": float(processed.X_train.min()),
        "train_scaled_max": float(processed.X_train.max()),
        "test_scaled_mean_abs_avg": float(np.abs(scaled_test_means).mean()),
        "test_scaled_std_avg": float(scaled_test_stds.mean()),
        "test_scaled_min": float(processed.X_test.min()),
        "test_scaled_max": float(processed.X_test.max()),
    }

    return PreprocessedResult(dataset=processed, scaler=scaler, stats=stats)


def save_processed_dataset(
    result: PreprocessedResult,
    output_dir: str | Path = Path("data/processed"),
) -> dict[str, Path]:
    """Persist processed arrays, fitted StandardScaler, and metadata summary."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = result.dataset

    npz_path = out_dir / f"{ds.name}_processed.npz"
    scaler_path = out_dir / f"{ds.name}_scaler.joblib"
    meta_path = out_dir / f"{ds.name}_metadata.json"

    arrays: dict[str, np.ndarray] = {
        "X_train": ds.X_train,
        "y_train": ds.y_train,
        "X_test": ds.X_test,
        "y_test": ds.y_test,
    }
    if ds.train_subjects is not None:
        arrays["train_subjects"] = ds.train_subjects
    if ds.test_subjects is not None:
        arrays["test_subjects"] = ds.test_subjects

    np.savez(npz_path, **arrays)
    joblib.dump(result.scaler, scaler_path)

    metadata = {
        "name": ds.name,
        "num_classes": ds.num_classes,
        "feature_names": list(ds.feature_names) if ds.feature_names is not None else None,
        "class_names": list(ds.class_names) if ds.class_names is not None else None,
        "has_subjects": ds.train_subjects is not None and ds.test_subjects is not None,
        "stats": result.stats,
    }
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)

    return {
        "arrays": npz_path,
        "scaler": scaler_path,
        "metadata": meta_path,
    }


def load_processed_dataset(
    name: str,
    processed_dir: str | Path = Path("data/processed"),
) -> tuple[Dataset, StandardScaler]:
    """Reload a previously saved preprocessed ``Dataset`` and its ``StandardScaler``."""
    base_dir = Path(processed_dir)
    normalized = name.strip().lower()
    npz_path = base_dir / f"{normalized}_processed.npz"
    scaler_path = base_dir / f"{normalized}_scaler.joblib"
    meta_path = base_dir / f"{normalized}_metadata.json"

    for path in (npz_path, scaler_path, meta_path):
        if not path.is_file():
            raise FileNotFoundError(f"Processed dataset artifact not found: {path}")

    with meta_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    with np.load(npz_path, allow_pickle=False) as archive:
        X_train = np.ascontiguousarray(archive["X_train"], dtype=np.float64)
        y_train = np.ascontiguousarray(archive["y_train"], dtype=np.int64)
        X_test = np.ascontiguousarray(archive["X_test"], dtype=np.float64)
        y_test = np.ascontiguousarray(archive["y_test"], dtype=np.int64)
        train_subjects = (
            np.ascontiguousarray(archive["train_subjects"])
            if "train_subjects" in archive.files
            else None
        )
        test_subjects = (
            np.ascontiguousarray(archive["test_subjects"])
            if "test_subjects" in archive.files
            else None
        )

    scaler = joblib.load(scaler_path)
    if not isinstance(scaler, StandardScaler):
        raise TypeError(f"Expected StandardScaler in {scaler_path}, got {type(scaler)!r}.")

    dataset = Dataset(
        name=str(metadata["name"]),
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        num_classes=int(metadata["num_classes"]),
        feature_names=(
            tuple(metadata["feature_names"])
            if metadata.get("feature_names") is not None
            else None
        ),
        class_names=(
            tuple(metadata["class_names"])
            if metadata.get("class_names") is not None
            else None
        ),
        train_subjects=train_subjects,
        test_subjects=test_subjects,
    )
    return dataset, scaler


def prepare_processed_datasets(
    config: Mapping[str, Any] | None = None,
    datasets_to_run: tuple[str, ...] | None = None,
    output_dir: str | Path | None = None,
    root: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Preprocess, save, and roundtrip-verify all configured datasets."""
    cfg = dict(config) if config is not None else load_config(DEFAULT_CONFIG_PATH)
    prep_cfg = cfg.get("preprocessing", {})
    fit_on_train_only = bool(prep_cfg.get("fit_on_train_only", True))
    dataset_names = (
        datasets_to_run
        if datasets_to_run is not None
        else DatasetFactory.available_datasets()
    )

    if output_dir is not None:
        out_dir = Path(output_dir)
    else:
        rel_dir = Path(cfg["paths"]["data_processed"])
        out_dir = (
            (Path(root) / rel_dir)
            if (root is not None and not rel_dir.is_absolute())
            else rel_dir
        )

    summaries: dict[str, dict[str, Any]] = {}
    for name in dataset_names:
        logger.info("Preprocessing dataset '%s' (StandardScaler, train-only fit)", name)
        raw_ds = DatasetFactory.load(name, config=cfg, root=root)
        result = preprocess_dataset(raw_ds, fit_on_train_only=fit_on_train_only)
        saved_paths = save_processed_dataset(result, output_dir=out_dir)

        reloaded_ds, reloaded_scaler = load_processed_dataset(name, processed_dir=out_dir)
        if not (
            np.array_equal(reloaded_ds.X_train, result.dataset.X_train)
            and np.array_equal(reloaded_ds.y_train, result.dataset.y_train)
            and np.array_equal(reloaded_ds.X_test, result.dataset.X_test)
            and np.array_equal(reloaded_ds.y_test, result.dataset.y_test)
            and np.array_equal(reloaded_scaler.mean_, result.scaler.mean_)
            and np.array_equal(reloaded_scaler.scale_, result.scaler.scale_)
        ):
            raise RuntimeError(f"Roundtrip verification failed for '{name}'.")

        summaries[name] = {
            **result.stats,
            "artifacts": {key: str(path) for key, path in saved_paths.items()},
            "roundtrip_verified": True,
        }
        logger.info(
            "Saved and verified processed '%s': train=%s, test=%s, constant=%d",
            name,
            result.stats["train_shape"],
            result.stats["test_shape"],
            result.stats["constant_features"],
        )

    return summaries


if __name__ == "__main__":
    cfg = load_config(DEFAULT_CONFIG_PATH)
    setup_logging_from_config(cfg, name="src.preprocessing.preprocessor")
    summary = prepare_processed_datasets(config=cfg)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
