"""Exploratory Data Analysis (EDA) module for Digits and UCI HAR datasets."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.datasets import Dataset, DatasetFactory
from src.utils.config import DEFAULT_CONFIG_PATH, load_config
from src.utils.logging_utils import setup_logging_from_config

logger = logging.getLogger(__name__)


def _class_distribution_stats(
    y: np.ndarray,
    num_classes: int,
    class_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    counts = np.bincount(y, minlength=num_classes)
    total = int(y.shape[0])
    proportions = counts / total if total > 0 else np.zeros(num_classes, dtype=np.float64)

    positive_counts = counts[counts > 0]
    min_count = int(counts.min())
    max_count = int(counts.max())
    imbalance_ratio = (
        float(max_count / min_count) if min_count > 0 else float("inf")
    )

    nz_props = proportions[proportions > 0]
    entropy = float(-np.sum(nz_props * np.log(nz_props)))
    normalized_entropy = float(entropy / np.log(num_classes)) if num_classes > 1 else 1.0

    per_class: list[dict[str, Any]] = []
    for cls_idx in range(num_classes):
        label_name = class_names[cls_idx] if class_names is not None else str(cls_idx)
        per_class.append(
            {
                "class_id": cls_idx,
                "class_name": label_name,
                "count": int(counts[cls_idx]),
                "ratio": float(proportions[cls_idx]),
            }
        )

    return {
        "total": total,
        "present_classes": int(positive_counts.size),
        "min_count": min_count,
        "max_count": max_count,
        "imbalance_ratio": imbalance_ratio,
        "normalized_entropy": normalized_entropy,
        "per_class": per_class,
    }


def _finite_column_stats(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if np.isfinite(matrix).all():
        return (
            matrix.min(axis=0),
            matrix.max(axis=0),
            matrix.mean(axis=0),
            matrix.std(axis=0),
        )
    num_features = matrix.shape[1]
    mins = np.full(num_features, np.nan, dtype=np.float64)
    maxs = np.full(num_features, np.nan, dtype=np.float64)
    means = np.full(num_features, np.nan, dtype=np.float64)
    stds = np.full(num_features, np.nan, dtype=np.float64)
    for col in range(num_features):
        vals = matrix[:, col]
        finite_vals = vals[np.isfinite(vals)]
        if finite_vals.size > 0:
            mins[col] = finite_vals.min()
            maxs[col] = finite_vals.max()
            means[col] = finite_vals.mean()
            stds[col] = finite_vals.std()
    return mins, maxs, means, stds


def compute_feature_statistics(dataset: Dataset) -> pd.DataFrame:
    """Compute per-feature min, max, mean, and std for train and combined splits."""
    X_all = np.vstack([dataset.X_train, dataset.X_test])
    feature_names = (
        dataset.feature_names
        if dataset.feature_names is not None
        else tuple(f"feature_{idx}" for idx in range(dataset.num_features))
    )

    train_min, train_max, train_mean, train_std = _finite_column_stats(dataset.X_train)
    all_min, all_max, all_mean, all_std = _finite_column_stats(X_all)

    return pd.DataFrame(
        {
            "feature_index": np.arange(dataset.num_features, dtype=np.int64),
            "feature_name": list(feature_names),
            "train_min": train_min,
            "train_max": train_max,
            "train_mean": train_mean,
            "train_std": train_std,
            "all_min": all_min,
            "all_max": all_max,
            "all_mean": all_mean,
            "all_std": all_std,
            "is_constant_train": train_std == 0.0,
            "is_constant_all": all_std == 0.0,
        }
    )


def compute_correlation_analysis(
    X: np.ndarray,
    feature_names: tuple[str, ...] | None = None,
    top_k_pairs: int = 25,
    heatmap_size: int = 30,
) -> dict[str, Any]:
    """Analyze pairwise Pearson correlations across non-constant features."""
    num_features = int(X.shape[1])
    names = (
        feature_names
        if feature_names is not None
        else tuple(f"feature_{idx}" for idx in range(num_features))
    )

    stds = X.std(axis=0)
    active_mask = stds > 0.0
    active_indices = np.flatnonzero(active_mask)
    active_names = [names[i] for i in active_indices]

    if active_indices.size < 2:
        return {
            "num_active_features": int(active_indices.size),
            "num_constant_features": int(num_features - active_indices.size),
            "num_pairs": 0,
            "abs_corr_values": np.array([], dtype=np.float64),
            "summary": {
                "mean_abs_corr": 0.0,
                "median_abs_corr": 0.0,
                "max_abs_corr": 0.0,
                "pairs_ge_080": 0,
                "pairs_ge_090": 0,
                "pairs_ge_095": 0,
                "pairs_ge_099": 0,
                "pct_pairs_ge_080": 0.0,
                "pct_pairs_ge_090": 0.0,
                "pct_pairs_ge_095": 0.0,
            },
            "top_pairs": pd.DataFrame(
                columns=["feature_a", "feature_b", "correlation", "abs_correlation"]
            ),
            "heatmap_matrix": pd.DataFrame(),
        }

    corr_matrix = np.corrcoef(X[:, active_indices], rowvar=False)
    corr_matrix = np.clip(corr_matrix, -1.0, 1.0)

    tri_row, tri_col = np.triu_indices(active_indices.size, k=1)
    pair_corrs = corr_matrix[tri_row, tri_col]
    abs_corrs = np.abs(pair_corrs)
    num_pairs = int(abs_corrs.size)

    pairs_ge_080 = int(np.sum(abs_corrs >= 0.80))
    pairs_ge_090 = int(np.sum(abs_corrs >= 0.90))
    pairs_ge_095 = int(np.sum(abs_corrs >= 0.95))
    pairs_ge_099 = int(np.sum(abs_corrs >= 0.99))

    order = np.argsort(abs_corrs)[::-1][:top_k_pairs]
    top_rows = [
        {
            "feature_a": active_names[int(tri_row[idx])],
            "feature_b": active_names[int(tri_col[idx])],
            "correlation": float(pair_corrs[idx]),
            "abs_correlation": float(abs_corrs[idx]),
        }
        for idx in order
    ]
    top_pairs_df = pd.DataFrame(top_rows)

    # Select top-variance active features so the heatmap displays rich block structure
    active_stds = stds[active_indices]
    k_heat = min(heatmap_size, active_indices.size)
    selected_pos = np.argsort(active_stds)[::-1][:k_heat]
    selected_labels = [active_names[int(pos)] for pos in selected_pos]
    heatmap_df = pd.DataFrame(
        corr_matrix[np.ix_(selected_pos, selected_pos)],
        index=selected_labels,
        columns=selected_labels,
    )

    return {
        "num_active_features": int(active_indices.size),
        "num_constant_features": int(num_features - active_indices.size),
        "num_pairs": num_pairs,
        "abs_corr_values": abs_corrs,
        "summary": {
            "mean_abs_corr": float(abs_corrs.mean()),
            "median_abs_corr": float(np.median(abs_corrs)),
            "max_abs_corr": float(abs_corrs.max()),
            "pairs_ge_080": pairs_ge_080,
            "pairs_ge_090": pairs_ge_090,
            "pairs_ge_095": pairs_ge_095,
            "pairs_ge_099": pairs_ge_099,
            "pct_pairs_ge_080": float(100.0 * pairs_ge_080 / num_pairs),
            "pct_pairs_ge_090": float(100.0 * pairs_ge_090 / num_pairs),
            "pct_pairs_ge_095": float(100.0 * pairs_ge_095 / num_pairs),
        },
        "top_pairs": top_pairs_df,
        "heatmap_matrix": heatmap_df,
    }


def compute_pca_2d(dataset: Dataset, seed: int = 42) -> dict[str, Any]:
    """Fit StandardScaler + 2D PCA on X_train solely for visualization analysis."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(dataset.X_train)
    X_test_scaled = scaler.transform(dataset.X_test)

    pca = PCA(n_components=2, random_state=seed)
    train_proj = pca.fit_transform(X_train_scaled)
    test_proj = pca.transform(X_test_scaled)
    ratios = pca.explained_variance_ratio_

    return {
        "train_projection": train_proj,
        "test_projection": test_proj,
        "explained_variance_ratio": [float(ratios[0]), float(ratios[1])],
        "cumulative_explained_variance": float(ratios.sum()),
    }


def analyze_dataset(dataset: Dataset, seed: int = 42) -> dict[str, Any]:
    """Run complete EDA diagnostics on a single ``Dataset`` without modifying it."""
    X_all = np.vstack([dataset.X_train, dataset.X_test])
    y_all = np.concatenate([dataset.y_train, dataset.y_test])

    nan_train = int(np.isnan(dataset.X_train).sum())
    nan_test = int(np.isnan(dataset.X_test).sum())
    inf_train = int(np.isinf(dataset.X_train).sum())
    inf_test = int(np.isinf(dataset.X_test).sum())

    feature_stats_df = compute_feature_statistics(dataset)
    has_non_finite = (nan_train + nan_test + inf_train + inf_test) > 0
    if has_non_finite:
        pca_info: dict[str, Any] = {
            "train_projection": np.empty((0, 2), dtype=np.float64),
            "test_projection": np.empty((0, 2), dtype=np.float64),
            "explained_variance_ratio": [],
            "cumulative_explained_variance": 0.0,
        }
        corr_info: dict[str, Any] = {
            "num_active_features": 0,
            "num_constant_features": dataset.num_features,
            "num_pairs": 0,
            "abs_corr_values": np.array([], dtype=np.float64),
            "summary": {
                "mean_abs_corr": 0.0,
                "median_abs_corr": 0.0,
                "max_abs_corr": 0.0,
                "pairs_ge_080": 0,
                "pairs_ge_090": 0,
                "pairs_ge_095": 0,
                "pairs_ge_099": 0,
                "pct_pairs_ge_080": 0.0,
                "pct_pairs_ge_090": 0.0,
                "pct_pairs_ge_095": 0.0,
            },
            "top_pairs": pd.DataFrame(
                columns=["feature_a", "feature_b", "correlation", "abs_correlation"]
            ),
            "heatmap_matrix": pd.DataFrame(),
        }
    else:
        pca_info = compute_pca_2d(dataset, seed=seed)
        corr_info = compute_correlation_analysis(
            dataset.X_train,
            feature_names=dataset.feature_names,
        )

    summary: dict[str, Any] = {
        "name": dataset.name,
        "total_samples": dataset.total_samples,
        "train_samples": dataset.num_train,
        "test_samples": dataset.num_test,
        "num_features": dataset.num_features,
        "num_classes": dataset.num_classes,
        "missing_values": {
            "train": nan_train,
            "test": nan_test,
            "total": nan_train + nan_test,
        },
        "infinite_values": {
            "train": inf_train,
            "test": inf_test,
            "total": inf_train + inf_test,
        },
        "feature_value_summary": {
            "train_global_min": float(feature_stats_df["train_min"].min()),
            "train_global_max": float(feature_stats_df["train_max"].max()),
            "all_global_min": float(feature_stats_df["all_min"].min()),
            "all_global_max": float(feature_stats_df["all_max"].max()),
            "train_feature_mean_min": float(feature_stats_df["train_mean"].min()),
            "train_feature_mean_max": float(feature_stats_df["train_mean"].max()),
            "train_feature_mean_avg": float(feature_stats_df["train_mean"].mean()),
            "train_feature_std_min": float(feature_stats_df["train_std"].min()),
            "train_feature_std_max": float(feature_stats_df["train_std"].max()),
            "train_feature_std_avg": float(feature_stats_df["train_std"].mean()),
            "constant_features_train": int(feature_stats_df["is_constant_train"].sum()),
            "constant_features_all": int(feature_stats_df["is_constant_all"].sum()),
        },
        "class_distribution": {
            "train": _class_distribution_stats(
                dataset.y_train, dataset.num_classes, dataset.class_names
            ),
            "test": _class_distribution_stats(
                dataset.y_test, dataset.num_classes, dataset.class_names
            ),
            "all": _class_distribution_stats(
                y_all, dataset.num_classes, dataset.class_names
            ),
        },
        "correlation_summary": {
            "num_active_features": corr_info["num_active_features"],
            "num_constant_features": corr_info["num_constant_features"],
            "num_pairs": corr_info["num_pairs"],
            **corr_info["summary"],
        },
        "pca_2d_visualization": {
            "explained_variance_ratio": pca_info["explained_variance_ratio"],
            "cumulative_explained_variance": pca_info["cumulative_explained_variance"],
            "visualization_only": True,
        },
    }

    if dataset.train_subjects is not None and dataset.test_subjects is not None:
        summary["subjects"] = {
            "train_unique": int(np.unique(dataset.train_subjects).size),
            "test_unique": int(np.unique(dataset.test_subjects).size),
            "overlap_count": int(
                np.intersect1d(dataset.train_subjects, dataset.test_subjects).size
            ),
        }

    return {
        "summary": summary,
        "feature_stats": feature_stats_df,
        "pca": pca_info,
        "correlation": corr_info,
    }


def run_eda(
    config: Mapping[str, Any] | None = None,
    datasets_to_run: tuple[str, ...] | None = None,
    output_dir: str | Path | None = None,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Run full Phase 3 EDA across datasets and save JSON, CSV, and figure artifacts."""
    from src.visualization.eda_plots import (
        plot_class_distribution,
        plot_correlation_analysis,
        plot_feature_statistics,
        plot_pca_2d,
    )

    cfg = dict(config) if config is not None else load_config(DEFAULT_CONFIG_PATH)
    seed = int(cfg["project"]["seed"])
    dataset_names = (
        datasets_to_run
        if datasets_to_run is not None
        else DatasetFactory.available_datasets()
    )

    if output_dir is not None:
        out_dir = Path(output_dir)
    else:
        rel_eda = Path(cfg["paths"]["results_eda"])
        out_dir = (Path(root) / rel_eda) if (root is not None and not rel_eda.is_absolute()) else rel_eda
    out_dir.mkdir(parents=True, exist_ok=True)

    full_summary: dict[str, Any] = {}
    generated_files: list[str] = []

    for name in dataset_names:
        logger.info("Running EDA for dataset '%s'", name)
        dataset = DatasetFactory.load(name, config=cfg, root=root)
        result = analyze_dataset(dataset, seed=seed)
        full_summary[name] = result["summary"]

        # Persist feature statistics table
        stats_csv = out_dir / f"{name}_feature_stats.csv"
        result["feature_stats"].to_csv(stats_csv, index=False)
        generated_files.append(str(stats_csv))

        # Persist top correlated pairs table
        top_corr_csv = out_dir / f"{name}_top_correlations.csv"
        result["correlation"]["top_pairs"].to_csv(top_corr_csv, index=False)
        generated_files.append(str(top_corr_csv))

        # Visualizations
        generated_files.extend(
            str(p)
            for p in plot_class_distribution(
                result["summary"],
                out_dir / f"{name}_class_distribution",
            )
        )
        generated_files.extend(
            str(p)
            for p in plot_feature_statistics(
                dataset.name,
                result["feature_stats"],
                out_dir / f"{name}_feature_distributions",
            )
        )
        generated_files.extend(
            str(p)
            for p in plot_pca_2d(
                dataset,
                result["pca"],
                out_dir / f"{name}_pca_2d",
            )
        )
        generated_files.extend(
            str(p)
            for p in plot_correlation_analysis(
                dataset.name,
                result["correlation"],
                out_dir / f"{name}_correlation_analysis",
            )
        )

    summary_path = out_dir / "eda_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(full_summary, handle, indent=2, ensure_ascii=False)
    generated_files.append(str(summary_path))

    logger.info("EDA completed. Summary saved to %s", summary_path)
    return {
        "summary": full_summary,
        "summary_path": summary_path,
        "generated_files": generated_files,
    }


if __name__ == "__main__":
    cfg = load_config(DEFAULT_CONFIG_PATH)
    setup_logging_from_config(cfg, name="src.analysis.eda")
    output = run_eda(config=cfg)
    print(json.dumps(output["summary"], indent=2, ensure_ascii=False))
