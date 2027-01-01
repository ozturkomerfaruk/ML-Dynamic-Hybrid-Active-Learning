"""Publication-quality EDA visualization builders (PNG and PDF)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.datasets.base import Dataset


def _apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")


def _save_figure(fig: plt.Figure, output_stem: Path) -> tuple[Path, Path]:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_stem.with_suffix(".png")
    pdf_path = output_stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def plot_class_distribution(
    summary: Mapping[str, Any],
    output_stem: Path,
) -> tuple[Path, Path]:
    """Plot grouped train/test class counts and imbalance ratio annotation."""
    _apply_style()
    dataset_name = str(summary["name"]).upper()
    train_info = summary["class_distribution"]["train"]
    test_info = summary["class_distribution"]["test"]

    labels = [item["class_name"] for item in train_info["per_class"]]
    train_counts = [item["count"] for item in train_info["per_class"]]
    test_counts = [item["count"] for item in test_info["per_class"]]

    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    bars_tr = ax.bar(x - width / 2, train_counts, width, label="Train", color="#2563eb")
    bars_te = ax.bar(x + width / 2, test_counts, width, label="Test", color="#f97316")

    for bars in (bars_tr, bars_te):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{int(height)}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    max_height = max(max(train_counts), max(test_counts))
    ax.set_ylim(0, max_height * 1.24)
    ax.set_xticks(x)
    rotation = 22 if max(len(lbl) for lbl in labels) > 4 else 0
    ax.set_xticklabels(labels, rotation=rotation, ha="right" if rotation else "center")
    ax.set_ylabel("Sample Count")
    ax.set_title(
        f"{dataset_name} Class Distribution "
        f"(Train IR={train_info['imbalance_ratio']:.2f}, "
        f"Test IR={test_info['imbalance_ratio']:.2f})"
    )
    ax.legend(frameon=True, loc="upper right", ncol=2)
    fig.tight_layout()
    return _save_figure(fig, output_stem)


def plot_feature_statistics(
    dataset_name: str,
    feature_stats: pd.DataFrame,
    output_stem: Path,
) -> tuple[Path, Path]:
    """Plot distributions of feature means, standard deviations, and value ranges."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    axes[0].hist(feature_stats["train_mean"], bins=25, color="#2563eb", alpha=0.85)
    axes[0].set_title("Feature Means (Train)")
    axes[0].set_xlabel("Mean")
    axes[0].set_ylabel("Feature Count")

    axes[1].hist(feature_stats["train_std"], bins=25, color="#16a34a", alpha=0.85)
    axes[1].set_title("Feature Std Dev (Train)")
    axes[1].set_xlabel("Standard Deviation")

    value_range = feature_stats["train_max"] - feature_stats["train_min"]
    axes[2].hist(value_range, bins=25, color="#9333ea", alpha=0.85)
    axes[2].set_title("Feature Ranges (Max - Min)")
    axes[2].set_xlabel("Range")

    fig.suptitle(
        f"{dataset_name.upper()} Feature Scale Summary "
        f"({len(feature_stats)} features; "
        f"min={feature_stats['train_min'].min():.2f}, "
        f"max={feature_stats['train_max'].max():.2f})",
        y=1.02,
    )
    fig.tight_layout()
    return _save_figure(fig, output_stem)


def plot_pca_2d(
    dataset: Dataset,
    pca_info: Mapping[str, Any],
    output_stem: Path,
) -> tuple[Path, Path]:
    """Plot 2D PCA projection of standardized training samples for visual inspection."""
    _apply_style()
    proj = pca_info["train_projection"]
    evr = pca_info["explained_variance_ratio"]
    cum_var = pca_info["cumulative_explained_variance"]

    palette = sns.color_palette("tab10", n_colors=dataset.num_classes)
    fig, ax = plt.subplots(figsize=(8.6, 6.0))

    for cls_idx in range(dataset.num_classes):
        mask = dataset.y_train == cls_idx
        label = (
            dataset.class_names[cls_idx]
            if dataset.class_names is not None
            else str(cls_idx)
        )
        ax.scatter(
            proj[mask, 0],
            proj[mask, 1],
            s=14 if dataset.num_train > 3000 else 22,
            alpha=0.58 if dataset.num_train > 3000 else 0.75,
            color=palette[cls_idx],
            label=label,
            edgecolors="none",
        )

    ax.set_xlabel(f"PC1 ({evr[0] * 100:.2f}% variance)")
    ax.set_ylabel(f"PC2 ({evr[1] * 100:.2f}% variance)")
    ax.set_title(
        f"{dataset.name.upper()} 2D PCA Projection (Visualization Only · "
        f"PC1+PC2 = {cum_var * 100:.2f}%)"
    )
    ax.legend(
        title="Class",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        frameon=True,
        markerscale=1.4,
        fontsize=8.5,
    )
    fig.tight_layout()
    return _save_figure(fig, output_stem)


def plot_correlation_analysis(
    dataset_name: str,
    corr_info: Mapping[str, Any],
    output_stem: Path,
) -> tuple[Path, Path]:
    """Plot a top-feature correlation heatmap alongside the pairwise |r| distribution."""
    _apply_style()
    heatmap_df: pd.DataFrame = corr_info["heatmap_matrix"]
    abs_corrs: np.ndarray = corr_info["abs_corr_values"]
    summary = corr_info["summary"]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14.5, 6.0),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )

    if not heatmap_df.empty:
        short_labels = [
            lbl if len(lbl) <= 22 else f"{lbl[:19]}..." for lbl in heatmap_df.columns
        ]
        display_df = heatmap_df.copy()
        display_df.index = short_labels
        display_df.columns = short_labels
        image = axes[0].imshow(
            display_df.to_numpy(dtype=np.float64),
            cmap="coolwarm",
            vmin=-1.0,
            vmax=1.0,
            aspect="equal",
        )
        cbar = fig.colorbar(image, ax=axes[0], shrink=0.78)
        cbar.set_label("Pearson r")
        ticks = np.arange(len(short_labels))
        axes[0].set_xticks(ticks)
        axes[0].set_yticks(ticks)
        axes[0].set_xticklabels(short_labels, rotation=90, fontsize=6.5)
        axes[0].set_yticklabels(short_labels, rotation=0, fontsize=6.5)
        axes[0].grid(False)
        axes[0].set_title(
            f"{dataset_name.upper()} Top-{len(heatmap_df)} Highest-Variance Features"
        )
    else:
        axes[0].text(0.5, 0.5, "Insufficient active features", ha="center", va="center")
        axes[0].set_axis_off()

    if abs_corrs.size > 0:
        axes[1].hist(abs_corrs, bins=40, color="#0284c7", alpha=0.85, edgecolor="white")
        axes[1].axvline(0.80, color="#f59e0b", linestyle="--", linewidth=1.3, label="|r| = 0.80")
        axes[1].axvline(0.90, color="#dc2626", linestyle="--", linewidth=1.3, label="|r| = 0.90")
        axes[1].set_xlabel("Absolute Pairwise Pearson Correlation |r|")
        axes[1].set_ylabel("Feature Pair Count")
        axes[1].set_title(
            f"Pairwise |r| Distribution (n={corr_info['num_pairs']:,} pairs)\n"
            f"|r|≥0.80: {summary['pct_pairs_ge_080']:.2f}% · "
            f"|r|≥0.90: {summary['pct_pairs_ge_090']:.2f}% · "
            f"mean={summary['mean_abs_corr']:.3f}"
        )
        axes[1].legend(frameon=True)
    else:
        axes[1].text(0.5, 0.5, "No feature pairs available", ha="center", va="center")
        axes[1].set_axis_off()

    fig.tight_layout()
    return _save_figure(fig, output_stem)
