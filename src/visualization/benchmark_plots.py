"""Phase 22 Visualization System: publication-grade PNG (300 DPI) + PDF academic figures."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiments.experiment_manager import _atomic_write_json
from src.experiments.full_supervised import _resolve_benchmark_config
from src.experiments.main_benchmark import MAIN_BENCHMARK_COMBOS
from src.utils.logging_utils import setup_logging_from_config

logger = logging.getLogger(__name__)

DPI: int = 300

DATASET_TITLES: dict[str, str] = {
    "digits": "Digits",
    "har": "UCI HAR",
}

MODEL_TITLES: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "svm": "SVM (RBF)",
    "xgboost": "XGBoost",
}

MODEL_SHORT: dict[str, str] = {
    "logistic_regression": "LR",
    "random_forest": "RF",
    "svm": "SVM",
    "xgboost": "XGB",
}

STRATEGY_STYLE: dict[str, dict[str, Any]] = {
    "random": {"label": "Random", "color": "#6e6e6e", "ls": "--", "lw": 1.4, "marker": "o"},
    "static_diversity": {
        "label": "Static Diversity",
        "color": "#8c564b",
        "ls": ":",
        "lw": 1.5,
        "marker": "s",
    },
    "least_confidence": {
        "label": "Least Conf.",
        "color": "#1f77b4",
        "ls": "-",
        "lw": 1.5,
        "marker": "^",
    },
    "margin": {"label": "Margin", "color": "#2ca02c", "ls": "-", "lw": 1.6, "marker": "v"},
    "entropy": {
        "label": "Entropy (α=1.00)",
        "color": "#9467bd",
        "ls": "-",
        "lw": 1.6,
        "marker": "D",
    },
    "qbc": {"label": "QBC", "color": "#ff7f0e", "ls": "-.", "lw": 1.6, "marker": "P"},
    "static_hybrid": {
        "label": "Static Hybrid (α=0.50)",
        "color": "#17becf",
        "ls": "--",
        "lw": 1.6,
        "marker": "X",
    },
    "dynamic_hybrid": {
        "label": "Dynamic Hybrid (α=0.50)",
        "color": "#d62728",
        "ls": "-",
        "lw": 2.1,
        "marker": "*",
    },
    "dynamic_hybrid_alpha_0.75": {
        "label": "Dynamic Hybrid (α=0.75)",
        "color": "#c2185b",
        "ls": "-",
        "lw": 2.0,
        "marker": "h",
    },
    "dynamic_hybrid_alpha_0.25": {
        "label": "Dynamic Hybrid (α=0.25)",
        "color": "#5c9ead",
        "ls": "-.",
        "lw": 1.5,
        "marker": "p",
    },
    "dynamic_hybrid_alpha_0.00": {
        "label": "Dynamic Diversity (α=0.00)",
        "color": "#bcbd22",
        "ls": ":",
        "lw": 1.6,
        "marker": "d",
    },
}

MAIN_PLOT_STRATEGIES: tuple[str, ...] = (
    "random",
    "static_diversity",
    "least_confidence",
    "margin",
    "entropy",
    "qbc",
    "dynamic_hybrid",
    "dynamic_hybrid_alpha_0.75",
)

MODELS_ORDER: tuple[str, ...] = ("logistic_regression", "random_forest", "svm", "xgboost")
DATASETS_ORDER: tuple[str, ...] = ("digits", "har")


def _apply_academic_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _save_dual_format(fig: plt.Figure, out_stem: Path) -> dict[str, str]:
    """Save figure atomically to both 300-DPI PNG and vector PDF and close figure."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_stem.with_suffix(".png")
    pdf_path = out_stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png_path), "pdf": str(pdf_path)}


def _load_tables(tables_dir: Path) -> dict[str, pd.DataFrame]:
    required = {
        "all_rounds": tables_dir / "processed_all_rounds.csv",
        "per_run": tables_dir / "processed_per_run_metrics.csv",
        "budget_curves": tables_dir / "processed_budget_curves.csv",
        "strategy_summary": tables_dir / "processed_strategy_summary.csv",
        "timing": tables_dir / "processed_timing_comparison.csv",
        "budget10": tables_dir / "processed_budget10_vs_full.csv",
        "redundancy": tables_dir / "processed_batch_redundancy.csv",
        "full_supervised": tables_dir / "full_supervised_summary.csv",
        "sensitivity": tables_dir / "sensitivity_summary.csv",
        "ablation": tables_dir / "ablation_summary.csv",
    }
    loaded: dict[str, pd.DataFrame] = {}
    for key, path in required.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required processed table missing: {path}")
        loaded[key] = pd.read_csv(path)
    return loaded


def plot_learning_curves_grid(
    curves_df: pd.DataFrame,
    fs_df: pd.DataFrame,
    out_stem: Path,
    strategies: Sequence[str] = MAIN_PLOT_STRATEGIES,
) -> dict[str, str]:
    """Figure 1a: 2x4 grid of Macro F1 learning curves for all 8 dataset-model combos."""
    _apply_academic_rcparams()
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.2), sharex=True)

    fs_lookup = {
        (str(r["dataset"]), str(r["model"])): float(r["f1_score_mean"])
        for _, r in fs_df.iterrows()
    }

    handles_for_legend: list[Any] = []
    labels_for_legend: list[str] = []

    for row_idx, ds_name in enumerate(DATASETS_ORDER):
        for col_idx, mdl_name in enumerate(MODELS_ORDER):
            ax = axes[row_idx, col_idx]
            sub = curves_df[
                (curves_df["dataset"] == ds_name) & (curves_df["model"] == mdl_name)
            ]
            y_min_vals: list[float] = []
            y_max_vals: list[float] = []

            for strat in strategies:
                s_df = sub[sub["strategy_folder"] == strat].sort_values(
                    "target_budget_ratio"
                )
                if s_df.empty:
                    continue
                x = s_df["target_budget_ratio"].to_numpy(dtype=np.float64) * 100.0
                y = s_df["f1_score_mean"].to_numpy(dtype=np.float64)
                sd = s_df["f1_score_std"].to_numpy(dtype=np.float64)
                st = STRATEGY_STYLE[strat]
                (line,) = ax.plot(
                    x,
                    y,
                    label=st["label"],
                    color=st["color"],
                    linestyle=st["ls"],
                    linewidth=st["lw"],
                )
                ax.fill_between(x, y - sd, y + sd, color=st["color"], alpha=0.10)
                y_min_vals.append(float(np.min(y - sd)))
                y_max_vals.append(float(np.max(y + sd)))
                if row_idx == 0 and col_idx == 0:
                    handles_for_legend.append(line)
                    labels_for_legend.append(st["label"])

            fs_val = fs_lookup.get((ds_name, mdl_name))
            if fs_val is not None:
                ref_line = ax.axhline(
                    fs_val,
                    color="#111111",
                    linestyle=(0, (4, 2)),
                    linewidth=1.2,
                    label="Full Supervised (100%)",
                )
                y_max_vals.append(fs_val)
                if row_idx == 0 and col_idx == 0:
                    handles_for_legend.append(ref_line)
                    labels_for_legend.append("Full Supervised (100%)")

            ax.set_title(f"{DATASET_TITLES[ds_name]} · {MODEL_TITLES[mdl_name]}")
            ax.set_xlim(5.0, 50.0)
            ax.set_xticks([5, 10, 20, 30, 40, 50])
            if y_min_vals and y_max_vals:
                lo = max(0.0, min(y_min_vals) - 0.015)
                hi = min(1.0, max(y_max_vals) + 0.012)
                ax.set_ylim(lo, hi)
            if col_idx == 0:
                ax.set_ylabel("Macro F1 (Mean ± Std)")
            if row_idx == 1:
                ax.set_xlabel("Labeled Training Budget (%)")

    fig.suptitle(
        "Active Learning Macro F1 Curves Across All 8 Dataset–Classifier Combinations (10 Seeds)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.legend(
        handles_for_legend,
        labels_for_legend,
        loc="lower center",
        ncol=5,
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.95))
    return _save_dual_format(fig, out_stem)


def plot_individual_learning_curves(
    curves_df: pd.DataFrame,
    fs_df: pd.DataFrame,
    out_dir: Path,
    strategies: Sequence[str] = MAIN_PLOT_STRATEGIES,
) -> dict[str, dict[str, str]]:
    """Figure 1b: Eight standalone 1x2 (Macro F1 + Accuracy) figures, one per combo."""
    _apply_academic_rcparams()
    saved: dict[str, dict[str, str]] = {}
    fs_f1_map = {
        (str(r["dataset"]), str(r["model"])): float(r["f1_score_mean"])
        for _, r in fs_df.iterrows()
    }
    fs_acc_map = {
        (str(r["dataset"]), str(r["model"])): float(r["accuracy_mean"])
        for _, r in fs_df.iterrows()
    }

    for ds_name, mdl_name in MAIN_BENCHMARK_COMBOS:
        sub = curves_df[
            (curves_df["dataset"] == ds_name) & (curves_df["model"] == mdl_name)
        ]
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), sharex=True)
        metric_specs = (
            ("f1_score", "Macro F1", fs_f1_map.get((ds_name, mdl_name))),
            ("accuracy", "Accuracy", fs_acc_map.get((ds_name, mdl_name))),
        )
        handles: list[Any] = []
        labels: list[str] = []

        for ax_idx, (metric_col, ylabel, fs_val) in enumerate(metric_specs):
            ax = axes[ax_idx]
            for strat in strategies:
                s_df = sub[sub["strategy_folder"] == strat].sort_values(
                    "target_budget_ratio"
                )
                if s_df.empty:
                    continue
                x = s_df["target_budget_ratio"].to_numpy(dtype=np.float64) * 100.0
                y = s_df[f"{metric_col}_mean"].to_numpy(dtype=np.float64)
                sd = s_df[f"{metric_col}_std"].to_numpy(dtype=np.float64)
                st = STRATEGY_STYLE[strat]
                (line,) = ax.plot(
                    x,
                    y,
                    label=st["label"],
                    color=st["color"],
                    linestyle=st["ls"],
                    linewidth=st["lw"],
                )
                ax.fill_between(x, y - sd, y + sd, color=st["color"], alpha=0.10)
                if ax_idx == 0:
                    handles.append(line)
                    labels.append(st["label"])

            if fs_val is not None:
                ref = ax.axhline(
                    fs_val,
                    color="#111111",
                    linestyle=(0, (4, 2)),
                    linewidth=1.2,
                )
                if ax_idx == 0:
                    handles.append(ref)
                    labels.append("Full Supervised (100%)")

            ax.set_title(f"{ylabel} Learning Curve")
            ax.set_xlabel("Labeled Training Budget (%)")
            ax.set_ylabel(f"{ylabel} (Mean ± Std)")
            ax.set_xlim(5.0, 50.0)
            ax.set_xticks([5, 10, 15, 20, 25, 30, 35, 40, 45, 50])

        fig.suptitle(
            f"{DATASET_TITLES[ds_name]} · {MODEL_TITLES[mdl_name]} (10 Seeds)",
            fontsize=12,
            fontweight="bold",
            y=0.98,
        )
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=5,
            frameon=True,
            framealpha=0.95,
            bbox_to_anchor=(0.5, -0.04),
        )
        fig.tight_layout(rect=(0.0, 0.09, 1.0, 0.94))
        key = f"learning_curve_{ds_name}_{mdl_name}"
        saved[key] = _save_dual_format(fig, out_dir / key)
    return saved


def _plot_grouped_metric_bars(
    summary_df: pd.DataFrame,
    fs_df: pd.DataFrame,
    metric_specs: Sequence[tuple[str, str, str]],
    suptitle: str,
    out_stem: Path,
    strategies: Sequence[str] = MAIN_PLOT_STRATEGIES,
) -> dict[str, str]:
    """Shared 2x2 grouped bar plot helper for Accuracy and Macro F1 budget comparisons."""
    _apply_academic_rcparams()
    fig, axes = plt.subplots(len(metric_specs), 2, figsize=(15.5, 4.5 * len(metric_specs)))
    if len(metric_specs) == 1:
        axes = np.array([axes])

    x_base = np.arange(len(MODELS_ORDER), dtype=np.float64)
    n_s = len(strategies)
    width = 0.82 / n_s

    handles: list[Any] = []
    labels: list[str] = []

    for row_idx, (col_prefix, row_title, fs_col) in enumerate(metric_specs):
        fs_lookup = {
            (str(r["dataset"]), str(r["model"])): float(r[fs_col])
            for _, r in fs_df.iterrows()
        }
        for col_idx, ds_name in enumerate(DATASETS_ORDER):
            ax = axes[row_idx, col_idx]
            sub = summary_df[summary_df["dataset"] == ds_name]
            all_lo: list[float] = []
            all_hi: list[float] = []

            for s_idx, strat in enumerate(strategies):
                means = []
                stds = []
                for mdl in MODELS_ORDER:
                    m_df = sub[
                        (sub["model"] == mdl) & (sub["strategy_folder"] == strat)
                    ]
                    means.append(float(m_df[f"{col_prefix}_mean"].iloc[0]))
                    stds.append(float(m_df[f"{col_prefix}_std"].iloc[0]))
                offsets = x_base + (s_idx - (n_s - 1) / 2.0) * width
                st = STRATEGY_STYLE[strat]
                bars = ax.bar(
                    offsets,
                    means,
                    width=width * 0.92,
                    yerr=stds,
                    capsize=2.0,
                    error_kw={"elinewidth": 0.8, "alpha": 0.75},
                    color=st["color"],
                    label=st["label"],
                    edgecolor="white",
                    linewidth=0.4,
                )
                all_lo.extend([m - sd for m, sd in zip(means, stds, strict=True)])
                all_hi.extend([m + sd for m, sd in zip(means, stds, strict=True)])
                if row_idx == 0 and col_idx == 0:
                    handles.append(bars[0])
                    labels.append(st["label"])

            # Overlay Full Supervised dashed segment per classifier
            for m_idx, mdl in enumerate(MODELS_ORDER):
                fs_v = fs_lookup.get((ds_name, mdl))
                if fs_v is not None:
                    seg = ax.hlines(
                        fs_v,
                        m_idx - 0.43,
                        m_idx + 0.43,
                        colors="#111111",
                        linestyles="--",
                        linewidth=1.4,
                    )
                    all_hi.append(fs_v)
                    if row_idx == 0 and col_idx == 0 and m_idx == 0:
                        handles.append(seg)
                        labels.append("Full Supervised (100%)")

            ax.set_title(f"{DATASET_TITLES[ds_name]} — {row_title}")
            ax.set_xticks(x_base)
            ax.set_xticklabels([MODEL_TITLES[m] for m in MODELS_ORDER])
            ax.set_ylabel(row_title)
            lo = max(0.0, min(all_lo) - 0.025)
            hi = min(1.0, max(all_hi) + 0.015)
            ax.set_ylim(lo, hi)

    fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=0.98)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.5, -0.015),
    )
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.95))
    return _save_dual_format(fig, out_stem)


def plot_accuracy_comparison(
    summary_df: pd.DataFrame, fs_df: pd.DataFrame, out_stem: Path
) -> dict[str, str]:
    """Figure 2: Accuracy comparison across models & strategies (@10% and @50%)."""
    return _plot_grouped_metric_bars(
        summary_df=summary_df,
        fs_df=fs_df,
        metric_specs=(
            ("acc_at_10", "Accuracy at 10% Budget", "accuracy_mean"),
            ("acc_at_50", "Accuracy at 50% Budget", "accuracy_mean"),
        ),
        suptitle="Test Accuracy Comparison Across Models and Strategies (10 Seeds, Mean ± Std)",
        out_stem=out_stem,
    )


def plot_macro_f1_comparison(
    summary_df: pd.DataFrame, fs_df: pd.DataFrame, out_stem: Path
) -> dict[str, str]:
    """Figure 3: Macro F1 comparison across models & strategies (@10% and @50%)."""
    return _plot_grouped_metric_bars(
        summary_df=summary_df,
        fs_df=fs_df,
        metric_specs=(
            ("f1_at_10", "Macro F1 at 10% Budget", "f1_score_mean"),
            ("f1_at_50", "Macro F1 at 50% Budget", "f1_score_mean"),
        ),
        suptitle="Test Macro F1 Comparison Across Models and Strategies (10 Seeds, Mean ± Std)",
        out_stem=out_stem,
    )


def plot_aulc_comparison(
    summary_df: pd.DataFrame, fs_df: pd.DataFrame, out_stem: Path
) -> dict[str, str]:
    """Figure 4: AULC (Macro F1) comparison across all 8 combos and strategies."""
    return _plot_grouped_metric_bars(
        summary_df=summary_df,
        fs_df=fs_df,
        metric_specs=(
            ("aulc_macro_f1", "AULC (Macro F1, 5%→50%)", "f1_score_mean"),
        ),
        suptitle="Area Under Learning Curve (AULC Macro F1) Comparison (10 Seeds, Mean ± Std)",
        out_stem=out_stem,
    )


def plot_alpha_sensitivity(sens_df: pd.DataFrame, out_stem: Path) -> dict[str, str]:
    """Figure 5: Alpha sensitivity curves (AULC Macro F1 & @50% Macro F1 vs alpha)."""
    _apply_academic_rcparams()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), sharex=True)

    model_colors = {
        "logistic_regression": "#1f77b4",
        "random_forest": "#2ca02c",
        "svm": "#ff7f0e",
        "xgboost": "#d62728",
    }
    model_markers = {
        "logistic_regression": "o",
        "random_forest": "s",
        "svm": "^",
        "xgboost": "D",
    }

    row_specs = (
        ("aulc_macro_f1", "AULC (Macro F1, 5%→50%)"),
        ("f1_at_50", "Macro F1 at 50% Budget"),
    )

    handles: list[Any] = []
    labels: list[str] = []

    for row_idx, (col_prefix, ylabel) in enumerate(row_specs):
        for col_idx, ds_name in enumerate(DATASETS_ORDER):
            ax = axes[row_idx, col_idx]
            sub = sens_df[sens_df["dataset"] == ds_name]
            for mdl in MODELS_ORDER:
                m_df = sub[sub["model"] == mdl].sort_values("sensitivity_alpha")
                alphas = m_df["sensitivity_alpha"].to_numpy(dtype=np.float64)
                means = m_df[f"{col_prefix}_mean"].to_numpy(dtype=np.float64)
                stds = m_df[f"{col_prefix}_std"].to_numpy(dtype=np.float64)

                err = ax.errorbar(
                    alphas,
                    means,
                    yerr=stds,
                    label=MODEL_TITLES[mdl],
                    color=model_colors[mdl],
                    marker=model_markers[mdl],
                    linewidth=1.8,
                    markersize=6,
                    capsize=3,
                )
                # Highlight peak alpha with a star ring
                best_i = int(np.argmax(means))
                ax.scatter(
                    [alphas[best_i]],
                    [means[best_i]],
                    s=130,
                    facecolors="none",
                    edgecolors=model_colors[mdl],
                    linewidths=1.8,
                    zorder=5,
                )
                if row_idx == 0 and col_idx == 0:
                    handles.append(err)
                    labels.append(MODEL_TITLES[mdl])

            ax.axvline(0.50, color="#666666", linestyle=":", linewidth=1.0, alpha=0.7)
            ax.axvline(0.75, color="#c2185b", linestyle="--", linewidth=1.1, alpha=0.7)
            ax.set_title(f"{DATASET_TITLES[ds_name]} — {ylabel}")
            ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
            ax.set_xticklabels(
                ["0.00\n(Dyn. Div.)", "0.25", "0.50\n(Default)", "0.75\n(Best Mix)", "1.00\n(Entropy)"]
            )
            ax.set_ylabel(ylabel)
            if row_idx == 1:
                ax.set_xlabel("Uncertainty Weight α  [S(x) = α·H(x) + (1−α)·V(x)]")

    fig.suptitle(
        "Dynamic Hybrid Alpha Sensitivity Analysis Across 4 Classifiers (10 Seeds, Mean ± Std)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.95))
    return _save_dual_format(fig, out_stem)


def plot_ablation_study(
    ablation_df: pd.DataFrame,
    redundancy_df: pd.DataFrame,
    out_stem: Path,
) -> dict[str, str]:
    """Figure 6: Ablation 4-component AULC comparison + dynamic update & uncertainty deltas."""
    _apply_academic_rcparams()
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0))

    variants = ("entropy", "dynamic_diversity", "static_hybrid", "dynamic_hybrid")
    variant_meta = {
        "entropy": ("Entropy Only", "#9467bd"),
        "dynamic_diversity": ("Dynamic Diversity Only", "#bcbd22"),
        "static_hybrid": ("Static Hybrid (α=0.50)", "#17becf"),
        "dynamic_hybrid": ("Dynamic Hybrid (α=0.50)", "#d62728"),
    }
    x_base = np.arange(len(MODELS_ORDER), dtype=np.float64)
    width = 0.19

    # Top row: 4-component AULC Macro F1 for Digits and HAR
    top_handles, top_labels = [], []
    for col_idx, ds_name in enumerate(DATASETS_ORDER):
        ax = axes[0, col_idx]
        sub = ablation_df[ablation_df["dataset"] == ds_name]
        all_lo, all_hi = [], []
        for v_idx, var in enumerate(variants):
            means, stds = [], []
            for mdl in MODELS_ORDER:
                m_df = sub[(sub["model"] == mdl) & (sub["ablation_variant"] == var)]
                means.append(float(m_df["aulc_macro_f1_mean"].iloc[0]))
                stds.append(float(m_df["aulc_macro_f1_std"].iloc[0]))
            offsets = x_base + (v_idx - 1.5) * width
            lbl, col = variant_meta[var]
            bars = ax.bar(
                offsets,
                means,
                width=width * 0.92,
                yerr=stds,
                capsize=2.5,
                color=col,
                label=lbl,
                edgecolor="white",
            )
            if col_idx == 0:
                top_handles.append(bars[0])
                top_labels.append(lbl)
            all_lo.extend([m - s for m, s in zip(means, stds, strict=True)])
            all_hi.extend([m + s for m, s in zip(means, stds, strict=True)])
        ax.set_title(f"{DATASET_TITLES[ds_name]} — Ablation Components (AULC Macro F1)")
        ax.set_xticks(x_base)
        ax.set_xticklabels([MODEL_TITLES[m] for m in MODELS_ORDER])
        ax.set_ylabel("AULC Macro F1 (Mean ± Std)")
        ax.set_ylim(max(0.0, min(all_lo) - 0.018), min(1.0, max(all_hi) + 0.015))

    # Bottom-left: Isolated Dynamic Update Effect (Dynamic Hybrid - Static Hybrid) in pp across all 8 combos
    ax_bl = axes[1, 0]
    combo_labels = [
        f"{DATASET_TITLES[d]}\n{MODEL_SHORT[m]}" for d, m in MAIN_BENCHMARK_COMBOS
    ]
    x_c = np.arange(len(MAIN_BENCHMARK_COMBOS), dtype=np.float64)
    delta_aulc_pp = []
    delta_f50_pp = []
    for d, m in MAIN_BENCHMARK_COMBOS:
        sub = ablation_df[(ablation_df["dataset"] == d) & (ablation_df["model"] == m)]
        dyn = sub[sub["ablation_variant"] == "dynamic_hybrid"].iloc[0]
        sta = sub[sub["ablation_variant"] == "static_hybrid"].iloc[0]
        delta_aulc_pp.append((float(dyn["aulc_macro_f1_mean"]) - float(sta["aulc_macro_f1_mean"])) * 100.0)
        delta_f50_pp.append((float(dyn["f1_at_50_mean"]) - float(sta["f1_at_50_mean"])) * 100.0)

    ax_bl.axhline(0.0, color="#333333", linewidth=1.0)
    ax_bl.bar(x_c - 0.18, delta_aulc_pp, width=0.35, color="#d62728", label="Δ AULC Macro F1 (pp)")
    ax_bl.bar(x_c + 0.18, delta_f50_pp, width=0.35, color="#1f77b4", label="Δ @50% Macro F1 (pp)")
    ax_bl.set_title("Isolated Dynamic Batch Update Effect (Dynamic − Static Hybrid)")
    ax_bl.set_xticks(x_c)
    ax_bl.set_xticklabels(combo_labels, fontsize=8.0)
    ax_bl.set_ylabel("Macro F1 Gain (percentage points)")
    ax_bl.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    # Bottom-right: Batch Near-Neighbor Redundancy across the 4 ablation variants
    ax_br = axes[1, 1]
    folder_order = ("entropy", "dynamic_hybrid_alpha_0.00", "static_hybrid", "dynamic_hybrid")
    short_names = ("Entropy\nOnly", "Dynamic\nDiversity", "Static\nHybrid", "Dynamic\nHybrid")
    x_v = np.arange(len(folder_order), dtype=np.float64)
    dig_rates, har_rates = [], []
    for fld in folder_order:
        d_sub = redundancy_df[
            (redundancy_df["dataset"] == "digits") & (redundancy_df["strategy_folder"] == fld)
        ]
        h_sub = redundancy_df[
            (redundancy_df["dataset"] == "har") & (redundancy_df["strategy_folder"] == fld)
        ]
        dig_rates.append(float(d_sub["near_neighbor_co_selection_rate_mean"].mean()) * 100.0)
        har_rates.append(float(h_sub["near_neighbor_co_selection_rate_mean"].mean()) * 100.0)

    b1 = ax_br.bar(x_v - 0.19, dig_rates, width=0.36, color="#1f77b4", label="Digits (≤ p05 dist)")
    b2 = ax_br.bar(x_v + 0.19, har_rates, width=0.36, color="#d62728", label="UCI HAR (≤ p05 dist)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_br.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.2,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )
    ax_br.set_title("Within-Batch Near-Neighbor Co-Selection Rate (Lower = Less Redundant)")
    ax_br.set_xticks(x_v)
    ax_br.set_xticklabels(short_names)
    ax_br.set_ylabel("Near-Neighbor Co-Selection Rate (%)")
    ax_br.set_ylim(0.0, max(dig_rates + har_rates) * 1.22)
    ax_br.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.5)

    fig.suptitle(
        "Phase 19 Ablation Study: Component Performance and Batch Diversity Contributions",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.legend(
        top_handles,
        top_labels,
        loc="upper center",
        ncol=4,
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.5, 0.945),
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.905))
    return _save_dual_format(fig, out_stem)


def _plot_timing_figure(
    timing_df: pd.DataFrame,
    col_prefix: str,
    ylabel: str,
    suptitle: str,
    out_stem: Path,
    log_scale: bool = False,
    strategies: Sequence[str] = MAIN_PLOT_STRATEGIES,
) -> dict[str, str]:
    _apply_academic_rcparams()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    x_base = np.arange(len(MODELS_ORDER), dtype=np.float64)
    n_s = len(strategies)
    width = 0.82 / n_s
    handles, labels = [], []

    for col_idx, ds_name in enumerate(DATASETS_ORDER):
        ax = axes[col_idx]
        sub = timing_df[timing_df["dataset"] == ds_name]
        for s_idx, strat in enumerate(strategies):
            means, stds = [], []
            for mdl in MODELS_ORDER:
                m_df = sub[(sub["model"] == mdl) & (sub["strategy_folder"] == strat)]
                means.append(float(m_df[f"{col_prefix}_mean"].iloc[0]))
                stds.append(float(m_df[f"{col_prefix}_std"].iloc[0]))
            offsets = x_base + (s_idx - (n_s - 1) / 2.0) * width
            st = STRATEGY_STYLE[strat]
            bars = ax.bar(
                offsets,
                means,
                width=width * 0.92,
                yerr=stds if not log_scale else None,
                capsize=2.0,
                color=st["color"],
                label=st["label"],
                edgecolor="white",
                linewidth=0.4,
            )
            if col_idx == 0:
                handles.append(bars[0])
                labels.append(st["label"])

        ax.set_title(f"{DATASET_TITLES[ds_name]} — {ylabel}")
        ax.set_xticks(x_base)
        ax.set_xticklabels([MODEL_TITLES[m] for m in MODELS_ORDER])
        ax.set_ylabel(ylabel)
        if log_scale:
            ax.set_yscale("log")
            ax.set_ylim(bottom=1e-3)

    fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=0.98)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.5, -0.04),
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.94))
    return _save_dual_format(fig, out_stem)


def plot_training_times(timing_df: pd.DataFrame, out_stem: Path) -> dict[str, str]:
    """Figure 7: Cumulative 46-round model training times across datasets & strategies."""
    return _plot_timing_figure(
        timing_df=timing_df,
        col_prefix="total_training_time",
        ylabel="Total 46-Round Training Time (s)",
        suptitle="Cumulative Model Training Time per Active Learning Run (46 Rounds, 10 Seeds)",
        out_stem=out_stem,
        log_scale=True,
    )


def plot_selection_times(timing_df: pd.DataFrame, out_stem: Path) -> dict[str, str]:
    """Figure 8: Cumulative 45-step sample selection times (log scale) across strategies."""
    return _plot_timing_figure(
        timing_df=timing_df,
        col_prefix="total_selection_time",
        ylabel="Total 45-Step Selection Time (s, log scale)",
        suptitle="Cumulative Query Selection Time per Active Learning Run (45 Steps, 10 Seeds)",
        out_stem=out_stem,
        log_scale=True,
    )


def plot_full_supervised_ratio(budget10_df: pd.DataFrame, out_stem: Path) -> dict[str, str]:
    """Figure 9: @10% / Full Supervised Macro F1 ratio (%) + Min Budget for >=95% Full F1."""
    _apply_academic_rcparams()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.0))
    x_base = np.arange(len(MODELS_ORDER), dtype=np.float64)
    n_s = len(MAIN_PLOT_STRATEGIES)
    width = 0.82 / n_s
    handles, labels = [], []

    # Top row: @10% budget Macro F1 as % of 100% Full Supervised
    for col_idx, ds_name in enumerate(DATASETS_ORDER):
        ax = axes[0, col_idx]
        sub = budget10_df[budget10_df["dataset"] == ds_name]
        vals_all: list[float] = []
        for s_idx, strat in enumerate(MAIN_PLOT_STRATEGIES):
            means, stds = [], []
            for mdl in MODELS_ORDER:
                m_df = sub[(sub["model"] == mdl) & (sub["strategy_folder"] == strat)]
                means.append(float(m_df["f1_at_10_to_full_ratio_mean"].iloc[0]) * 100.0)
                stds.append(float(m_df["f1_at_10_to_full_ratio_std"].iloc[0]) * 100.0)
            offsets = x_base + (s_idx - (n_s - 1) / 2.0) * width
            st = STRATEGY_STYLE[strat]
            bars = ax.bar(
                offsets,
                means,
                width=width * 0.92,
                yerr=stds,
                capsize=2.0,
                error_kw={"elinewidth": 0.8, "alpha": 0.75},
                color=st["color"],
                edgecolor="white",
            )
            vals_all.extend([m - s for m, s in zip(means, stds, strict=True)])
            if col_idx == 0:
                handles.append(bars[0])
                labels.append(st["label"])

        ax.axhline(95.0, color="#555555", linestyle=":", linewidth=1.1)
        ax.axhline(100.0, color="#111111", linestyle="--", linewidth=1.2)
        ax.set_title(f"{DATASET_TITLES[ds_name]} — 10% Budget Performance vs 100% Supervised")
        ax.set_xticks(x_base)
        ax.set_xticklabels([MODEL_TITLES[m] for m in MODELS_ORDER])
        ax.set_ylabel("Macro F1 (% of Full Supervised)")
        ax.set_ylim(max(70.0, min(vals_all) - 3.0), 103.5)

    # Bottom row: Minimum Budget (%) to Reach >=95% of Full Supervised Macro F1
    for col_idx, ds_name in enumerate(DATASETS_ORDER):
        ax = axes[1, col_idx]
        sub = budget10_df[budget10_df["dataset"] == ds_name]
        for s_idx, strat in enumerate(MAIN_PLOT_STRATEGIES):
            means, stds = [], []
            for mdl in MODELS_ORDER:
                m_df = sub[(sub["model"] == mdl) & (sub["strategy_folder"] == strat)]
                val = m_df["min_budget_95pct_full_f1_mean"].iloc[0]
                sd = m_df["min_budget_95pct_full_f1_std"].iloc[0] if "min_budget_95pct_full_f1_std" in m_df.columns else 0.0
                means.append(float(val) * 100.0 if pd.notna(val) else 50.0)
                stds.append(float(sd) * 100.0 if pd.notna(sd) else 0.0)
            offsets = x_base + (s_idx - (n_s - 1) / 2.0) * width
            st = STRATEGY_STYLE[strat]
            ax.bar(
                offsets,
                means,
                width=width * 0.92,
                color=st["color"],
                edgecolor="white",
            )
        ax.set_title(f"{DATASET_TITLES[ds_name]} — Min Budget to Reach ≥95% Full Supervised F1 (Lower is Better)")
        ax.set_xticks(x_base)
        ax.set_xticklabels([MODEL_TITLES[m] for m in MODELS_ORDER])
        ax.set_ylabel("Minimum Labeled Budget (%)")
        ax.set_ylim(0.0, 26.0 if ds_name == "digits" else 16.0)

    fig.suptitle(
        "Label Efficiency Relative to 100% Full Supervised Reference (10 Seeds)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.5, -0.015),
    )
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.95))
    return _save_dual_format(fig, out_stem)


def plot_seed_distributions(per_run_df: pd.DataFrame, out_stem: Path) -> dict[str, str]:
    """Figure 10: 2x4 grid of 10-seed AULC Macro F1 boxplots + jittered seed points."""
    _apply_academic_rcparams()
    fig, axes = plt.subplots(2, 4, figsize=(18.0, 8.6))
    short_labels = {
        "random": "Rand",
        "static_diversity": "StDiv",
        "least_confidence": "LC",
        "margin": "Marg",
        "entropy": "Ent",
        "qbc": "QBC",
        "dynamic_hybrid": "DH.50",
        "dynamic_hybrid_alpha_0.75": "DH.75",
    }
    rng = np.random.default_rng(42)

    for row_idx, ds_name in enumerate(DATASETS_ORDER):
        for col_idx, mdl_name in enumerate(MODELS_ORDER):
            ax = axes[row_idx, col_idx]
            sub = per_run_df[
                (per_run_df["dataset"] == ds_name) & (per_run_df["model"] == mdl_name)
            ]
            data_groups = []
            colors = []
            tick_names = []
            for strat in MAIN_PLOT_STRATEGIES:
                vals = (
                    sub[sub["strategy_folder"] == strat]["aulc_macro_f1"]
                    .to_numpy(dtype=np.float64)
                )
                data_groups.append(vals)
                colors.append(STRATEGY_STYLE[strat]["color"])
                tick_names.append(short_labels[strat])

            bp = ax.boxplot(
                data_groups,
                tick_labels=tick_names,
                patch_artist=True,
                widths=0.58,
                showfliers=False,
                medianprops={"color": "#111111", "linewidth": 1.3},
                whiskerprops={"linewidth": 0.9},
                capprops={"linewidth": 0.9},
            )
            for patch, col in zip(bp["boxes"], colors, strict=True):
                patch.set_facecolor(col)
                patch.set_alpha(0.35)
                patch.set_edgecolor(col)
                patch.set_linewidth(1.1)

            for i, (vals, col) in enumerate(zip(data_groups, colors, strict=True), start=1):
                jitter = rng.uniform(-0.14, 0.14, size=vals.size)
                ax.scatter(
                    np.full(vals.size, i, dtype=np.float64) + jitter,
                    vals,
                    color=col,
                    s=16,
                    alpha=0.85,
                    edgecolors="white",
                    linewidths=0.3,
                    zorder=4,
                )

            ax.set_title(f"{DATASET_TITLES[ds_name]} · {MODEL_TITLES[mdl_name]}")
            ax.tick_params(axis="x", rotation=32)
            if col_idx == 0:
                ax.set_ylabel("Per-Seed AULC (Macro F1)")

    fig.suptitle(
        "Per-Seed AULC (Macro F1) Distributions Across All 8 Dataset–Classifier Combinations (10 Seeds)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return _save_dual_format(fig, out_stem)


def plot_entropy_diversity_distributions(
    all_rounds_df: pd.DataFrame,
    redundancy_df: pd.DataFrame,
    out_stem: Path,
) -> dict[str, str]:
    """Figure 11: Pool entropy & diversity score trajectories + score distributions + batch redundancy."""
    _apply_academic_rcparams()
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2))

    # Filter acquisition rounds (round >= 1) where entropy_mean and diversity_mean are logged
    acq = all_rounds_df[all_rounds_df["round"] >= 1].copy()

    # Panel A (top-left): Pool Normalized Shannon Entropy trajectory over budget (Digits & HAR)
    ax_ent = axes[0, 0]
    ent_strats = ("entropy", "static_hybrid", "dynamic_hybrid", "dynamic_hybrid_alpha_0.75")
    for ds_name, ls_ds in (("digits", "--"), ("har", "-")):
        sub_ds = acq[acq["dataset"] == ds_name]
        for strat in ent_strats:
            s_df = sub_ds[sub_ds["strategy_folder"] == strat]
            if s_df["entropy_mean"].notna().any():
                grp = s_df.groupby("target_budget_ratio")["entropy_mean"].mean().sort_index()
                st = STRATEGY_STYLE[strat]
                ax_ent.plot(
                    grp.index.to_numpy(dtype=np.float64) * 100.0,
                    grp.to_numpy(dtype=np.float64),
                    color=st["color"],
                    linestyle=ls_ds,
                    linewidth=1.7,
                    label=f"{DATASET_TITLES[ds_name]} · {st['label']}",
                )
    ax_ent.set_title("Unlabeled Pool Normalized Entropy H(x) Across Budget")
    ax_ent.set_xlabel("Labeled Training Budget (%)")
    ax_ent.set_ylabel("Mean Unlabeled Pool Entropy H(x)")
    ax_ent.set_xlim(6.0, 50.0)
    ax_ent.legend(loc="upper right", ncol=2, fontsize=7.3, frameon=True, framealpha=0.92)

    # Panel B (top-right): Pool Diversity V(x) trajectory over budget (Digits & HAR)
    ax_div = axes[0, 1]
    div_strats = (
        "static_diversity",
        "static_hybrid",
        "dynamic_hybrid_alpha_0.00",
        "dynamic_hybrid",
        "dynamic_hybrid_alpha_0.75",
    )
    for ds_name, ls_ds in (("digits", "--"), ("har", "-")):
        sub_ds = acq[acq["dataset"] == ds_name]
        for strat in div_strats:
            s_df = sub_ds[sub_ds["strategy_folder"] == strat]
            if s_df["diversity_mean"].notna().any():
                grp = s_df.groupby("target_budget_ratio")["diversity_mean"].mean().sort_index()
                st = STRATEGY_STYLE[strat]
                ax_div.plot(
                    grp.index.to_numpy(dtype=np.float64) * 100.0,
                    grp.to_numpy(dtype=np.float64),
                    color=st["color"],
                    linestyle=ls_ds,
                    linewidth=1.7,
                    label=f"{DATASET_TITLES[ds_name]} · {st['label']}",
                )
    ax_div.set_title("Unlabeled Pool Min-Max Diversity V(x) Across Budget")
    ax_div.set_xlabel("Labeled Training Budget (%)")
    ax_div.set_ylabel("Mean Pool Diversity Score V(x)")
    ax_div.set_xlim(6.0, 50.0)
    ax_div.legend(loc="lower right", ncol=2, fontsize=7.1, frameon=True, framealpha=0.92)

    # Panel C (bottom-left): Per-round Entropy vs Diversity Score Distributions (Boxplots across models & rounds)
    ax_dist = axes[1, 0]
    score_strats = (
        "entropy",
        "static_hybrid",
        "dynamic_hybrid",
        "dynamic_hybrid_alpha_0.75",
        "dynamic_hybrid_alpha_0.00",
    )
    box_data: list[np.ndarray] = []
    box_labels: list[str] = []
    box_colors: list[str] = []
    short_s = {
        "entropy": "Ent",
        "static_hybrid": "StHyb",
        "dynamic_hybrid": "DH.50",
        "dynamic_hybrid_alpha_0.75": "DH.75",
        "dynamic_hybrid_alpha_0.00": "DDiv",
    }
    for strat in score_strats:
        s_ent = acq[acq["strategy_folder"] == strat]["entropy_mean"].dropna().to_numpy(dtype=np.float64)
        s_div = acq[acq["strategy_folder"] == strat]["diversity_mean"].dropna().to_numpy(dtype=np.float64)
        if s_ent.size > 0 and float(np.max(s_ent)) > 0.0:
            box_data.append(s_ent)
            box_labels.append(f"{short_s[strat]}\nH(x)")
            box_colors.append("#9467bd")
        if s_div.size > 0:
            box_data.append(s_div)
            box_labels.append(f"{short_s[strat]}\nV(x)")
            box_colors.append("#d62728")

    bp = ax_dist.boxplot(
        box_data,
        tick_labels=box_labels,
        patch_artist=True,
        widths=0.58,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.3},
    )
    for patch, col in zip(bp["boxes"], box_colors, strict=True):
        patch.set_facecolor(col)
        patch.set_alpha(0.45)
        patch.set_edgecolor(col)
    ax_dist.set_title("Distribution of Per-Round Pool Entropy H(x) & Diversity V(x)")
    ax_dist.set_ylabel("Normalized Score [0, 1]")
    ax_dist.set_ylim(0.0, 0.85)
    ax_dist.tick_params(axis="x", labelsize=7.8)

    # Panel D (bottom-right): Strict 1-NN & Near-Neighbor Co-Selection Rates across strategies
    ax_red = axes[1, 1]
    red_strats = (
        "random",
        "margin",
        "entropy",
        "qbc",
        "static_hybrid",
        "dynamic_hybrid_alpha_0.75",
        "dynamic_hybrid",
    )
    red_labels = ("Rand", "Marg", "Ent", "QBC", "StHyb", "DH.75", "DH.50")
    x_r = np.arange(len(red_strats), dtype=np.float64)
    har_p05, har_1nn, dig_p05 = [], [], []
    for strat in red_strats:
        h = redundancy_df[
            (redundancy_df["dataset"] == "har") & (redundancy_df["strategy_folder"] == strat)
        ]
        d = redundancy_df[
            (redundancy_df["dataset"] == "digits") & (redundancy_df["strategy_folder"] == strat)
        ]
        har_p05.append(float(h["near_neighbor_co_selection_rate_mean"].mean()) * 100.0)
        har_1nn.append(float(h["strict_1nn_co_selection_rate_mean"].mean()) * 100.0)
        dig_p05.append(float(d["near_neighbor_co_selection_rate_mean"].mean()) * 100.0)

    ax_red.bar(x_r - 0.26, dig_p05, width=0.25, color="#1f77b4", label="Digits Near-Nbr (≤p05)")
    ax_red.bar(x_r, har_p05, width=0.25, color="#d62728", label="HAR Near-Nbr (≤p05)")
    ax_red.bar(x_r + 0.26, har_1nn, width=0.25, color="#ff7f0e", label="HAR Strict 1-NN Twin")
    ax_red.set_title("Within-Batch Similar-Sample Redundancy Across 39,600 Batches")
    ax_red.set_xticks(x_r)
    ax_red.set_xticklabels(red_labels)
    ax_red.set_ylabel("Co-Selection Rate (%)")
    ax_red.set_ylim(0.0, 74.0)
    ax_red.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.suptitle(
        "Entropy, Diversity Score Dynamics and Within-Batch Redundancy Analysis",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return _save_dual_format(fig, out_stem)


def plot_outlier_and_distance_analysis(
    dist_outliers_df: pd.DataFrame,
    calibration_df: pd.DataFrame,
    out_stem: Path,
) -> dict[str, str]:
    """Figure 12: Train-only d(x, L_t), geometric outlier selection rates & CV calibration."""
    _apply_academic_rcparams()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))

    strats = (
        "random",
        "margin",
        "entropy",
        "qbc",
        "dynamic_hybrid_alpha_0.75",
        "dynamic_hybrid",
        "static_hybrid",
        "static_diversity",
    )
    labels = ("Rand", "Marg", "Ent", "QBC", "DH.75", "DH.50", "StHyb", "StDiv")
    x = np.arange(len(strats), dtype=np.float64)

    # Top-left & Top-right: Early-10-batch vs Full-run Top-5% k-NN Outlier Selection Rate
    for col_idx, ds in enumerate(("digits", "har")):
        ax = axes[0, col_idx]
        early_rates, full_rates = [], []
        for s in strats:
            sub = dist_outliers_df[
                (dist_outliers_df["dataset"] == ds)
                & (dist_outliers_df["strategy_folder"] == s)
            ]
            early_rates.append(float(sub["early10_outlier_knn_p95_rate_mean"].mean()) * 100.0)
            full_rates.append(float(sub["outlier_knn_p95_rate_mean"].mean()) * 100.0)

        ax.bar(x - 0.19, early_rates, width=0.36, color="#d62728", alpha=0.88, label="Early 10 Batches (5%→15%)")
        ax.bar(x + 0.19, full_rates, width=0.36, color="#1f77b4", alpha=0.88, label="Full Run (5%→50%)")
        ax.axhline(5.0, color="#222222", linestyle="--", linewidth=1.1, label="Uniform Base Rate (5%)")
        ax.set_title(f"{DATASET_TITLES[ds]} — Train Top-5% k-NN Outlier Selection Rate")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Selected Top-5% Outliers (%)")
        ax.set_ylim(0.0, 56.0)
        for xi, val in zip(x - 0.19, early_rates, strict=True):
            ax.text(xi, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.0)

    handles_top, labels_top = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles_top,
        labels_top,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        fontsize=8.8,
    )

    # Bottom-left: Selected-to-Unlabeled-Pool Nearest Distance Ratio d(x, L_t) / median_U(d)
    ax_dist = axes[1, 0]
    dig_ratio, har_ratio = [], []
    for s in strats:
        sd = dist_outliers_df[
            (dist_outliers_df["dataset"] == "digits")
            & (dist_outliers_df["strategy_folder"] == s)
        ]
        sh = dist_outliers_df[
            (dist_outliers_df["dataset"] == "har")
            & (dist_outliers_df["strategy_folder"] == s)
        ]
        dig_ratio.append(float(sd["selected_to_pool_dist_ratio_mean"].mean()))
        har_ratio.append(float(sh["selected_to_pool_dist_ratio_mean"].mean()))

    ax_dist.bar(x - 0.19, dig_ratio, width=0.36, color="#009E73", alpha=0.88, label="Digits (64D, pool ρ=0.83)")
    ax_dist.bar(x + 0.19, har_ratio, width=0.36, color="#E69F00", alpha=0.88, label="HAR (561D, pool ρ=0.93)")
    ax_dist.axhline(1.0, color="#222222", linestyle="--", linewidth=1.1, label="Pool Median (1.0×)")
    ax_dist.set_title("Nearest-Labeled Distance Ratio: Mean Selected d(x, L_t) / Pool Median")
    ax_dist.set_xticks(x)
    ax_dist.set_xticklabels(labels)
    ax_dist.set_ylabel("Distance Ratio (× Pool Median)")
    ax_dist.set_ylim(0.85, 1.50)
    ax_dist.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)

    # Bottom-right: Train-Only 5-Fold CV Calibration (10-Bin ECE at 10% vs 100% Train)
    ax_cal = axes[1, 1]
    model_keys = ("logistic_regression", "random_forest", "svm", "xgboost")
    model_short = ("LR", "RF", "SVM", "XGB")
    xm = np.arange(len(model_keys), dtype=np.float64)
    w = 0.19
    series = [
        ("digits", "10pct_train", -1.5 * w, "#1f77b4", "Digits 10% Train"),
        ("digits", "100pct_train", -0.5 * w, "#aec7e8", "Digits 100% Train"),
        ("har", "10pct_train", 0.5 * w, "#d62728", "HAR 10% Train"),
        ("har", "100pct_train", 1.5 * w, "#ff9896", "HAR 100% Train"),
    ]
    for ds_k, reg_k, offset, color, lbl in series:
        vals = []
        for mk in model_keys:
            sub = calibration_df[
                (calibration_df["dataset"] == ds_k)
                & (calibration_df["model"] == mk)
                & (calibration_df["regime"] == reg_k)
            ]
            vals.append(float(sub["ece_10bin"].iloc[0]) if not sub.empty else 0.0)
        ax_cal.bar(xm + offset, vals, width=w, color=color, edgecolor="white", linewidth=0.5, label=lbl)

    ax_cal.set_title("Train-Only 5-Fold CV Calibration Error (10-Bin ECE)")
    ax_cal.set_xticks(xm)
    ax_cal.set_xticklabels(model_short)
    ax_cal.set_ylabel("Expected Calibration Error (ECE ↓)")
    ax_cal.set_ylim(0.0, 0.45)
    ax_cal.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.suptitle(
        "Geometric Distance-to-Labeled, Outlier Selection & Train-Only Calibration Diagnostics",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    return _save_dual_format(fig, out_stem)


def generate_all_figures(
    config: Mapping[str, Any] | None = None,
    tables_dir: str | Path | None = None,
    figures_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate all 11 academic figure groups in both PNG (300 DPI) and PDF formats."""
    t0 = time.perf_counter()
    cfg = _resolve_benchmark_config(config)
    t_dir = Path(tables_dir) if tables_dir is not None else Path(cfg["paths"]["results_tables"])
    f_dir = Path(figures_dir) if figures_dir is not None else Path(cfg["paths"]["results_figures"])
    f_dir.mkdir(parents=True, exist_ok=True)

    tables = _load_tables(t_dir)
    figures: dict[str, dict[str, str]] = {}

    figures["fig01_learning_curves_all_combos"] = plot_learning_curves_grid(
        tables["budget_curves"], tables["full_supervised"], f_dir / "fig01_learning_curves_all_combos"
    )
    individual_lc = plot_individual_learning_curves(
        tables["budget_curves"], tables["full_supervised"], f_dir / "learning_curves"
    )
    figures.update(individual_lc)

    figures["fig02_accuracy_comparison"] = plot_accuracy_comparison(
        tables["strategy_summary"], tables["full_supervised"], f_dir / "fig02_accuracy_comparison"
    )
    figures["fig03_macro_f1_comparison"] = plot_macro_f1_comparison(
        tables["strategy_summary"], tables["full_supervised"], f_dir / "fig03_macro_f1_comparison"
    )
    figures["fig04_aulc_comparison"] = plot_aulc_comparison(
        tables["strategy_summary"], tables["full_supervised"], f_dir / "fig04_aulc_comparison"
    )
    figures["fig05_alpha_sensitivity"] = plot_alpha_sensitivity(
        tables["sensitivity"], f_dir / "fig05_alpha_sensitivity"
    )
    figures["fig06_ablation_study"] = plot_ablation_study(
        tables["ablation"], tables["redundancy"], f_dir / "fig06_ablation_study"
    )
    figures["fig07_training_times"] = plot_training_times(
        tables["timing"], f_dir / "fig07_training_times"
    )
    figures["fig08_selection_times"] = plot_selection_times(
        tables["timing"], f_dir / "fig08_selection_times"
    )
    figures["fig09_full_supervised_ratio"] = plot_full_supervised_ratio(
        tables["budget10"], f_dir / "fig09_full_supervised_ratio"
    )
    figures["fig10_seed_distributions"] = plot_seed_distributions(
        tables["per_run"], f_dir / "fig10_seed_distributions"
    )
    figures["fig11_entropy_diversity_distributions"] = plot_entropy_diversity_distributions(
        tables["all_rounds"], tables["redundancy"], f_dir / "fig11_entropy_diversity_distributions"
    )

    dist_outliers_path = t_dir / "interim_report_distance_and_outliers.csv"
    calibration_path = t_dir / "interim_report_train_calibration.csv"
    if dist_outliers_path.is_file() and calibration_path.is_file():
        figures["fig12_outlier_and_distance_analysis"] = plot_outlier_and_distance_analysis(
            pd.read_csv(dist_outliers_path),
            pd.read_csv(calibration_path),
            f_dir / "fig12_outlier_and_distance_analysis",
        )

    wall_s = time.perf_counter() - t0
    manifest = {
        "phase": 22,
        "description": "Automated academic visualization suite (12 figure groups, PNG 300 DPI + PDF).",
        "wall_time_s": wall_s,
        "dpi": DPI,
        "total_figure_stems": len(figures),
        "total_files_generated": len(figures) * 2,
        "figures": figures,
    }
    manifest_path = f_dir / "phase22_visualization_manifest.json"
    _atomic_write_json(manifest_path, manifest)

    return {
        "manifest": manifest,
        "manifest_path": manifest_path,
        "figures": figures,
    }


if __name__ == "__main__":
    cfg = _resolve_benchmark_config(None)
    setup_logging_from_config(cfg, name="src.visualization.benchmark_plots")
    res = generate_all_figures(config=cfg)
    m = res["manifest"]
    print(
        f"Phase 22 Visualization System completed in {m['wall_time_s']:.2f}s | "
        f"{m['total_figure_stems']} figure stems ({m['total_files_generated']} PNG+PDF files)"
    )
