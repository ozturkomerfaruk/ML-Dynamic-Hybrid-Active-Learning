"""Learning curve visualization for Phase 13 end-to-end prototype."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

_STRATEGY_STYLE: dict[str, tuple[str, str, str]] = {
    "random": ("Random Sampling", "#64748b", "o"),
    "entropy": ("Entropy Sampling", "#2563eb", "s"),
    "dynamic_hybrid": ("Dynamic Hybrid (α=0.50)", "#dc2626", "D"),
}


def plot_prototype_learning_curve(
    results_df: pd.DataFrame,
    output_stem: Path,
) -> tuple[Path, Path]:
    """Plot Macro F1 learning curves for the Phase 13 Digits prototype (PNG + PDF)."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(8.2, 4.8))

    for strategy_key in ("random", "entropy", "dynamic_hybrid"):
        sub = results_df[results_df["strategy"] == strategy_key].sort_values("labeled_count")
        if sub.empty:
            continue
        label, color, marker = _STRATEGY_STYLE.get(
            strategy_key, (strategy_key, "#0f172a", "o")
        )
        x_pct = sub["target_budget_ratio"] * 100.0
        ax.plot(
            x_pct,
            sub["f1_score"],
            label=label,
            color=color,
            marker=marker,
            linewidth=2.2,
            markersize=6.5,
        )

    budgets = sorted(results_df["target_budget_ratio"].unique().tolist())
    counts_by_budget = (
        results_df.groupby("target_budget_ratio")["labeled_count"].first().to_dict()
    )
    x_ticks = [b * 100.0 for b in budgets]
    x_labels = [f"{b * 100:.0f}%\n(n={int(counts_by_budget[b])})" for b in budgets]
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels)

    y_min = max(0.0, float(results_df["f1_score"].min()) - 0.025)
    y_max = min(1.0, float(results_df["f1_score"].max()) + 0.025)
    ax.set_ylim(y_min, y_max)

    ax.set_xlabel("Labeled Budget (% of Training Pool)")
    ax.set_ylabel("Test Macro F1")
    ax.set_title("Phase 13 Prototype · Digits + Logistic Regression (seed=42, α=0.50)")
    ax.legend(frameon=True, loc="lower right")
    fig.tight_layout()

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_stem.with_suffix(".png")
    pdf_path = output_stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path
