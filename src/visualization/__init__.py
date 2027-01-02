"""EDA and experiment visualization utilities."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "generate_all_figures": ("src.visualization.benchmark_plots", "generate_all_figures"),
    "plot_ablation_study": ("src.visualization.benchmark_plots", "plot_ablation_study"),
    "plot_accuracy_comparison": ("src.visualization.benchmark_plots", "plot_accuracy_comparison"),
    "plot_alpha_sensitivity": ("src.visualization.benchmark_plots", "plot_alpha_sensitivity"),
    "plot_aulc_comparison": ("src.visualization.benchmark_plots", "plot_aulc_comparison"),
    "plot_class_distribution": ("src.visualization.eda_plots", "plot_class_distribution"),
    "plot_correlation_analysis": ("src.visualization.eda_plots", "plot_correlation_analysis"),
    "plot_entropy_diversity_distributions": (
        "src.visualization.benchmark_plots",
        "plot_entropy_diversity_distributions",
    ),
    "plot_feature_statistics": ("src.visualization.eda_plots", "plot_feature_statistics"),
    "plot_full_supervised_ratio": ("src.visualization.benchmark_plots", "plot_full_supervised_ratio"),
    "plot_individual_learning_curves": (
        "src.visualization.benchmark_plots",
        "plot_individual_learning_curves",
    ),
    "plot_learning_curves_grid": ("src.visualization.benchmark_plots", "plot_learning_curves_grid"),
    "plot_macro_f1_comparison": ("src.visualization.benchmark_plots", "plot_macro_f1_comparison"),
    "plot_outlier_and_distance_analysis": (
        "src.visualization.benchmark_plots",
        "plot_outlier_and_distance_analysis",
    ),
    "plot_pca_2d": ("src.visualization.eda_plots", "plot_pca_2d"),
    "plot_prototype_learning_curve": (
        "src.visualization.prototype_plots",
        "plot_prototype_learning_curve",
    ),
    "plot_seed_distributions": ("src.visualization.benchmark_plots", "plot_seed_distributions"),
    "plot_selection_times": ("src.visualization.benchmark_plots", "plot_selection_times"),
    "plot_training_times": ("src.visualization.benchmark_plots", "plot_training_times"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
