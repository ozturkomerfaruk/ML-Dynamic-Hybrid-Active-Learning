"""Result aggregation, EDA, and statistical analysis package."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "CANONICAL_STRATEGY_ORDER": (
        "src.analysis.result_processor",
        "CANONICAL_STRATEGY_ORDER",
    ),
    "analyze_batch_redundancy": (
        "src.analysis.result_processor",
        "analyze_batch_redundancy",
    ),
    "analyze_dataset": ("src.analysis.eda", "analyze_dataset"),
    "analyze_selected_class_distributions": (
        "src.analysis.result_processor",
        "analyze_selected_class_distributions",
    ),
    "audit_and_consolidate_experiments": (
        "src.analysis.result_processor",
        "audit_and_consolidate_experiments",
    ),
    "build_budget10_vs_full_table": (
        "src.analysis.result_processor",
        "build_budget10_vs_full_table",
    ),
    "build_timing_comparison_table": (
        "src.analysis.result_processor",
        "build_timing_comparison_table",
    ),
    "classify_combined_interpretation": (
        "src.analysis.statistical_analysis",
        "classify_combined_interpretation",
    ),
    "classify_practical_magnitude": (
        "src.analysis.statistical_analysis",
        "classify_practical_magnitude",
    ),
    "collect_expected_experiment_registry": (
        "src.analysis.result_processor",
        "collect_expected_experiment_registry",
    ),
    "compute_budget_curves": (
        "src.analysis.result_processor",
        "compute_budget_curves",
    ),
    "compute_correlation_analysis": ("src.analysis.eda", "compute_correlation_analysis"),
    "compute_dataset_similarity_thresholds": (
        "src.analysis.result_processor",
        "compute_dataset_similarity_thresholds",
    ),
    "compute_feature_statistics": ("src.analysis.eda", "compute_feature_statistics"),
    "compute_pca_2d": ("src.analysis.eda", "compute_pca_2d"),
    "compute_per_run_metrics": (
        "src.analysis.result_processor",
        "compute_per_run_metrics",
    ),
    "evaluate_comparison_family": (
        "src.analysis.statistical_analysis",
        "evaluate_comparison_family",
    ),
    "holm_bonferroni_adjust": (
        "src.analysis.statistical_analysis",
        "holm_bonferroni_adjust",
    ),
    "paired_wilcoxon_comparison": (
        "src.analysis.statistical_analysis",
        "paired_wilcoxon_comparison",
    ),
    "run_eda": ("src.analysis.eda", "run_eda"),
    "run_interim_compliance_analysis": (
        "src.analysis.interim_compliance",
        "run_interim_compliance_analysis",
    ),
    "run_result_processing": (
        "src.analysis.result_processor",
        "run_result_processing",
    ),
    "run_statistical_analysis": (
        "src.analysis.statistical_analysis",
        "run_statistical_analysis",
    ),
    "summarize_per_strategy": (
        "src.analysis.result_processor",
        "summarize_per_strategy",
    ),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
