"""Experiment runner and management utilities."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ABLATION_LABELS": ("src.experiments.ablation", "ABLATION_LABELS"),
    "ABLATION_VARIANTS": ("src.experiments.ablation", "ABLATION_VARIANTS"),
    "ALL_PILOT_STRATEGIES": ("src.experiments.pilot", "ALL_PILOT_STRATEGIES"),
    "DEFAULT_ALPHA_GRID": (
        "src.experiments.sensitivity",
        "DEFAULT_ALPHA_GRID",
    ),
    "ExperimentManager": (
        "src.experiments.experiment_manager",
        "ExperimentManager",
    ),
    "ExperimentSpec": (
        "src.experiments.experiment_manager",
        "ExperimentSpec",
    ),
    "ExperimentStatus": (
        "src.experiments.experiment_manager",
        "ExperimentStatus",
    ),
    "MAIN_BENCHMARK_COMBOS": (
        "src.experiments.main_benchmark",
        "MAIN_BENCHMARK_COMBOS",
    ),
    "MAIN_BENCHMARK_STRATEGIES": (
        "src.experiments.main_benchmark",
        "MAIN_BENCHMARK_STRATEGIES",
    ),
    "build_ablation_specs": (
        "src.experiments.ablation",
        "build_ablation_specs",
    ),
    "build_main_benchmark_specs": (
        "src.experiments.main_benchmark",
        "build_main_benchmark_specs",
    ),
    "build_sensitivity_specs": (
        "src.experiments.sensitivity",
        "build_sensitivity_specs",
    ),
    "create_strategy_from_config": (
        "src.experiments.pilot",
        "create_strategy_from_config",
    ),
    "evaluate_models_within_train_cv": (
        "src.experiments.pilot",
        "evaluate_models_within_train_cv",
    ),
    "freeze_benchmark_config": (
        "src.experiments.pilot",
        "freeze_benchmark_config",
    ),
    "get_memory_usage_mb": ("src.experiments.pilot", "get_memory_usage_mb"),
    "profile_hardware_settings": (
        "src.experiments.pilot",
        "profile_hardware_settings",
    ),
    "run_ablation_study": (
        "src.experiments.ablation",
        "run_ablation_study",
    ),
    "run_full_supervised_benchmark": (
        "src.experiments.full_supervised",
        "run_full_supervised_benchmark",
    ),
    "run_main_benchmark": (
        "src.experiments.main_benchmark",
        "run_main_benchmark",
    ),
    "run_phase14_pilot": ("src.experiments.pilot", "run_phase14_pilot"),
    "run_pilot_matrix": ("src.experiments.pilot", "run_pilot_matrix"),
    "run_prototype_experiment": (
        "src.experiments.prototype",
        "run_prototype_experiment",
    ),
    "run_sensitivity_analysis": (
        "src.experiments.sensitivity",
        "run_sensitivity_analysis",
    ),
    "run_supervised_smoke_test": (
        "src.experiments.supervised_smoke_test",
        "run_supervised_smoke_test",
    ),
    "strategy_folder_name": (
        "src.experiments.experiment_manager",
        "strategy_folder_name",
    ),
    "summarize_ablation_runs": (
        "src.experiments.ablation",
        "summarize_ablation_runs",
    ),
    "summarize_active_learning_runs": (
        "src.experiments.main_benchmark",
        "summarize_active_learning_runs",
    ),
    "summarize_full_supervised_runs": (
        "src.experiments.full_supervised",
        "summarize_full_supervised_runs",
    ),
    "summarize_sensitivity_runs": (
        "src.experiments.sensitivity",
        "summarize_sensitivity_runs",
    ),
    "verify_probabilities": (
        "src.experiments.supervised_smoke_test",
        "verify_probabilities",
    ),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
