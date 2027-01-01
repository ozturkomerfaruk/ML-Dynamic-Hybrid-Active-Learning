"""Phase 17 Main Benchmark runner (2 datasets x 4 models x 7 strategies x 10 seeds = 560 runs)."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.experiments.experiment_manager import (
    ExperimentManager,
    ExperimentSpec,
    _atomic_write_dataframe,
    _atomic_write_json,
)
from src.experiments.full_supervised import _resolve_benchmark_config
from src.experiments.pilot import get_memory_usage_mb
from src.utils.logging_utils import setup_logging_from_config

logger = logging.getLogger(__name__)

# Exact canonical execution order specified by Phase 17
MAIN_BENCHMARK_COMBOS: tuple[tuple[str, str], ...] = (
    ("digits", "logistic_regression"),
    ("digits", "random_forest"),
    ("digits", "svm"),
    ("digits", "xgboost"),
    ("har", "logistic_regression"),
    ("har", "random_forest"),
    ("har", "svm"),
    ("har", "xgboost"),
)

MAIN_BENCHMARK_STRATEGIES: tuple[str, ...] = (
    "random",
    "least_confidence",
    "margin",
    "entropy",
    "static_diversity",
    "qbc",
    "dynamic_hybrid",
)


def build_main_benchmark_specs(
    config: Mapping[str, Any],
    combos: Sequence[tuple[str, str]] = MAIN_BENCHMARK_COMBOS,
    strategies: Sequence[str] = MAIN_BENCHMARK_STRATEGIES,
    seeds: Sequence[int] | None = None,
    initial_labeled_ratio: float | None = None,
    target_budget_ratio: float | None = None,
    batch_ratio: float | None = None,
) -> list[ExperimentSpec]:
    """Build ordered ExperimentSpecs for the 560-run Phase 17 Main Benchmark."""
    seed_list = [int(s) for s in (seeds if seeds is not None else config["project"]["seeds"])]
    default_alpha = float(config["active_learning"]["alpha"])

    specs: list[ExperimentSpec] = []
    for ds_name, model_name in combos:
        for strat_name in strategies:
            alpha = default_alpha if strat_name == "dynamic_hybrid" else None
            for seed in seed_list:
                specs.append(
                    ExperimentSpec(
                        dataset=ds_name,
                        model=model_name,
                        strategy=strat_name,
                        seed=seed,
                        alpha=alpha,
                        initial_labeled_ratio=initial_labeled_ratio,
                        target_budget_ratio=target_budget_ratio,
                        batch_ratio=batch_ratio,
                    ).normalized(config)
                )
    return specs


def summarize_active_learning_runs(consolidated_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize consolidated per-round AL CSV into per-(dataset, model, strategy) Mean ± Std."""
    if consolidated_df.empty:
        return pd.DataFrame()

    per_run_rows: list[dict[str, Any]] = []
    group_cols = ["dataset", "model", "strategy", "strategy_folder", "seed"]
    for (ds, mdl, strat, folder, seed), grp in consolidated_df.groupby(group_cols, sort=False):
        ordered = grp.sort_values("labeled_count")
        budgets = ordered["target_budget_ratio"].to_numpy(dtype=np.float64)
        f1s = ordered["f1_score"].to_numpy(dtype=np.float64)
        accs = ordered["accuracy"].to_numpy(dtype=np.float64)
        span = float(budgets[-1] - budgets[0])
        aulc_f1 = float(np.trapezoid(f1s, budgets) / span) if span > 0.0 else float(f1s[0])
        aulc_acc = float(np.trapezoid(accs, budgets) / span) if span > 0.0 else float(accs[0])

        def _at_budget(target_b: float, col: str) -> float | None:
            match = ordered[np.isclose(ordered["target_budget_ratio"], target_b, atol=1e-6)]
            if match.empty:
                return None
            return float(match[col].iloc[0])

        per_run_rows.append(
            {
                "dataset": ds,
                "model": mdl,
                "strategy": strat,
                "strategy_folder": folder,
                "seed": int(seed),
                "num_rounds": int(len(ordered)),
                "aulc_macro_f1": aulc_f1,
                "aulc_accuracy": aulc_acc,
                "f1_at_05": _at_budget(0.05, "f1_score"),
                "f1_at_10": _at_budget(0.10, "f1_score"),
                "f1_at_25": _at_budget(0.25, "f1_score"),
                "f1_at_50": _at_budget(0.50, "f1_score"),
                "acc_at_10": _at_budget(0.10, "accuracy"),
                "acc_at_50": _at_budget(0.50, "accuracy"),
                "total_training_time": float(ordered["training_time"].sum()),
                "total_selection_time": float(ordered["selection_time"].sum()),
            }
        )

    per_run_df = pd.DataFrame(per_run_rows)

    summary_rows: list[dict[str, Any]] = []
    agg_cols = ["dataset", "model", "strategy", "strategy_folder"]
    for (ds, mdl, strat, folder), grp in per_run_df.groupby(agg_cols, sort=False):
        n_seeds = int(len(grp))
        ddof = 1 if n_seeds > 1 else 0
        row: dict[str, Any] = {
            "dataset": ds,
            "model": mdl,
            "strategy": strat,
            "strategy_folder": folder,
            "num_seeds": n_seeds,
        }
        for col in (
            "aulc_macro_f1",
            "aulc_accuracy",
            "f1_at_05",
            "f1_at_10",
            "f1_at_25",
            "f1_at_50",
            "acc_at_10",
            "acc_at_50",
            "total_training_time",
            "total_selection_time",
        ):
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            if vals.size > 0:
                row[f"{col}_mean"] = float(np.mean(vals))
                row[f"{col}_std"] = float(np.std(vals, ddof=ddof if vals.size > 1 else 0))
            else:
                row[f"{col}_mean"] = None
                row[f"{col}_std"] = None
        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def run_main_benchmark(
    config: Mapping[str, Any] | None = None,
    combos: Sequence[tuple[str, str]] = MAIN_BENCHMARK_COMBOS,
    strategies: Sequence[str] = MAIN_BENCHMARK_STRATEGIES,
    seeds: Sequence[int] | None = None,
    results_root: str | Path | None = None,
    root: str | Path | None = None,
    initial_labeled_ratio: float | None = None,
    target_budget_ratio: float | None = None,
    batch_ratio: float | None = None,
    force: bool = False,
    show_progress: bool = False,
    model_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the 560-run Phase 17 Main Benchmark in canonical dataset-model order."""
    cfg = _resolve_benchmark_config(config)
    manager = ExperimentManager(config=cfg, results_root=results_root, root=root)
    tables_dir = manager.results_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    all_specs = build_main_benchmark_specs(
        config=cfg,
        combos=combos,
        strategies=strategies,
        seeds=seeds,
        initial_labeled_ratio=initial_labeled_ratio,
        target_budget_ratio=target_budget_ratio,
        batch_ratio=batch_ratio,
    )

    t_global = time.perf_counter()
    block_reports: list[dict[str, Any]] = []
    total_executed = 0
    total_skipped = 0
    total_failed = 0

    for ds_name, model_name in combos:
        combo_specs = [
            s for s in all_specs if s.dataset == ds_name and s.model == model_name
        ]
        t_block = time.perf_counter()
        logger.info(
            "=== Main Benchmark block: %s + %s (%d runs) ===",
            ds_name,
            model_name,
            len(combo_specs),
        )
        res = manager.run_specs(
            specs=combo_specs,
            suite_name=f"main_{ds_name}_{model_name}",
            force=force,
            continue_on_error=True,
            show_progress=show_progress,
            consolidate=False,
            model_overrides=model_overrides,
        )
        block_wall = time.perf_counter() - t_block
        mem = get_memory_usage_mb()
        total_executed += res["executed_completed"]
        total_skipped += res["skipped_completed"]
        total_failed += res["failed"]

        block_report = {
            "dataset": ds_name,
            "model": model_name,
            "total_specs": res["total_specs"],
            "executed_completed": res["executed_completed"],
            "skipped_completed": res["skipped_completed"],
            "failed": res["failed"],
            "wall_time_s": block_wall,
            "peak_rss_mb": mem["peak_rss_mb"],
        }
        block_reports.append(block_report)
        logger.info(
            "Block finished [%s + %s]: exec=%d skip=%d fail=%d wall=%.1fs peak_rss=%.1fMB",
            ds_name,
            model_name,
            res["executed_completed"],
            res["skipped_completed"],
            res["failed"],
            block_wall,
            mem["peak_rss_mb"],
        )

    consolidation = manager.consolidate_results(
        specs=all_specs,
        output_csv=tables_dir / "main_benchmark_consolidated.csv",
        manifest_csv=tables_dir / "main_benchmark_manifest.csv",
    )

    summary_df = summarize_active_learning_runs(consolidation["dataframe"])
    summary_csv_path = tables_dir / "main_benchmark_summary.csv"
    _atomic_write_dataframe(summary_csv_path, summary_df)

    mem_final = get_memory_usage_mb()
    summary_payload = {
        "phase": 17,
        "description": "Main Active Learning Benchmark (2 datasets x 4 classifiers x 7 strategies x 10 seeds = 560 runs).",
        "config_frozen": bool(cfg.get("project", {}).get("config_frozen", False)),
        "total_expected_runs": len(all_specs),
        "completed_runs": consolidation["completed_runs"],
        "missing_or_incomplete_runs": consolidation["missing_or_incomplete_runs"],
        "executed_this_invocation": total_executed,
        "skipped_this_invocation": total_skipped,
        "failed_this_invocation": total_failed,
        "total_rows": consolidation["total_rows"],
        "wall_time_s": time.perf_counter() - t_global,
        "peak_rss_mb": mem_final["peak_rss_mb"],
        "block_reports": block_reports,
        "artifacts": {
            "consolidated_csv": consolidation["consolidated_csv"],
            "manifest_csv": consolidation["manifest_csv"],
            "summary_csv": str(summary_csv_path),
        },
    }
    summary_json_path = tables_dir / "main_benchmark_summary.json"
    _atomic_write_json(summary_json_path, summary_payload)

    return {
        "summary_df": summary_df,
        "summary": summary_payload,
        "consolidation": consolidation,
        "summary_csv_path": summary_csv_path,
        "summary_json_path": summary_json_path,
    }


if __name__ == "__main__":
    cfg = _resolve_benchmark_config(None)
    setup_logging_from_config(cfg, name="src.experiments.main_benchmark")
    output = run_main_benchmark(config=cfg, show_progress=True)
    cols = [
        "dataset",
        "model",
        "strategy",
        "num_seeds",
        "aulc_macro_f1_mean",
        "aulc_macro_f1_std",
        "f1_at_10_mean",
        "f1_at_50_mean",
        "total_training_time_mean",
        "total_selection_time_mean",
    ]
    print("\n=== MAIN BENCHMARK SUMMARY ===")
    print(output["summary_df"][cols].to_string(index=False))
    print(
        f"\nCompleted: {output['summary']['completed_runs']}/{output['summary']['total_expected_runs']} "
        f"| Wall: {output['summary']['wall_time_s']:.1f}s "
        f"| Peak RSS: {output['summary']['peak_rss_mb']:.1f} MiB"
    )
