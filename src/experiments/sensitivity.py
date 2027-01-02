"""Phase 18 Sensitivity Analysis runner (alpha in {0.0, 0.25, 0.50, 0.75, 1.0})."""

from __future__ import annotations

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
from src.experiments.main_benchmark import (
    MAIN_BENCHMARK_COMBOS,
    summarize_active_learning_runs,
)
from src.experiments.pilot import get_memory_usage_mb
from src.utils.logging_utils import setup_logging_from_config

logger = logging.getLogger(__name__)

DEFAULT_ALPHA_GRID: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0)


def _alpha_to_spec(
    dataset: str,
    model: str,
    alpha: float,
    seed: int,
    config: Mapping[str, Any],
    reuse_entropy_for_alpha_one: bool = True,
    initial_labeled_ratio: float | None = None,
    target_budget_ratio: float | None = None,
    batch_ratio: float | None = None,
) -> tuple[ExperimentSpec, bool]:
    """Map an alpha grid value to its canonical ExperimentSpec and reuse flag.

    Phase 18 reuses already computed ``alpha=0.50`` (``dynamic_hybrid``) and
    ``alpha=1.00`` (``entropy``) runs from Phase 17.
    """
    alpha_val = float(alpha)
    if not (0.0 <= alpha_val <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha_val}.")

    if reuse_entropy_for_alpha_one and np.isclose(alpha_val, 1.0):
        spec = ExperimentSpec(
            dataset=dataset,
            model=model,
            strategy="entropy",
            seed=seed,
            alpha=None,
            initial_labeled_ratio=initial_labeled_ratio,
            target_budget_ratio=target_budget_ratio,
            batch_ratio=batch_ratio,
        ).normalized(config)
        return spec, True

    reused = bool(np.isclose(alpha_val, 0.50))
    spec = ExperimentSpec(
        dataset=dataset,
        model=model,
        strategy="dynamic_hybrid",
        seed=seed,
        alpha=alpha_val,
        initial_labeled_ratio=initial_labeled_ratio,
        target_budget_ratio=target_budget_ratio,
        batch_ratio=batch_ratio,
    ).normalized(config)
    return spec, reused


def build_sensitivity_specs(
    config: Mapping[str, Any],
    combos: Sequence[tuple[str, str]] = MAIN_BENCHMARK_COMBOS,
    alphas: Sequence[float] | None = None,
    seeds: Sequence[int] | None = None,
    reuse_entropy_for_alpha_one: bool = True,
    initial_labeled_ratio: float | None = None,
    target_budget_ratio: float | None = None,
    batch_ratio: float | None = None,
) -> list[dict[str, Any]]:
    """Build ordered sensitivity entries pairing each ExperimentSpec with its alpha."""
    alpha_list = [
        float(a)
        for a in (
            alphas
            if alphas is not None
            else config["active_learning"].get("alpha_grid", DEFAULT_ALPHA_GRID)
        )
    ]
    seed_list = [int(s) for s in (seeds if seeds is not None else config["project"]["seeds"])]

    entries: list[dict[str, Any]] = []
    for ds_name, model_name in combos:
        for alpha_val in alpha_list:
            for seed in seed_list:
                spec, reused_expected = _alpha_to_spec(
                    dataset=ds_name,
                    model=model_name,
                    alpha=alpha_val,
                    seed=seed,
                    config=config,
                    reuse_entropy_for_alpha_one=reuse_entropy_for_alpha_one,
                    initial_labeled_ratio=initial_labeled_ratio,
                    target_budget_ratio=target_budget_ratio,
                    batch_ratio=batch_ratio,
                )
                entries.append(
                    {
                        "spec": spec,
                        "sensitivity_alpha": alpha_val,
                        "reused_from_main_benchmark": reused_expected,
                    }
                )
    return entries


def summarize_sensitivity_runs(
    consolidated_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Summarize consolidated sensitivity CSV per ``(dataset, model, sensitivity_alpha)``."""
    if consolidated_df.empty:
        return pd.DataFrame(), []

    base_summary = summarize_active_learning_runs(consolidated_df)
    alpha_map = (
        consolidated_df[
            [
                "dataset",
                "model",
                "strategy",
                "strategy_folder",
                "sensitivity_alpha",
                "reused_from_main_benchmark",
            ]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    summary_df = base_summary.merge(
        alpha_map,
        on=["dataset", "model", "strategy", "strategy_folder"],
        how="left",
    )

    # Reorder columns cleanly and sort by canonical combo order + alpha ascending
    combo_order = {combo: idx for idx, combo in enumerate(MAIN_BENCHMARK_COMBOS)}
    summary_df["_combo_rank"] = [
        combo_order.get((d, m), 999)
        for d, m in zip(summary_df["dataset"], summary_df["model"], strict=True)
    ]
    summary_df = (
        summary_df.sort_values(["_combo_rank", "dataset", "model", "sensitivity_alpha"])
        .drop(columns=["_combo_rank"])
        .reset_index(drop=True)
    )

    front_cols = [
        "dataset",
        "model",
        "sensitivity_alpha",
        "strategy",
        "strategy_folder",
        "reused_from_main_benchmark",
        "num_seeds",
    ]
    other_cols = [c for c in summary_df.columns if c not in front_cols]
    summary_df = summary_df[front_cols + other_cols]

    best_alpha_report: list[dict[str, Any]] = []
    for (ds_name, model_name), grp in summary_df.groupby(["dataset", "model"], sort=False):
        best_aulc_row = grp.loc[grp["aulc_macro_f1_mean"].idxmax()]
        best_f10_row = grp.loc[grp["f1_at_10_mean"].idxmax()] if grp["f1_at_10_mean"].notna().any() else None
        best_f50_row = grp.loc[grp["f1_at_50_mean"].idxmax()] if grp["f1_at_50_mean"].notna().any() else None

        a050 = grp[np.isclose(grp["sensitivity_alpha"], 0.50)]
        a100 = grp[np.isclose(grp["sensitivity_alpha"], 1.00)]
        aulc_050 = float(a050["aulc_macro_f1_mean"].iloc[0]) if not a050.empty else None
        aulc_100 = float(a100["aulc_macro_f1_mean"].iloc[0]) if not a100.empty else None

        best_aulc = float(best_aulc_row["aulc_macro_f1_mean"])
        best_alpha_report.append(
            {
                "dataset": str(ds_name),
                "model": str(model_name),
                "best_alpha_by_aulc": float(best_aulc_row["sensitivity_alpha"]),
                "best_aulc_macro_f1_mean": best_aulc,
                "best_aulc_macro_f1_std": float(best_aulc_row["aulc_macro_f1_std"]),
                "delta_vs_alpha_050": (
                    float(best_aulc - aulc_050) if aulc_050 is not None else None
                ),
                "delta_vs_alpha_100": (
                    float(best_aulc - aulc_100) if aulc_100 is not None else None
                ),
                "best_alpha_by_f1_at_10": (
                    float(best_f10_row["sensitivity_alpha"]) if best_f10_row is not None else None
                ),
                "best_f1_at_10_mean": (
                    float(best_f10_row["f1_at_10_mean"]) if best_f10_row is not None else None
                ),
                "best_alpha_by_f1_at_50": (
                    float(best_f50_row["sensitivity_alpha"]) if best_f50_row is not None else None
                ),
                "best_f1_at_50_mean": (
                    float(best_f50_row["f1_at_50_mean"]) if best_f50_row is not None else None
                ),
            }
        )

    return summary_df, best_alpha_report


def run_sensitivity_analysis(
    config: Mapping[str, Any] | None = None,
    combos: Sequence[tuple[str, str]] = MAIN_BENCHMARK_COMBOS,
    alphas: Sequence[float] | None = None,
    seeds: Sequence[int] | None = None,
    results_root: str | Path | None = None,
    root: str | Path | None = None,
    reuse_entropy_for_alpha_one: bool = True,
    initial_labeled_ratio: float | None = None,
    target_budget_ratio: float | None = None,
    batch_ratio: float | None = None,
    force: bool = False,
    show_progress: bool = False,
    model_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute Phase 18 alpha sensitivity analysis, reusing alpha=0.50 & Entropy runs."""
    cfg = _resolve_benchmark_config(config)
    manager = ExperimentManager(config=cfg, results_root=results_root, root=root)
    tables_dir = manager.results_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    entries = build_sensitivity_specs(
        config=cfg,
        combos=combos,
        alphas=alphas,
        seeds=seeds,
        reuse_entropy_for_alpha_one=reuse_entropy_for_alpha_one,
        initial_labeled_ratio=initial_labeled_ratio,
        target_budget_ratio=target_budget_ratio,
        batch_ratio=batch_ratio,
    )
    all_specs = [e["spec"] for e in entries]
    meta_by_id = {
        e["spec"].experiment_id: {
            "sensitivity_alpha": e["sensitivity_alpha"],
            "reused_from_main_benchmark": e["reused_from_main_benchmark"],
        }
        for e in entries
    }

    t_global = time.perf_counter()
    block_reports: list[dict[str, Any]] = []
    total_executed = 0
    total_skipped = 0
    total_failed = 0

    for ds_name, model_name in combos:
        combo_specs = [
            e["spec"]
            for e in entries
            if e["spec"].dataset == ds_name and e["spec"].model == model_name
        ]
        t_block = time.perf_counter()
        logger.info(
            "=== Sensitivity Analysis block: %s + %s (%d total specs) ===",
            ds_name,
            model_name,
            len(combo_specs),
        )
        res = manager.run_specs(
            specs=combo_specs,
            suite_name=f"sens_{ds_name}_{model_name}",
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

        block_reports.append(
            {
                "dataset": ds_name,
                "model": model_name,
                "total_specs": res["total_specs"],
                "executed_completed": res["executed_completed"],
                "skipped_completed": res["skipped_completed"],
                "failed": res["failed"],
                "wall_time_s": block_wall,
                "peak_rss_mb": mem["peak_rss_mb"],
            }
        )
        logger.info(
            "Sensitivity block finished [%s + %s]: exec=%d skip=%d fail=%d wall=%.1fs peak_rss=%.1fMB",
            ds_name,
            model_name,
            res["executed_completed"],
            res["skipped_completed"],
            res["failed"],
            block_wall,
            mem["peak_rss_mb"],
        )

    # Consolidate without writing first so we can attach sensitivity_alpha metadata cleanly
    consolidation = manager.consolidate_results(
        specs=all_specs,
        output_csv=None,
        manifest_csv=None,
    )

    cons_df = consolidation["dataframe"].copy()
    if not cons_df.empty:
        cons_df["sensitivity_alpha"] = cons_df["experiment_id"].map(
            lambda eid: meta_by_id[eid]["sensitivity_alpha"]
        )
        cons_df["reused_from_main_benchmark"] = cons_df["experiment_id"].map(
            lambda eid: meta_by_id[eid]["reused_from_main_benchmark"]
        )

    manifest_df = consolidation["manifest"].copy()
    if not manifest_df.empty:
        manifest_df["sensitivity_alpha"] = manifest_df["experiment_id"].map(
            lambda eid: meta_by_id[eid]["sensitivity_alpha"]
        )
        manifest_df["reused_from_main_benchmark"] = manifest_df["experiment_id"].map(
            lambda eid: meta_by_id[eid]["reused_from_main_benchmark"]
        )

    cons_csv_path = tables_dir / "sensitivity_consolidated.csv"
    manifest_csv_path = tables_dir / "sensitivity_manifest.csv"
    _atomic_write_dataframe(cons_csv_path, cons_df)
    _atomic_write_dataframe(manifest_csv_path, manifest_df)

    summary_df, best_alpha_report = summarize_sensitivity_runs(cons_df)
    summary_csv_path = tables_dir / "sensitivity_summary.csv"
    _atomic_write_dataframe(summary_csv_path, summary_df)

    mem_final = get_memory_usage_mb()
    alpha_values_used = sorted({float(e["sensitivity_alpha"]) for e in entries})
    reused_spec_count = sum(1 for e in entries if e["reused_from_main_benchmark"])
    new_spec_count = len(entries) - reused_spec_count

    summary_payload = {
        "phase": 18,
        "description": (
            "Alpha Sensitivity Analysis for Dynamic Hybrid "
            "(alpha in {0.0, 0.25, 0.50, 0.75, 1.0}; reusing alpha=0.50 and Entropy from Phase 17)."
        ),
        "config_frozen": bool(cfg.get("project", {}).get("config_frozen", False)),
        "alpha_grid": alpha_values_used,
        "reuse_entropy_for_alpha_one": bool(reuse_entropy_for_alpha_one),
        "total_expected_runs": len(all_specs),
        "expected_new_runs": new_spec_count,
        "expected_reused_runs": reused_spec_count,
        "completed_runs": consolidation["completed_runs"],
        "missing_or_incomplete_runs": consolidation["missing_or_incomplete_runs"],
        "executed_this_invocation": total_executed,
        "skipped_this_invocation": total_skipped,
        "failed_this_invocation": total_failed,
        "total_rows": int(len(cons_df)),
        "wall_time_s": time.perf_counter() - t_global,
        "peak_rss_mb": mem_final["peak_rss_mb"],
        "block_reports": block_reports,
        "best_alpha_by_combo": best_alpha_report,
        "artifacts": {
            "consolidated_csv": str(cons_csv_path),
            "manifest_csv": str(manifest_csv_path),
            "summary_csv": str(summary_csv_path),
        },
    }
    summary_json_path = tables_dir / "sensitivity_summary.json"
    _atomic_write_json(summary_json_path, summary_payload)

    return {
        "summary_df": summary_df,
        "summary": summary_payload,
        "consolidated_df": cons_df,
        "manifest_df": manifest_df,
        "summary_csv_path": summary_csv_path,
        "summary_json_path": summary_json_path,
    }


if __name__ == "__main__":
    cfg = _resolve_benchmark_config(None)
    setup_logging_from_config(cfg, name="src.experiments.sensitivity")
    output = run_sensitivity_analysis(config=cfg, show_progress=True)
    cols = [
        "dataset",
        "model",
        "sensitivity_alpha",
        "strategy_folder",
        "reused_from_main_benchmark",
        "num_seeds",
        "aulc_macro_f1_mean",
        "aulc_macro_f1_std",
        "f1_at_10_mean",
        "f1_at_50_mean",
        "total_selection_time_mean",
    ]
    print("\n=== PHASE 18 SENSITIVITY ANALYSIS SUMMARY ===")
    print(output["summary_df"][cols].to_string(index=False))
    print(
        f"\nCompleted: {output['summary']['completed_runs']}/{output['summary']['total_expected_runs']} "
        f"(exec={output['summary']['executed_this_invocation']}, "
        f"skip/reused={output['summary']['skipped_this_invocation']}) "
        f"| Wall: {output['summary']['wall_time_s']:.1f}s "
        f"| Peak RSS: {output['summary']['peak_rss_mb']:.1f} MiB"
    )
