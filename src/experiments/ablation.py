"""Phase 19 Ablation Study runner comparing the 4 components of Dynamic Hybrid."""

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

ABLATION_VARIANTS: tuple[str, ...] = (
    "entropy",
    "dynamic_diversity",
    "static_hybrid",
    "dynamic_hybrid",
)

ABLATION_LABELS: dict[str, str] = {
    "entropy": "Entropy Only",
    "dynamic_diversity": "Dynamic Diversity Only",
    "static_hybrid": "Entropy + Static Diversity (Static Hybrid)",
    "dynamic_hybrid": "Entropy + Dynamic Diversity (Dynamic Hybrid)",
}


def _ablation_variant_to_spec(
    dataset: str,
    model: str,
    variant: str,
    seed: int,
    config: Mapping[str, Any],
    hybrid_alpha: float = 0.50,
    reuse_alpha_zero_for_dynamic_diversity: bool = True,
    initial_labeled_ratio: float | None = None,
    target_budget_ratio: float | None = None,
    batch_ratio: float | None = None,
) -> tuple[ExperimentSpec, int | None]:
    """Map an ablation variant name to its canonical ExperimentSpec and reused phase.

    Reuses verified runs where mathematically identical:
    - ``entropy`` -> Phase 17 (``results/<ds>/<mdl>/entropy/``)
    - ``dynamic_hybrid`` (alpha=0.50) -> Phase 17 (``results/<ds>/<mdl>/dynamic_hybrid/``)
    - ``dynamic_diversity`` -> Phase 18 ``dynamic_hybrid_alpha_0.00`` when
      ``reuse_alpha_zero_for_dynamic_diversity=True`` (bit-exact subclass equivalence)
    - ``static_hybrid`` (alpha=0.50) -> Newly executed in Phase 19
    """
    norm_variant = variant.strip().lower()
    if norm_variant not in ABLATION_LABELS:
        raise ValueError(
            f"Unsupported ablation variant {variant!r}; expected one of {ABLATION_VARIANTS}."
        )

    if norm_variant == "entropy":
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
        return spec, 17

    if norm_variant == "dynamic_diversity":
        if reuse_alpha_zero_for_dynamic_diversity:
            spec = ExperimentSpec(
                dataset=dataset,
                model=model,
                strategy="dynamic_hybrid",
                seed=seed,
                alpha=0.0,
                initial_labeled_ratio=initial_labeled_ratio,
                target_budget_ratio=target_budget_ratio,
                batch_ratio=batch_ratio,
            ).normalized(config)
            return spec, 18
        spec = ExperimentSpec(
            dataset=dataset,
            model=model,
            strategy="dynamic_diversity",
            seed=seed,
            alpha=0.0,
            initial_labeled_ratio=initial_labeled_ratio,
            target_budget_ratio=target_budget_ratio,
            batch_ratio=batch_ratio,
        ).normalized(config)
        return spec, None

    if norm_variant == "static_hybrid":
        spec = ExperimentSpec(
            dataset=dataset,
            model=model,
            strategy="static_hybrid",
            seed=seed,
            alpha=float(hybrid_alpha),
            initial_labeled_ratio=initial_labeled_ratio,
            target_budget_ratio=target_budget_ratio,
            batch_ratio=batch_ratio,
        ).normalized(config)
        return spec, None

    # dynamic_hybrid
    reused_phase = 17 if np.isclose(hybrid_alpha, 0.50) else (
        18 if any(np.isclose(hybrid_alpha, a) for a in (0.0, 0.25, 0.75)) else None
    )
    spec = ExperimentSpec(
        dataset=dataset,
        model=model,
        strategy="dynamic_hybrid",
        seed=seed,
        alpha=float(hybrid_alpha),
        initial_labeled_ratio=initial_labeled_ratio,
        target_budget_ratio=target_budget_ratio,
        batch_ratio=batch_ratio,
    ).normalized(config)
    return spec, reused_phase


def build_ablation_specs(
    config: Mapping[str, Any],
    combos: Sequence[tuple[str, str]] = MAIN_BENCHMARK_COMBOS,
    variants: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    hybrid_alpha: float | None = None,
    reuse_alpha_zero_for_dynamic_diversity: bool = True,
    initial_labeled_ratio: float | None = None,
    target_budget_ratio: float | None = None,
    batch_ratio: float | None = None,
) -> list[dict[str, Any]]:
    """Build ordered ablation entries pairing each ExperimentSpec with its component label."""
    variant_list = [
        str(v).strip().lower()
        for v in (
            variants
            if variants is not None
            else config["strategies"].get("ablation", ABLATION_VARIANTS)
        )
    ]
    seed_list = [int(s) for s in (seeds if seeds is not None else config["project"]["seeds"])]
    alpha_val = (
        float(hybrid_alpha)
        if hybrid_alpha is not None
        else float(config["active_learning"]["alpha"])
    )

    entries: list[dict[str, Any]] = []
    for ds_name, model_name in combos:
        for variant in variant_list:
            for seed in seed_list:
                spec, reused_phase = _ablation_variant_to_spec(
                    dataset=ds_name,
                    model=model_name,
                    variant=variant,
                    seed=seed,
                    config=config,
                    hybrid_alpha=alpha_val,
                    reuse_alpha_zero_for_dynamic_diversity=reuse_alpha_zero_for_dynamic_diversity,
                    initial_labeled_ratio=initial_labeled_ratio,
                    target_budget_ratio=target_budget_ratio,
                    batch_ratio=batch_ratio,
                )
                entries.append(
                    {
                        "spec": spec,
                        "ablation_variant": variant,
                        "ablation_label": ABLATION_LABELS[variant],
                        "reused_from_phase": reused_phase,
                        "reused_from_prior_phase": reused_phase is not None,
                    }
                )
    return entries


def summarize_ablation_runs(
    consolidated_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Summarize consolidated ablation CSV per ``(dataset, model, ablation_variant)``."""
    if consolidated_df.empty:
        return pd.DataFrame(), []

    base_summary = summarize_active_learning_runs(consolidated_df)
    variant_map = (
        consolidated_df[
            [
                "dataset",
                "model",
                "strategy",
                "strategy_folder",
                "ablation_variant",
                "ablation_label",
                "reused_from_phase",
                "reused_from_prior_phase",
            ]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    summary_df = base_summary.merge(
        variant_map,
        on=["dataset", "model", "strategy", "strategy_folder"],
        how="left",
    )

    combo_order = {combo: idx for idx, combo in enumerate(MAIN_BENCHMARK_COMBOS)}
    variant_order = {v: idx for idx, v in enumerate(ABLATION_VARIANTS)}
    summary_df["_combo_rank"] = [
        combo_order.get((d, m), 999)
        for d, m in zip(summary_df["dataset"], summary_df["model"], strict=True)
    ]
    summary_df["_var_rank"] = [
        variant_order.get(v, 999) for v in summary_df["ablation_variant"]
    ]
    summary_df = (
        summary_df.sort_values(["_combo_rank", "dataset", "model", "_var_rank"])
        .drop(columns=["_combo_rank", "_var_rank"])
        .reset_index(drop=True)
    )

    front_cols = [
        "dataset",
        "model",
        "ablation_variant",
        "ablation_label",
        "strategy",
        "strategy_folder",
        "reused_from_phase",
        "reused_from_prior_phase",
        "num_seeds",
    ]
    other_cols = [c for c in summary_df.columns if c not in front_cols]
    summary_df = summary_df[front_cols + other_cols]

    component_effects: list[dict[str, Any]] = []
    for (ds_name, model_name), grp in summary_df.groupby(["dataset", "model"], sort=False):
        by_var = {str(r["ablation_variant"]): r for _, r in grp.iterrows()}

        def _val(var: str, col: str) -> float | None:
            row = by_var.get(var)
            if row is None or pd.isna(row[col]):
                return None
            return float(row[col])

        def _diff(v_a: str, v_b: str, col: str) -> float | None:
            a = _val(v_a, col)
            b = _val(v_b, col)
            return float(a - b) if (a is not None and b is not None) else None

        best_aulc_row = grp.loc[grp["aulc_macro_f1_mean"].idxmax()]
        best_f50_row = (
            grp.loc[grp["f1_at_50_mean"].idxmax()]
            if grp["f1_at_50_mean"].notna().any()
            else None
        )

        component_effects.append(
            {
                "dataset": str(ds_name),
                "model": str(model_name),
                "best_variant_by_aulc": str(best_aulc_row["ablation_variant"]),
                "best_aulc_macro_f1_mean": float(best_aulc_row["aulc_macro_f1_mean"]),
                "best_variant_by_f1_at_50": (
                    str(best_f50_row["ablation_variant"]) if best_f50_row is not None else None
                ),
                "best_f1_at_50_mean": (
                    float(best_f50_row["f1_at_50_mean"]) if best_f50_row is not None else None
                ),
                # Isolated component contributions (Macro F1 AULC & @50%)
                "dynamic_update_effect_aulc": _diff(
                    "dynamic_hybrid", "static_hybrid", "aulc_macro_f1_mean"
                ),
                "dynamic_update_effect_f1_at_10": _diff(
                    "dynamic_hybrid", "static_hybrid", "f1_at_10_mean"
                ),
                "dynamic_update_effect_f1_at_50": _diff(
                    "dynamic_hybrid", "static_hybrid", "f1_at_50_mean"
                ),
                "uncertainty_addition_effect_aulc": _diff(
                    "dynamic_hybrid", "dynamic_diversity", "aulc_macro_f1_mean"
                ),
                "diversity_addition_dynamic_vs_entropy_aulc": _diff(
                    "dynamic_hybrid", "entropy", "aulc_macro_f1_mean"
                ),
                "diversity_addition_static_vs_entropy_aulc": _diff(
                    "static_hybrid", "entropy", "aulc_macro_f1_mean"
                ),
                "selection_time_overhead_dynamic_minus_static_s": _diff(
                    "dynamic_hybrid", "static_hybrid", "total_selection_time_mean"
                ),
            }
        )

    return summary_df, component_effects


def run_ablation_study(
    config: Mapping[str, Any] | None = None,
    combos: Sequence[tuple[str, str]] = MAIN_BENCHMARK_COMBOS,
    variants: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    hybrid_alpha: float | None = None,
    reuse_alpha_zero_for_dynamic_diversity: bool = True,
    results_root: str | Path | None = None,
    root: str | Path | None = None,
    initial_labeled_ratio: float | None = None,
    target_budget_ratio: float | None = None,
    batch_ratio: float | None = None,
    force: bool = False,
    show_progress: bool = False,
    model_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute Phase 19 Ablation Study, reusing completed Phase 17/18 component runs."""
    cfg = _resolve_benchmark_config(config)
    manager = ExperimentManager(config=cfg, results_root=results_root, root=root)
    tables_dir = manager.results_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    entries = build_ablation_specs(
        config=cfg,
        combos=combos,
        variants=variants,
        seeds=seeds,
        hybrid_alpha=hybrid_alpha,
        reuse_alpha_zero_for_dynamic_diversity=reuse_alpha_zero_for_dynamic_diversity,
        initial_labeled_ratio=initial_labeled_ratio,
        target_budget_ratio=target_budget_ratio,
        batch_ratio=batch_ratio,
    )
    all_specs = [e["spec"] for e in entries]
    meta_by_id = {
        e["spec"].experiment_id: {
            "ablation_variant": e["ablation_variant"],
            "ablation_label": e["ablation_label"],
            "reused_from_phase": e["reused_from_phase"],
            "reused_from_prior_phase": e["reused_from_prior_phase"],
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
            "=== Ablation Study block: %s + %s (%d total specs) ===",
            ds_name,
            model_name,
            len(combo_specs),
        )
        res = manager.run_specs(
            specs=combo_specs,
            suite_name=f"ablation_{ds_name}_{model_name}",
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
            "Ablation block finished [%s + %s]: exec=%d skip=%d fail=%d wall=%.1fs peak_rss=%.1fMB",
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
        output_csv=None,
        manifest_csv=None,
    )

    cons_df = consolidation["dataframe"].copy()
    if not cons_df.empty:
        for col in (
            "ablation_variant",
            "ablation_label",
            "reused_from_phase",
            "reused_from_prior_phase",
        ):
            cons_df[col] = cons_df["experiment_id"].map(lambda eid, c=col: meta_by_id[eid][c])

    manifest_df = consolidation["manifest"].copy()
    if not manifest_df.empty:
        for col in (
            "ablation_variant",
            "ablation_label",
            "reused_from_phase",
            "reused_from_prior_phase",
        ):
            manifest_df[col] = manifest_df["experiment_id"].map(
                lambda eid, c=col: meta_by_id[eid][c]
            )

    cons_csv_path = tables_dir / "ablation_consolidated.csv"
    manifest_csv_path = tables_dir / "ablation_manifest.csv"
    _atomic_write_dataframe(cons_csv_path, cons_df)
    _atomic_write_dataframe(manifest_csv_path, manifest_df)

    summary_df, component_effects = summarize_ablation_runs(cons_df)
    summary_csv_path = tables_dir / "ablation_summary.csv"
    _atomic_write_dataframe(summary_csv_path, summary_df)

    mem_final = get_memory_usage_mb()
    reused_expected = sum(1 for e in entries if e["reused_from_prior_phase"])
    new_expected = len(entries) - reused_expected

    summary_payload = {
        "phase": 19,
        "description": (
            "Ablation Study comparing Entropy, Dynamic Diversity, Static Hybrid, and "
            "Dynamic Hybrid across 2 datasets x 4 classifiers x 10 seeds (320 runs)."
        ),
        "config_frozen": bool(cfg.get("project", {}).get("config_frozen", False)),
        "variants": list(
            variants
            if variants is not None
            else cfg["strategies"].get("ablation", ABLATION_VARIANTS)
        ),
        "hybrid_alpha": (
            float(hybrid_alpha)
            if hybrid_alpha is not None
            else float(cfg["active_learning"]["alpha"])
        ),
        "reuse_alpha_zero_for_dynamic_diversity": bool(
            reuse_alpha_zero_for_dynamic_diversity
        ),
        "total_expected_runs": len(all_specs),
        "expected_new_runs": new_expected,
        "expected_reused_runs": reused_expected,
        "completed_runs": consolidation["completed_runs"],
        "missing_or_incomplete_runs": consolidation["missing_or_incomplete_runs"],
        "executed_this_invocation": total_executed,
        "skipped_this_invocation": total_skipped,
        "failed_this_invocation": total_failed,
        "total_rows": int(len(cons_df)),
        "wall_time_s": time.perf_counter() - t_global,
        "peak_rss_mb": mem_final["peak_rss_mb"],
        "block_reports": block_reports,
        "component_effects": component_effects,
        "artifacts": {
            "consolidated_csv": str(cons_csv_path),
            "manifest_csv": str(manifest_csv_path),
            "summary_csv": str(summary_csv_path),
        },
    }
    summary_json_path = tables_dir / "ablation_summary.json"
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
    setup_logging_from_config(cfg, name="src.experiments.ablation")
    output = run_ablation_study(config=cfg, show_progress=True)
    cols = [
        "dataset",
        "model",
        "ablation_variant",
        "strategy_folder",
        "reused_from_phase",
        "num_seeds",
        "aulc_macro_f1_mean",
        "aulc_macro_f1_std",
        "f1_at_10_mean",
        "f1_at_50_mean",
        "total_selection_time_mean",
    ]
    print("\n=== PHASE 19 ABLATION STUDY SUMMARY ===")
    print(output["summary_df"][cols].to_string(index=False))
    print(
        f"\nCompleted: {output['summary']['completed_runs']}/{output['summary']['total_expected_runs']} "
        f"(exec={output['summary']['executed_this_invocation']}, "
        f"skip/reused={output['summary']['skipped_this_invocation']}) "
        f"| Wall: {output['summary']['wall_time_s']:.1f}s "
        f"| Peak RSS: {output['summary']['peak_rss_mb']:.1f} MiB"
    )
