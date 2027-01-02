"""Phase 20 Result Processing: consolidation, auditing, AULC, timings, class & batch redundancy analysis."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.experiments.ablation import build_ablation_specs
from src.experiments.experiment_manager import (
    ExperimentManager,
    ExperimentSpec,
    _atomic_write_dataframe,
    _atomic_write_json,
)
from src.experiments.full_supervised import _resolve_benchmark_config
from src.experiments.main_benchmark import (
    MAIN_BENCHMARK_COMBOS,
    build_main_benchmark_specs,
)
from src.experiments.pilot import load_preprocessed_for_pilot
from src.experiments.sensitivity import build_sensitivity_specs
from src.utils.logging_utils import setup_logging_from_config

logger = logging.getLogger(__name__)

CANONICAL_STRATEGY_ORDER: tuple[str, ...] = (
    "random",
    "least_confidence",
    "margin",
    "entropy",
    "static_diversity",
    "qbc",
    "dynamic_hybrid_alpha_0.00",
    "dynamic_hybrid_alpha_0.25",
    "static_hybrid",
    "dynamic_hybrid",
    "dynamic_hybrid_alpha_0.75",
)


def _parse_semicolon_ints(value: Any) -> list[int]:
    """Parse semicolon-delimited integer list stored in per-round metrics.csv."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    return [int(tok) for tok in text.split(";") if tok.strip()]


def collect_expected_experiment_registry(
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Collect canonical specs for Main Benchmark (560), Sensitivity (400), Ablation (320), and unique union (880)."""
    main_specs = build_main_benchmark_specs(config)
    sens_entries = build_sensitivity_specs(config)
    abl_entries = build_ablation_specs(config)

    sens_specs = [e["spec"] for e in sens_entries]
    abl_specs = [e["spec"] for e in abl_entries]

    unique_by_id: dict[str, ExperimentSpec] = {}
    suites_by_id: dict[str, set[str]] = {}

    for suite_name, spec_list in (
        ("main_benchmark", main_specs),
        ("sensitivity", sens_specs),
        ("ablation", abl_specs),
    ):
        for spec in spec_list:
            eid = spec.experiment_id
            unique_by_id.setdefault(eid, spec)
            suites_by_id.setdefault(eid, set()).add(suite_name)

    combo_rank = {combo: idx for idx, combo in enumerate(MAIN_BENCHMARK_COMBOS)}
    strat_rank = {s: idx for idx, s in enumerate(CANONICAL_STRATEGY_ORDER)}
    unique_specs = sorted(
        unique_by_id.values(),
        key=lambda s: (
            combo_rank.get((s.dataset, s.model), 999),
            strat_rank.get(s.strategy_folder, 999),
            s.strategy_folder,
            s.seed,
        ),
    )

    return {
        "main_benchmark": main_specs,
        "sensitivity": sens_specs,
        "ablation": abl_specs,
        "unique_specs": unique_specs,
        "suites_by_id": {eid: sorted(v) for eid, v in suites_by_id.items()},
    }


def audit_and_consolidate_experiments(
    manager: ExperimentManager,
    specs: Sequence[ExperimentSpec],
    full_supervised_runs_path: Path | None = None,
    expected_full_supervised_runs: int = 80,
) -> dict[str, Any]:
    """Audit every expected AL run & Full Supervised table, merging verified per-run CSVs."""
    frames: list[pd.DataFrame] = []
    missing_ids: list[str] = []
    incomplete_ids: list[str] = []
    failed_ids: list[str] = []
    data_integrity_issues: list[str] = []

    expected_rounds_cache: dict[tuple[str, int, float, float, float], int] = {}

    for raw_spec in specs:
        norm = raw_spec.normalized(manager.config)
        cache_key = (
            norm.dataset,
            norm.seed,
            float(norm.initial_labeled_ratio or 0.05),
            float(norm.target_budget_ratio or 0.50),
            float(norm.batch_ratio or 0.01),
        )
        if cache_key not in expected_rounds_cache:
            ds_obj = manager._get_dataset(norm.dataset)
            expected_rounds_cache[cache_key] = manager._expected_rounds(norm, ds_obj)
        expected_rounds = expected_rounds_cache[cache_key]

        state, _ = manager.inspect_status(norm, expected_rounds=expected_rounds)
        if state == "missing":
            missing_ids.append(norm.experiment_id)
            continue
        if state == "failed":
            failed_ids.append(norm.experiment_id)
            continue
        if state != "completed":
            incomplete_ids.append(norm.experiment_id)
            continue

        run_dir = manager.get_run_dir(norm)
        df = pd.read_csv(run_dir / "metrics.csv")
        if df[["accuracy", "precision", "recall", "f1_score"]].isna().any().any():
            data_integrity_issues.append(f"NaN metrics in {norm.experiment_id}")
            incomplete_ids.append(norm.experiment_id)
            continue

        # Check acquired index uniqueness within the run
        acquired_all: list[int] = []
        for raw_val in df["acquired_indices"]:
            acquired_all.extend(_parse_semicolon_ints(raw_val))
        if len(acquired_all) != len(set(acquired_all)):
            data_integrity_issues.append(f"Duplicate acquired indices in {norm.experiment_id}")

        frames.append(df)

    consolidated_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    # Audit Full Supervised reference CSV if provided
    fs_audit: dict[str, Any] = {
        "checked": False,
        "path": str(full_supervised_runs_path) if full_supervised_runs_path else None,
        "expected_runs": expected_full_supervised_runs,
        "found_runs": 0,
        "missing_runs": expected_full_supervised_runs,
        "all_complete": False,
    }
    fs_df = pd.DataFrame()
    if full_supervised_runs_path is not None and full_supervised_runs_path.is_file():
        fs_df = pd.read_csv(full_supervised_runs_path)
        found = int(len(fs_df))
        fs_audit = {
            "checked": True,
            "path": str(full_supervised_runs_path),
            "expected_runs": expected_full_supervised_runs,
            "found_runs": found,
            "missing_runs": max(0, expected_full_supervised_runs - found),
            "all_complete": found == expected_full_supervised_runs
            and bool(fs_df[["accuracy", "f1_score"]].notna().all().all()),
        }

    audit_report = {
        "expected_unique_al_runs": len(specs),
        "completed_unique_al_runs": len(frames),
        "missing_runs_count": len(missing_ids),
        "incomplete_runs_count": len(incomplete_ids),
        "failed_runs_count": len(failed_ids),
        "missing_experiment_ids": missing_ids,
        "incomplete_experiment_ids": incomplete_ids,
        "failed_experiment_ids": failed_ids,
        "data_integrity_issues": data_integrity_issues,
        "total_al_round_rows": int(len(consolidated_df)),
        "full_supervised_audit": fs_audit,
        "all_complete": (
            len(frames) == len(specs)
            and len(missing_ids) == 0
            and len(incomplete_ids) == 0
            and len(failed_ids) == 0
            and len(data_integrity_issues) == 0
            and (fs_audit["all_complete"] if full_supervised_runs_path is not None else True)
        ),
    }

    return {
        "consolidated_df": consolidated_df,
        "full_supervised_df": fs_df,
        "audit": audit_report,
    }


def compute_per_run_metrics(
    consolidated_df: pd.DataFrame,
    full_supervised_df: pd.DataFrame | None = None,
    suites_by_id: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Compute per-run AULC, budget milestones, timings, and ratio to Full Supervised."""
    if consolidated_df.empty:
        return pd.DataFrame()

    # Build lookup for Full Supervised Macro F1 and Accuracy by (dataset, model, seed) & mean
    fs_by_seed: dict[tuple[str, str, int], dict[str, float]] = {}
    fs_mean: dict[tuple[str, str], dict[str, float]] = {}
    if full_supervised_df is not None and not full_supervised_df.empty:
        for _, row in full_supervised_df.iterrows():
            fs_by_seed[(str(row["dataset"]), str(row["model"]), int(row["seed"]))] = {
                "f1_score": float(row["f1_score"]),
                "accuracy": float(row["accuracy"]),
            }
        for (ds, mdl), grp in full_supervised_df.groupby(["dataset", "model"]):
            fs_mean[(str(ds), str(mdl))] = {
                "f1_score": float(grp["f1_score"].mean()),
                "accuracy": float(grp["accuracy"].mean()),
            }

    rows: list[dict[str, Any]] = []
    group_cols = [
        "experiment_id",
        "dataset",
        "model",
        "strategy",
        "strategy_folder",
        "seed",
    ]
    for (eid, ds, mdl, strat, folder, seed), grp in consolidated_df.groupby(
        group_cols, sort=False
    ):
        ordered = grp.sort_values("labeled_count")
        budgets = ordered["target_budget_ratio"].to_numpy(dtype=np.float64)
        f1s = ordered["f1_score"].to_numpy(dtype=np.float64)
        accs = ordered["accuracy"].to_numpy(dtype=np.float64)
        precs = ordered["precision"].to_numpy(dtype=np.float64)
        recs = ordered["recall"].to_numpy(dtype=np.float64)
        span = float(budgets[-1] - budgets[0])

        def _aulc(arr: np.ndarray) -> float:
            return float(np.trapezoid(arr, budgets) / span) if span > 0.0 else float(arr[0])

        def _at_budget(target_b: float, col: str) -> float | None:
            m = ordered[np.isclose(ordered["target_budget_ratio"], target_b, atol=1e-6)]
            return float(m[col].iloc[0]) if not m.empty else None

        fs_ref = fs_by_seed.get((str(ds), str(mdl), int(seed))) or fs_mean.get(
            (str(ds), str(mdl))
        )
        fs_f1 = fs_ref["f1_score"] if fs_ref is not None else None
        fs_acc = fs_ref["accuracy"] if fs_ref is not None else None

        f1_10 = _at_budget(0.10, "f1_score")
        f1_25 = _at_budget(0.25, "f1_score")
        f1_50 = _at_budget(0.50, "f1_score")
        acc_10 = _at_budget(0.10, "accuracy")
        acc_50 = _at_budget(0.50, "accuracy")

        # Minimum budget ratio reaching >= 95% and >= 98% of full-supervised Macro F1
        min_budget_95: float | None = None
        min_budget_98: float | None = None
        if fs_f1 is not None and fs_f1 > 0.0:
            hit95 = budgets[f1s >= 0.95 * fs_f1]
            hit98 = budgets[f1s >= 0.98 * fs_f1]
            if hit95.size > 0:
                min_budget_95 = float(hit95[0])
            if hit98.size > 0:
                min_budget_98 = float(hit98[0])

        alpha_vals = ordered["alpha"].dropna().unique()
        alpha_val = float(alpha_vals[0]) if alpha_vals.size > 0 else None

        num_rounds = int(len(ordered))
        num_selection_steps = int((ordered["batch_size_acquired"] > 0).sum())
        total_train = float(ordered["training_time"].sum())
        total_sel = float(ordered["selection_time"].sum())
        total_inf = float(ordered["inference_time"].sum())

        suites = ",".join(suites_by_id.get(str(eid), [])) if suites_by_id else ""

        rows.append(
            {
                "experiment_id": str(eid),
                "suites": suites,
                "dataset": str(ds),
                "model": str(mdl),
                "strategy": str(strat),
                "strategy_folder": str(folder),
                "alpha": alpha_val,
                "seed": int(seed),
                "num_rounds": num_rounds,
                "num_selection_steps": num_selection_steps,
                "aulc_macro_f1": _aulc(f1s),
                "aulc_accuracy": _aulc(accs),
                "aulc_precision": _aulc(precs),
                "aulc_recall": _aulc(recs),
                "f1_at_05": _at_budget(0.05, "f1_score"),
                "f1_at_10": f1_10,
                "f1_at_25": f1_25,
                "f1_at_50": f1_50,
                "acc_at_10": acc_10,
                "acc_at_50": acc_50,
                "full_supervised_f1": fs_f1,
                "full_supervised_acc": fs_acc,
                "f1_at_10_to_full_ratio": (
                    float(f1_10 / fs_f1)
                    if (f1_10 is not None and fs_f1 is not None and fs_f1 > 0.0)
                    else None
                ),
                "f1_at_25_to_full_ratio": (
                    float(f1_25 / fs_f1)
                    if (f1_25 is not None and fs_f1 is not None and fs_f1 > 0.0)
                    else None
                ),
                "f1_at_50_to_full_ratio": (
                    float(f1_50 / fs_f1)
                    if (f1_50 is not None and fs_f1 is not None and fs_f1 > 0.0)
                    else None
                ),
                "acc_at_10_to_full_ratio": (
                    float(acc_10 / fs_acc)
                    if (acc_10 is not None and fs_acc is not None and fs_acc > 0.0)
                    else None
                ),
                "min_budget_95pct_full_f1": min_budget_95,
                "min_budget_98pct_full_f1": min_budget_98,
                "total_training_time": total_train,
                "mean_training_time_per_round": total_train / max(num_rounds, 1),
                "total_selection_time": total_sel,
                "mean_selection_time_per_step": total_sel / max(num_selection_steps, 1),
                "total_inference_time": total_inf,
                "total_compute_time": total_train + total_sel + total_inf,
            }
        )

    df = pd.DataFrame(rows)
    return _sort_canonical(df, extra_cols=["seed"])


def _sort_canonical(df: pd.DataFrame, extra_cols: Sequence[str] = ()) -> pd.DataFrame:
    if df.empty:
        return df
    combo_rank = {combo: idx for idx, combo in enumerate(MAIN_BENCHMARK_COMBOS)}
    strat_rank = {s: idx for idx, s in enumerate(CANONICAL_STRATEGY_ORDER)}
    out = df.copy()
    out["_combo_rank"] = [
        combo_rank.get((str(d), str(m)), 999)
        for d, m in zip(out["dataset"], out["model"], strict=True)
    ]
    out["_strat_rank"] = [strat_rank.get(str(s), 999) for s in out["strategy_folder"]]
    sort_cols = ["_combo_rank", "dataset", "model", "_strat_rank", "strategy_folder", *extra_cols]
    return out.sort_values(sort_cols).drop(columns=["_combo_rank", "_strat_rank"]).reset_index(drop=True)


def compute_budget_curves(consolidated_df: pd.DataFrame) -> pd.DataFrame:
    """Group by (dataset, model, strategy_folder, budget) across seeds -> Mean & Std per budget."""
    if consolidated_df.empty:
        return pd.DataFrame()

    group_cols = [
        "dataset",
        "model",
        "strategy",
        "strategy_folder",
        "round",
        "target_budget_ratio",
        "is_reporting_budget",
    ]
    metric_cols = (
        "labeled_count",
        "labeled_ratio",
        "f1_score",
        "accuracy",
        "precision",
        "recall",
        "training_time",
        "selection_time",
        "inference_time",
        "entropy_mean",
        "diversity_mean",
    )

    rows: list[dict[str, Any]] = []
    for key, grp in consolidated_df.groupby(group_cols, sort=False):
        ds, mdl, strat, folder, rnd, budget, is_rep = key
        n = int(len(grp))
        ddof = 1 if n > 1 else 0
        row: dict[str, Any] = {
            "dataset": str(ds),
            "model": str(mdl),
            "strategy": str(strat),
            "strategy_folder": str(folder),
            "round": int(rnd),
            "target_budget_ratio": float(budget),
            "is_reporting_budget": bool(is_rep),
            "num_seeds": n,
        }
        for col in metric_cols:
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            if vals.size > 0:
                row[f"{col}_mean"] = float(np.mean(vals))
                row[f"{col}_std"] = float(np.std(vals, ddof=ddof if vals.size > 1 else 0))
            else:
                row[f"{col}_mean"] = None
                row[f"{col}_std"] = None
        rows.append(row)

    return _sort_canonical(pd.DataFrame(rows), extra_cols=["round"])


def summarize_per_strategy(per_run_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 10-seed Mean & Std per (dataset, model, strategy_folder)."""
    if per_run_df.empty:
        return pd.DataFrame()

    agg_cols = (
        "aulc_macro_f1",
        "aulc_accuracy",
        "aulc_precision",
        "aulc_recall",
        "f1_at_05",
        "f1_at_10",
        "f1_at_25",
        "f1_at_50",
        "acc_at_10",
        "acc_at_50",
        "full_supervised_f1",
        "f1_at_10_to_full_ratio",
        "f1_at_25_to_full_ratio",
        "f1_at_50_to_full_ratio",
        "acc_at_10_to_full_ratio",
        "min_budget_95pct_full_f1",
        "min_budget_98pct_full_f1",
        "total_training_time",
        "mean_training_time_per_round",
        "total_selection_time",
        "mean_selection_time_per_step",
        "total_inference_time",
        "total_compute_time",
    )

    rows: list[dict[str, Any]] = []
    for (ds, mdl, strat, folder), grp in per_run_df.groupby(
        ["dataset", "model", "strategy", "strategy_folder"], sort=False
    ):
        n = int(len(grp))
        alpha_vals = grp["alpha"].dropna().unique()
        row: dict[str, Any] = {
            "dataset": str(ds),
            "model": str(mdl),
            "strategy": str(strat),
            "strategy_folder": str(folder),
            "alpha": float(alpha_vals[0]) if alpha_vals.size > 0 else None,
            "num_seeds": n,
        }
        for col in agg_cols:
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            if vals.size > 0:
                row[f"{col}_mean"] = float(np.mean(vals))
                row[f"{col}_std"] = float(np.std(vals, ddof=1 if vals.size > 1 else 0))
            else:
                row[f"{col}_mean"] = None
                row[f"{col}_std"] = None
        # Track fraction of seeds reaching 95% / 98% of full-supervised F1 within 50% budget
        row["pct_seeds_reach_95pct_full_f1"] = float(
            grp["min_budget_95pct_full_f1"].notna().mean()
        )
        row["pct_seeds_reach_98pct_full_f1"] = float(
            grp["min_budget_98pct_full_f1"].notna().mean()
        )
        rows.append(row)

    return _sort_canonical(pd.DataFrame(rows))


def build_timing_comparison_table(strategy_summary_df: pd.DataFrame) -> pd.DataFrame:
    """Compare training and selection times per (dataset, model, strategy_folder) with relative ratios."""
    if strategy_summary_df.empty:
        return pd.DataFrame()

    cols = [
        "dataset",
        "model",
        "strategy",
        "strategy_folder",
        "num_seeds",
        "total_training_time_mean",
        "total_training_time_std",
        "mean_training_time_per_round_mean",
        "total_selection_time_mean",
        "total_selection_time_std",
        "mean_selection_time_per_step_mean",
        "total_inference_time_mean",
        "total_compute_time_mean",
    ]
    df = strategy_summary_df[cols].copy()

    # Compute relative selection & total compute multipliers against random and entropy within each combo
    sel_vs_random: list[float | None] = []
    sel_vs_entropy: list[float | None] = []
    sel_share: list[float] = []

    ref_lookup: dict[tuple[str, str, str], float] = {
        (str(r["dataset"]), str(r["model"]), str(r["strategy_folder"])): float(
            r["total_selection_time_mean"]
        )
        for _, r in df.iterrows()
    }
    for _, r in df.iterrows():
        ds, mdl = str(r["dataset"]), str(r["model"])
        sel = float(r["total_selection_time_mean"])
        tot = float(r["total_compute_time_mean"])
        rand_sel = ref_lookup.get((ds, mdl, "random"))
        ent_sel = ref_lookup.get((ds, mdl, "entropy"))
        sel_vs_random.append(sel / rand_sel if (rand_sel and rand_sel > 0.0) else None)
        sel_vs_entropy.append(sel / ent_sel if (ent_sel and ent_sel > 0.0) else None)
        sel_share.append(sel / tot if tot > 0.0 else 0.0)

    df["selection_time_vs_random_ratio"] = sel_vs_random
    df["selection_time_vs_entropy_ratio"] = sel_vs_entropy
    df["selection_share_of_compute"] = sel_share
    return _sort_canonical(df)


def build_budget10_vs_full_table(strategy_summary_df: pd.DataFrame) -> pd.DataFrame:
    """Extract focused table comparing @10% (and @25%, @50%) performance vs 100% Full Supervised."""
    if strategy_summary_df.empty:
        return pd.DataFrame()

    cols = [
        "dataset",
        "model",
        "strategy",
        "strategy_folder",
        "num_seeds",
        "full_supervised_f1_mean",
        "f1_at_10_mean",
        "f1_at_10_std",
        "f1_at_10_to_full_ratio_mean",
        "f1_at_10_to_full_ratio_std",
        "acc_at_10_to_full_ratio_mean",
        "f1_at_25_to_full_ratio_mean",
        "f1_at_50_mean",
        "f1_at_50_to_full_ratio_mean",
        "min_budget_95pct_full_f1_mean",
        "pct_seeds_reach_95pct_full_f1",
        "min_budget_98pct_full_f1_mean",
        "pct_seeds_reach_98pct_full_f1",
    ]
    return _sort_canonical(strategy_summary_df[cols].copy())


def analyze_selected_class_distributions(
    consolidated_df: pd.DataFrame,
    datasets_by_name: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analyze class distribution of acquired samples per run and aggregate by strategy.

    Returns
    -------
    summary_df : pd.DataFrame
        One row per ``(dataset, model, strategy_folder)`` with Mean ± Std of
        normalized class entropy, class imbalance ratio, Total Variation (L1/2)
        distance from ``y_train`` prior, KL divergence from ``y_train`` prior,
        and per-class proportion spread.
    detail_df : pd.DataFrame
        Per-class acquired counts & proportions vs ``y_train`` prior.
    """
    if consolidated_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    train_priors: dict[str, np.ndarray] = {}
    num_classes_map: dict[str, int] = {}
    for ds_name, ds_obj in datasets_by_name.items():
        k_cls = int(ds_obj.num_classes)
        counts = np.bincount(ds_obj.y_train.astype(np.int64), minlength=k_cls).astype(np.float64)
        train_priors[ds_name] = counts / counts.sum()
        num_classes_map[ds_name] = k_cls

    per_run_records: list[dict[str, Any]] = []
    per_run_class_rows: list[dict[str, Any]] = []

    group_cols = ["dataset", "model", "strategy", "strategy_folder", "seed"]
    for (ds, mdl, strat, folder, seed), grp in consolidated_df.groupby(group_cols, sort=False):
        ds_str = str(ds)
        k_cls = num_classes_map[ds_str]
        prior = train_priors[ds_str]

        acquired_labels: list[int] = []
        for raw_val in grp["acquired_labels"]:
            acquired_labels.extend(_parse_semicolon_ints(raw_val))

        counts = np.bincount(np.asarray(acquired_labels, dtype=np.int64), minlength=k_cls).astype(
            np.float64
        )
        total_acq = float(counts.sum())
        if total_acq <= 0.0:
            continue
        probs = counts / total_acq

        # Normalized Shannon entropy of acquired class frequencies (1.0 = perfectly uniform)
        nz = probs > 0.0
        norm_entropy = float(-np.sum(probs[nz] * np.log(probs[nz])) / np.log(k_cls))
        imbalance_ratio = (
            float(counts.max() / counts.min()) if counts.min() > 0.0 else float("inf")
        )
        tv_distance = float(0.5 * np.sum(np.abs(probs - prior)))
        # Smoothed KL(P_acquired || P_train) to avoid log(0)
        eps = 1e-12
        kl_div = float(np.sum(probs[nz] * np.log((probs[nz] + eps) / (prior[nz] + eps))))
        max_abs_dev = float(np.max(np.abs(probs - prior)))

        per_run_records.append(
            {
                "dataset": ds_str,
                "model": str(mdl),
                "strategy": str(strat),
                "strategy_folder": str(folder),
                "seed": int(seed),
                "total_acquired": int(total_acq),
                "acquired_class_entropy_norm": norm_entropy,
                "acquired_class_imbalance_ratio": imbalance_ratio,
                "tv_distance_from_train_prior": tv_distance,
                "kl_div_from_train_prior": kl_div,
                "max_class_prop_deviation": max_abs_dev,
                "min_class_count": int(counts.min()),
                "max_class_count": int(counts.max()),
            }
        )

        for cls_id in range(k_cls):
            per_run_class_rows.append(
                {
                    "dataset": ds_str,
                    "model": str(mdl),
                    "strategy": str(strat),
                    "strategy_folder": str(folder),
                    "seed": int(seed),
                    "class_id": cls_id,
                    "acquired_count": int(counts[cls_id]),
                    "acquired_proportion": float(probs[cls_id]),
                    "train_prior_proportion": float(prior[cls_id]),
                    "proportion_diff": float(probs[cls_id] - prior[cls_id]),
                }
            )

    run_df = pd.DataFrame(per_run_records)
    summary_rows: list[dict[str, Any]] = []
    for (ds, mdl, strat, folder), grp in run_df.groupby(
        ["dataset", "model", "strategy", "strategy_folder"], sort=False
    ):
        n = int(len(grp))
        ddof = 1 if n > 1 else 0
        row: dict[str, Any] = {
            "dataset": str(ds),
            "model": str(mdl),
            "strategy": str(strat),
            "strategy_folder": str(folder),
            "num_seeds": n,
            "total_acquired_per_run": int(grp["total_acquired"].iloc[0]),
        }
        for col in (
            "acquired_class_entropy_norm",
            "acquired_class_imbalance_ratio",
            "tv_distance_from_train_prior",
            "kl_div_from_train_prior",
            "max_class_prop_deviation",
        ):
            vals = grp[col].to_numpy(dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            row[f"{col}_mean"] = float(np.mean(finite)) if finite.size > 0 else None
            row[f"{col}_std"] = (
                float(np.std(finite, ddof=ddof if finite.size > 1 else 0))
                if finite.size > 0
                else None
            )
        summary_rows.append(row)

    detail_run_df = pd.DataFrame(per_run_class_rows)
    detail_rows: list[dict[str, Any]] = []
    for (ds, mdl, strat, folder, cls_id), grp in detail_run_df.groupby(
        ["dataset", "model", "strategy", "strategy_folder", "class_id"], sort=False
    ):
        n = int(len(grp))
        ddof = 1 if n > 1 else 0
        detail_rows.append(
            {
                "dataset": str(ds),
                "model": str(mdl),
                "strategy": str(strat),
                "strategy_folder": str(folder),
                "class_id": int(cls_id),
                "num_seeds": n,
                "train_prior_proportion": float(grp["train_prior_proportion"].iloc[0]),
                "acquired_count_mean": float(grp["acquired_count"].mean()),
                "acquired_count_std": float(grp["acquired_count"].std(ddof=ddof)),
                "acquired_proportion_mean": float(grp["acquired_proportion"].mean()),
                "acquired_proportion_std": float(grp["acquired_proportion"].std(ddof=ddof)),
                "proportion_diff_mean": float(grp["proportion_diff"].mean()),
            }
        )

    return (
        _sort_canonical(pd.DataFrame(summary_rows)),
        _sort_canonical(pd.DataFrame(detail_rows), extra_cols=["class_id"]),
    )


def compute_dataset_similarity_thresholds(
    X_train: np.ndarray,
    seed: int = 42,
    sample_pairs: int = 50_000,
) -> dict[str, float]:
    """Calibrate dataset-specific Euclidean distance thresholds for batch redundancy.

    Computes:
    - ``median_1nn_distance``: median nearest-neighbor distance across ``X_train``
      (exact via chunked squared distances).
    - ``p75_1nn_distance``: 75th percentile of 1-NN distances in ``X_train``.
    - ``p05_pairwise_distance``: 5th percentile of random pairwise distances in ``X_train``.
    - ``median_pairwise_distance``: median of random pairwise distances in ``X_train``.
    """
    X = np.ascontiguousarray(X_train, dtype=np.float64)
    n = X.shape[0]
    sq_norms = np.einsum("ij,ij->i", X, X)

    # Exact 1-NN distance for every training sample via chunked BLAS
    nn1 = np.full(n, np.inf, dtype=np.float64)
    chunk = 512
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        d2 = (
            sq_norms[start:end, None]
            + sq_norms[None, :]
            - 2.0 * (X[start:end] @ X.T)
        )
        np.maximum(d2, 0.0, out=d2)
        # Mask self-distances on the diagonal
        row_ids = np.arange(end - start)
        col_ids = np.arange(start, end)
        d2[row_ids, col_ids] = np.inf
        nn1[start:end] = np.sqrt(d2.min(axis=1))

    rng = np.random.default_rng(seed)
    i_idx = rng.integers(0, n, size=sample_pairs)
    j_idx = rng.integers(0, n - 1, size=sample_pairs)
    j_idx = np.where(j_idx >= i_idx, j_idx + 1, j_idx)
    diff = X[i_idx] - X[j_idx]
    pair_d = np.sqrt(np.einsum("ij,ij->i", diff, diff))

    return {
        "median_1nn_distance": float(np.median(nn1)),
        "p75_1nn_distance": float(np.percentile(nn1, 75)),
        "p05_pairwise_distance": float(np.percentile(pair_d, 5)),
        "median_pairwise_distance": float(np.median(pair_d)),
    }


def analyze_batch_redundancy(
    consolidated_df: pd.DataFrame,
    datasets_by_name: Mapping[str, Any],
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Measure within-batch similar-sample co-selection frequency and pairwise diversity.

    For every acquired batch ``B_t`` (``|B_t| >= 2``):
    - ``batch_mean_pairwise_dist``: average Euclidean distance among all pairs in ``B_t``.
    - ``batch_mean_nn_dist``: average distance from each point in ``B_t`` to its
      closest partner in the *same* batch ``B_t``.
    - ``near_neighbor_co_selection_rate``: fraction of samples in ``B_t`` whose
      within-batch nearest neighbor is within the dataset's ``p05_pairwise_distance``
      (bottom 5% closest pairs in the feature space).
    - ``strict_1nn_co_selection_rate``: fraction of samples in ``B_t`` whose
      within-batch nearest neighbor is within ``median_1nn_distance`` (true local twin).
    - ``same_class_nn_rate``: fraction of samples in ``B_t`` whose closest within-batch
      neighbor shares the same ground-truth class label.
    """
    if consolidated_df.empty:
        return pd.DataFrame(), {}

    thresholds: dict[str, dict[str, float]] = {}
    X_by_ds: dict[str, np.ndarray] = {}
    y_by_ds: dict[str, np.ndarray] = {}
    sq_norms_by_ds: dict[str, np.ndarray] = {}

    for ds_name, ds_obj in datasets_by_name.items():
        X = np.ascontiguousarray(ds_obj.X_train, dtype=np.float64)
        X_by_ds[ds_name] = X
        y_by_ds[ds_name] = np.asarray(ds_obj.y_train, dtype=np.int64)
        sq_norms_by_ds[ds_name] = np.einsum("ij,ij->i", X, X)
        thresholds[ds_name] = compute_dataset_similarity_thresholds(X, seed=seed)

    per_run_rows: list[dict[str, Any]] = []
    group_cols = ["dataset", "model", "strategy", "strategy_folder", "seed"]
    for (ds, mdl, strat, folder, seed_val), grp in consolidated_df.groupby(
        group_cols, sort=False
    ):
        ds_str = str(ds)
        X = X_by_ds[ds_str]
        y = y_by_ds[ds_str]
        sq_all = sq_norms_by_ds[ds_str]
        thr_p05 = thresholds[ds_str]["p05_pairwise_distance"]
        thr_1nn = thresholds[ds_str]["median_1nn_distance"]

        batch_pair_means: list[float] = []
        batch_nn_means: list[float] = []
        batch_p05_rates: list[float] = []
        batch_1nn_rates: list[float] = []
        batch_same_cls_rates: list[float] = []

        for raw_idx in grp["acquired_indices"]:
            idx = _parse_semicolon_ints(raw_idx)
            k = len(idx)
            if k < 2:
                continue
            idx_arr = np.asarray(idx, dtype=np.int64)
            Xb = X[idx_arr]
            sqb = sq_all[idx_arr]
            d2 = sqb[:, None] + sqb[None, :] - 2.0 * (Xb @ Xb.T)
            np.maximum(d2, 0.0, out=d2)
            d = np.sqrt(d2)

            # Upper-triangle mean pairwise distance
            tri_sum = float(d.sum())  # diagonal is 0
            mean_pair = tri_sum / (k * (k - 1))

            # Within-batch nearest-neighbor distance & identity
            np.fill_diagonal(d, np.inf)
            nn_pos = np.argmin(d, axis=1)
            nn_dists = d[np.arange(k), nn_pos]

            yb = y[idx_arr]
            same_cls = (yb == yb[nn_pos]).mean()

            batch_pair_means.append(mean_pair)
            batch_nn_means.append(float(nn_dists.mean()))
            batch_p05_rates.append(float((nn_dists <= thr_p05).mean()))
            batch_1nn_rates.append(float((nn_dists <= thr_1nn).mean()))
            batch_same_cls_rates.append(float(same_cls))

        if not batch_pair_means:
            continue

        per_run_rows.append(
            {
                "dataset": ds_str,
                "model": str(mdl),
                "strategy": str(strat),
                "strategy_folder": str(folder),
                "seed": int(seed_val),
                "num_batches": len(batch_pair_means),
                "batch_mean_pairwise_dist": float(np.mean(batch_pair_means)),
                "batch_mean_nn_dist": float(np.mean(batch_nn_means)),
                "near_neighbor_co_selection_rate": float(np.mean(batch_p05_rates)),
                "strict_1nn_co_selection_rate": float(np.mean(batch_1nn_rates)),
                "same_class_nn_rate": float(np.mean(batch_same_cls_rates)),
            }
        )

    run_df = pd.DataFrame(per_run_rows)
    summary_rows: list[dict[str, Any]] = []
    for (ds, mdl, strat, folder), grp in run_df.groupby(
        ["dataset", "model", "strategy", "strategy_folder"], sort=False
    ):
        n = int(len(grp))
        ddof = 1 if n > 1 else 0
        row: dict[str, Any] = {
            "dataset": str(ds),
            "model": str(mdl),
            "strategy": str(strat),
            "strategy_folder": str(folder),
            "num_seeds": n,
            "num_batches_per_run": int(grp["num_batches"].iloc[0]),
            "dataset_p05_pairwise_threshold": thresholds[str(ds)]["p05_pairwise_distance"],
            "dataset_median_1nn_threshold": thresholds[str(ds)]["median_1nn_distance"],
        }
        for col in (
            "batch_mean_pairwise_dist",
            "batch_mean_nn_dist",
            "near_neighbor_co_selection_rate",
            "strict_1nn_co_selection_rate",
            "same_class_nn_rate",
        ):
            vals = grp[col].to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.mean(vals))
            row[f"{col}_std"] = float(np.std(vals, ddof=ddof if vals.size > 1 else 0))
        summary_rows.append(row)

    return _sort_canonical(pd.DataFrame(summary_rows)), thresholds


def run_result_processing(
    config: Mapping[str, Any] | None = None,
    results_root: str | Path | None = None,
    root: str | Path | None = None,
    specs: Sequence[ExperimentSpec] | None = None,
    full_supervised_runs_path: str | Path | None = None,
    expected_full_supervised_runs: int | None = None,
) -> dict[str, Any]:
    """Run complete Phase 20 Result Processing pipeline and save atomic summary artifacts."""
    t0 = time.perf_counter()
    cfg = _resolve_benchmark_config(config)
    manager = ExperimentManager(config=cfg, results_root=results_root, root=root)
    tables_dir = manager.results_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    suites_by_id: dict[str, list[str]] | None = None
    suite_counts: dict[str, int] = {}
    if specs is None:
        registry = collect_expected_experiment_registry(cfg)
        target_specs = registry["unique_specs"]
        suites_by_id = registry["suites_by_id"]
        suite_counts = {
            "main_benchmark": len(registry["main_benchmark"]),
            "sensitivity": len(registry["sensitivity"]),
            "ablation": len(registry["ablation"]),
            "unique_al_runs": len(target_specs),
        }
    else:
        target_specs = [s.normalized(cfg) for s in specs]
        suite_counts = {"unique_al_runs": len(target_specs)}

    fs_path = (
        Path(full_supervised_runs_path)
        if full_supervised_runs_path is not None
        else (tables_dir / "full_supervised_runs.csv")
    )
    expected_fs = (
        int(expected_full_supervised_runs)
        if expected_full_supervised_runs is not None
        else len(MAIN_BENCHMARK_COMBOS) * len(cfg["project"]["seeds"])
    )

    audit_bundle = audit_and_consolidate_experiments(
        manager=manager,
        specs=target_specs,
        full_supervised_runs_path=fs_path,
        expected_full_supervised_runs=expected_fs,
    )
    consolidated_df = audit_bundle["consolidated_df"]
    full_supervised_df = audit_bundle["full_supervised_df"]
    audit_report = audit_bundle["audit"]

    # Load preprocessed datasets referenced in consolidated runs for class & redundancy analyses
    ds_names = sorted({str(d) for d in consolidated_df["dataset"].unique()}) if not consolidated_df.empty else []
    datasets_by_name = {
        ds_name: load_preprocessed_for_pilot(ds_name, cfg, root=root)
        for ds_name in ds_names
    }

    per_run_df = compute_per_run_metrics(
        consolidated_df=consolidated_df,
        full_supervised_df=full_supervised_df,
        suites_by_id=suites_by_id,
    )
    budget_curves_df = compute_budget_curves(consolidated_df)
    strategy_summary_df = summarize_per_strategy(per_run_df)
    timing_df = build_timing_comparison_table(strategy_summary_df)
    budget10_df = build_budget10_vs_full_table(strategy_summary_df)
    class_summary_df, class_detail_df = analyze_selected_class_distributions(
        consolidated_df=consolidated_df,
        datasets_by_name=datasets_by_name,
    )
    redundancy_df, similarity_thresholds = analyze_batch_redundancy(
        consolidated_df=consolidated_df,
        datasets_by_name=datasets_by_name,
        seed=int(cfg["project"].get("seed", 42)),
    )

    # Compact consolidated all-rounds table (excluding verbose index/label strings to keep repo lean)
    compact_round_cols = [
        c
        for c in consolidated_df.columns
        if c not in {"acquired_indices", "acquired_labels"}
    ]
    all_rounds_compact_df = (
        consolidated_df[compact_round_cols].copy()
        if not consolidated_df.empty
        else pd.DataFrame()
    )

    artifact_paths = {
        "all_rounds_csv": tables_dir / "processed_all_rounds.csv",
        "per_run_metrics_csv": tables_dir / "processed_per_run_metrics.csv",
        "budget_curves_csv": tables_dir / "processed_budget_curves.csv",
        "strategy_summary_csv": tables_dir / "processed_strategy_summary.csv",
        "timing_comparison_csv": tables_dir / "processed_timing_comparison.csv",
        "budget10_vs_full_csv": tables_dir / "processed_budget10_vs_full.csv",
        "class_distribution_csv": tables_dir / "processed_class_distribution.csv",
        "class_counts_detail_csv": tables_dir / "processed_class_counts_detail.csv",
        "batch_redundancy_csv": tables_dir / "processed_batch_redundancy.csv",
        "summary_json": tables_dir / "phase20_result_processing_summary.json",
    }

    _atomic_write_dataframe(artifact_paths["all_rounds_csv"], all_rounds_compact_df)
    _atomic_write_dataframe(artifact_paths["per_run_metrics_csv"], per_run_df)
    _atomic_write_dataframe(artifact_paths["budget_curves_csv"], budget_curves_df)
    _atomic_write_dataframe(artifact_paths["strategy_summary_csv"], strategy_summary_df)
    _atomic_write_dataframe(artifact_paths["timing_comparison_csv"], timing_df)
    _atomic_write_dataframe(artifact_paths["budget10_vs_full_csv"], budget10_df)
    _atomic_write_dataframe(artifact_paths["class_distribution_csv"], class_summary_df)
    _atomic_write_dataframe(artifact_paths["class_counts_detail_csv"], class_detail_df)
    _atomic_write_dataframe(artifact_paths["batch_redundancy_csv"], redundancy_df)

    # Compact headline insights for summary JSON
    redundancy_highlights: dict[str, Any] = {}
    if not redundancy_df.empty:
        for ds_name, grp in redundancy_df.groupby("dataset", sort=False):
            by_strat = (
                grp.groupby("strategy_folder")[
                    [
                        "batch_mean_pairwise_dist_mean",
                        "batch_mean_nn_dist_mean",
                        "near_neighbor_co_selection_rate_mean",
                        "strict_1nn_co_selection_rate_mean",
                        "same_class_nn_rate_mean",
                    ]
                ]
                .mean()
                .to_dict(orient="index")
            )
            redundancy_highlights[str(ds_name)] = by_strat

    budget10_highlights: dict[str, Any] = {}
    if not budget10_df.empty:
        for (ds_name, mdl_name), grp in budget10_df.groupby(["dataset", "model"], sort=False):
            valid_10 = grp["f1_at_10_to_full_ratio_mean"].notna()
            best_row = grp.loc[grp["f1_at_10_to_full_ratio_mean"].idxmax()] if valid_10.any() else None
            dh05 = grp[grp["strategy_folder"] == "dynamic_hybrid"]
            dh075 = grp[grp["strategy_folder"] == "dynamic_hybrid_alpha_0.75"]
            rand_row = grp[grp["strategy_folder"] == "random"]

            def _opt_float(sub: pd.DataFrame) -> float | None:
                if sub.empty or pd.isna(sub["f1_at_10_to_full_ratio_mean"].iloc[0]):
                    return None
                return float(sub["f1_at_10_to_full_ratio_mean"].iloc[0])

            budget10_highlights[f"{ds_name}__{mdl_name}"] = {
                "best_strategy_at_10pct": (
                    str(best_row["strategy_folder"]) if best_row is not None else None
                ),
                "best_ratio_at_10pct": (
                    float(best_row["f1_at_10_to_full_ratio_mean"])
                    if best_row is not None
                    else None
                ),
                "random_ratio_at_10pct": _opt_float(rand_row),
                "dynamic_hybrid_050_ratio_at_10pct": _opt_float(dh05),
                "dynamic_hybrid_075_ratio_at_10pct": _opt_float(dh075),
            }

    wall_s = time.perf_counter() - t0
    summary_payload = {
        "phase": 20,
        "description": (
            "Unified Result Processing across Main Benchmark (560), Sensitivity (400), "
            "Ablation (320), unique union (880 AL runs), and Full Supervised (80 runs)."
        ),
        "wall_time_s": wall_s,
        "suite_expected_counts": suite_counts,
        "audit": audit_report,
        "similarity_thresholds": similarity_thresholds,
        "table_row_counts": {
            "all_rounds": int(len(all_rounds_compact_df)),
            "per_run_metrics": int(len(per_run_df)),
            "budget_curves": int(len(budget_curves_df)),
            "strategy_summary": int(len(strategy_summary_df)),
            "timing_comparison": int(len(timing_df)),
            "budget10_vs_full": int(len(budget10_df)),
            "class_distribution": int(len(class_summary_df)),
            "class_counts_detail": int(len(class_detail_df)),
            "batch_redundancy": int(len(redundancy_df)),
        },
        "budget10_vs_full_highlights": budget10_highlights,
        "batch_redundancy_by_dataset_strategy": redundancy_highlights,
        "artifacts": {k: str(v) for k, v in artifact_paths.items()},
    }
    _atomic_write_json(artifact_paths["summary_json"], summary_payload)

    return {
        "summary": summary_payload,
        "all_rounds_df": all_rounds_compact_df,
        "per_run_df": per_run_df,
        "budget_curves_df": budget_curves_df,
        "strategy_summary_df": strategy_summary_df,
        "timing_df": timing_df,
        "budget10_df": budget10_df,
        "class_summary_df": class_summary_df,
        "class_detail_df": class_detail_df,
        "redundancy_df": redundancy_df,
        "artifact_paths": artifact_paths,
    }


if __name__ == "__main__":
    cfg = _resolve_benchmark_config(None)
    setup_logging_from_config(cfg, name="src.analysis.result_processor")
    out = run_result_processing(config=cfg)
    s = out["summary"]
    print(
        f"Phase 20 Result Processing completed in {s['wall_time_s']:.2f}s | "
        f"AL runs: {s['audit']['completed_unique_al_runs']}/{s['audit']['expected_unique_al_runs']} | "
        f"Full Supervised: {s['audit']['full_supervised_audit']['found_runs']}/{s['audit']['full_supervised_audit']['expected_runs']} | "
        f"All complete: {s['audit']['all_complete']}"
    )
    print("\n=== Batch Redundancy (mean across 4 models per dataset) ===")
    for ds_name, strat_map in s["batch_redundancy_by_dataset_strategy"].items():
        print(f"\n[{ds_name.upper()}]")
        df_r = pd.DataFrame.from_dict(strat_map, orient="index")
        print(df_r.to_string(float_format=lambda x: f"{x:.4f}"))
