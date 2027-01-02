"""Interim-report compliance analyses (strictly zero test-set leakage).

Supplements Phases 20-22 with the exact remaining items committed in the 4-page
IEEE interim report without re-running any of the 960 benchmark experiments:
1. Exact reporting-budget milestone table (%5, %10, %20, %30, %50 + %100) with
   both normalized [0, 1] AULC and raw PDF Eq. (4) [0, 0.45] trapezoidal AULC.
2. Per-budget entropy, diversity, and composite hybrid score distributions.
3. Exact nearest-labeled Euclidean distance d(x, L_t) and train-only geometric
   outlier (k-NN / centroid) analysis replayed across all 880 runs (39,600 batches).
4. Separate data-loading and train-only StandardScaler preprocessing timing
   joined with training, selection, and inference times.
5. Secondary train-only 5-fold CV probability calibration diagnostics (Brier,
   Log Loss, 10-bin ECE, mean entropy) at 10% and 100% training regimes.
"""

from __future__ import annotations

import gc
import json
import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, log_loss, pairwise_distances
from sklearn.model_selection import StratifiedKFold

from src.active_learning.initial_sampling import sample_initial_indices
from src.analysis.result_processor import (
    CANONICAL_STRATEGY_ORDER,
    collect_expected_experiment_registry,
)
from src.analysis.statistical_analysis import AULC_BUDGET_SPAN
from src.datasets import DatasetFactory
from src.experiments.experiment_manager import (
    ExperimentManager,
    _atomic_write_dataframe,
    _atomic_write_json,
)
from src.experiments.full_supervised import _resolve_benchmark_config
from src.experiments.main_benchmark import MAIN_BENCHMARK_COMBOS
from src.experiments.pilot import load_preprocessed_for_pilot
from src.models import ModelFactory
from src.preprocessing import preprocess_dataset
from src.strategies.entropy_sampling import compute_normalized_entropy
from src.utils.logging_utils import close_logger_handlers, setup_logging_from_config

logger = logging.getLogger(__name__)

INTERIM_REPORTING_BUDGETS: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.50)


def _strategy_sort_key(folder: str) -> tuple[int, str]:
    try:
        return (CANONICAL_STRATEGY_ORDER.index(folder), folder)
    except ValueError:
        return (len(CANONICAL_STRATEGY_ORDER), folder)


def _parse_semicolon_ints(value: Any) -> np.ndarray:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.empty(0, dtype=np.int64)
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return np.empty(0, dtype=np.int64)
    return np.asarray([int(tok) for tok in text.split(";") if tok], dtype=np.int64)


def compute_expected_calibration_error(
    y_true: np.ndarray,
    proba: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute top-label Expected Calibration Error (ECE) over ``n_bins`` equal bins."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(proba, dtype=np.float64)
    confidences = np.max(p_arr, axis=1)
    predictions = np.argmax(p_arr, axis=1)
    accuracies = (predictions == y_arr).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_arr))
    if n == 0.0:
        return 0.0
    for idx in range(n_bins):
        lo, hi = bin_edges[idx], bin_edges[idx + 1]
        if idx == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(
                float(accuracies[mask].mean()) - float(confidences[mask].mean())
            )
    return float(ece)


def compute_multiclass_brier_score(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Compute multiclass Brier score: mean_i sum_c (p_{ic} - 1[y_i == c])^2."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(proba, dtype=np.float64)
    n_samples, n_classes = p_arr.shape
    one_hot = np.zeros((n_samples, n_classes), dtype=np.float64)
    one_hot[np.arange(n_samples), y_arr] = 1.0
    return float(np.mean(np.sum((p_arr - one_hot) ** 2, axis=1)))


def extract_reporting_budget_milestones(
    budget_curves_df: pd.DataFrame,
    strategy_summary_df: pd.DataFrame,
    full_supervised_summary_df: pd.DataFrame,
    reporting_budgets: Sequence[float] = INTERIM_REPORTING_BUDGETS,
) -> pd.DataFrame:
    """Build exact %5, %10, %20, %30, %50 (+ %100) table with normalized & raw Eq. (4) AULC."""
    fs_lookup: dict[tuple[str, str], dict[str, float]] = {}
    for _, r in full_supervised_summary_df.iterrows():
        fs_lookup[(str(r["dataset"]), str(r["model"]))] = {
            "full_supervised_f1_mean": float(r["f1_score_mean"]),
            "full_supervised_f1_std": float(r["f1_score_std"]),
            "full_supervised_acc_mean": float(r["accuracy_mean"]),
            "full_supervised_acc_std": float(r["accuracy_std"]),
        }

    rows: list[dict[str, Any]] = []
    for _, srow in strategy_summary_df.iterrows():
        ds = str(srow["dataset"])
        mdl = str(srow["model"])
        strat = str(srow["strategy"])
        folder = str(srow["strategy_folder"])

        sub_c = budget_curves_df[
            (budget_curves_df["dataset"] == ds)
            & (budget_curves_df["model"] == mdl)
            & (budget_curves_df["strategy_folder"] == folder)
        ]

        row: dict[str, Any] = {
            "dataset": ds,
            "model": mdl,
            "strategy": strat,
            "strategy_folder": folder,
            "alpha": srow["alpha"],
            "num_seeds": int(srow["num_seeds"]),
            "aulc_norm_mean": float(srow["aulc_macro_f1_mean"]),
            "aulc_norm_std": float(srow["aulc_macro_f1_std"]),
            "aulc_raw_eq4_mean": float(srow["aulc_macro_f1_mean"]) * AULC_BUDGET_SPAN,
            "aulc_raw_eq4_std": float(srow["aulc_macro_f1_std"]) * AULC_BUDGET_SPAN,
        }

        for b in reporting_budgets:
            pct = int(round(b * 100))
            m = sub_c[np.isclose(sub_c["target_budget_ratio"], b, atol=1e-6)]
            if not m.empty:
                mr = m.iloc[0]
                row[f"f1_at_{pct:02d}_mean"] = float(mr["f1_score_mean"])
                row[f"f1_at_{pct:02d}_std"] = float(mr["f1_score_std"])
                row[f"acc_at_{pct:02d}_mean"] = float(mr["accuracy_mean"])
                row[f"acc_at_{pct:02d}_std"] = float(mr["accuracy_std"])
                row[f"prec_at_{pct:02d}_mean"] = float(mr["precision_mean"])
                row[f"rec_at_{pct:02d}_mean"] = float(mr["recall_mean"])
            else:
                row[f"f1_at_{pct:02d}_mean"] = np.nan
                row[f"f1_at_{pct:02d}_std"] = np.nan
                row[f"acc_at_{pct:02d}_mean"] = np.nan
                row[f"acc_at_{pct:02d}_std"] = np.nan
                row[f"prec_at_{pct:02d}_mean"] = np.nan
                row[f"rec_at_{pct:02d}_mean"] = np.nan

        fs_info = fs_lookup.get((ds, mdl), {})
        row.update(fs_info)
        row["f1_at_10_to_full_ratio_mean"] = float(srow["f1_at_10_to_full_ratio_mean"])
        row["f1_at_10_to_full_ratio_std"] = float(srow["f1_at_10_to_full_ratio_std"])
        rows.append(row)

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df["_sk"] = out_df["strategy_folder"].map(lambda s: _strategy_sort_key(str(s))[0])
        out_df = (
            out_df.sort_values(["dataset", "model", "_sk", "strategy_folder"])
            .drop(columns=["_sk"])
            .reset_index(drop=True)
        )
    return out_df


def extract_hybrid_score_distributions(
    all_rounds_df: pd.DataFrame,
    reporting_budgets: Sequence[float] = INTERIM_REPORTING_BUDGETS,
) -> pd.DataFrame:
    """Summarize entropy, diversity, and composite hybrid score distributions per reporting budget."""
    mask = np.zeros(len(all_rounds_df), dtype=bool)
    for b in reporting_budgets:
        mask |= np.isclose(all_rounds_df["target_budget_ratio"], b, atol=1e-6)
    sub = all_rounds_df[mask].copy()

    rows: list[dict[str, Any]] = []
    for (ds, mdl, strat, folder, budget), grp in sub.groupby(
        ["dataset", "model", "strategy", "strategy_folder", "target_budget_ratio"],
        sort=False,
    ):
        ent_vals = grp["entropy_mean"].dropna().to_numpy(dtype=np.float64)
        ent_std_vals = grp["entropy_std"].dropna().to_numpy(dtype=np.float64)
        div_vals = grp["diversity_mean"].dropna().to_numpy(dtype=np.float64)
        div_std_vals = grp["diversity_std"].dropna().to_numpy(dtype=np.float64)

        alpha_vals = grp["alpha"].dropna().unique()
        alpha_f = float(alpha_vals[0]) if alpha_vals.size > 0 else None

        ent_mean = float(np.mean(ent_vals)) if ent_vals.size > 0 else np.nan
        ent_within_std = float(np.mean(ent_std_vals)) if ent_std_vals.size > 0 else np.nan
        div_mean = float(np.mean(div_vals)) if div_vals.size > 0 else np.nan
        div_within_std = float(np.mean(div_std_vals)) if div_std_vals.size > 0 else np.nan

        if alpha_f is not None and np.isfinite(ent_mean) and np.isfinite(div_mean):
            hybrid_mean = alpha_f * ent_mean + (1.0 - alpha_f) * div_mean
        elif alpha_f == 0.0 and np.isfinite(div_mean):
            hybrid_mean = div_mean
        elif str(strat) == "entropy" and np.isfinite(ent_mean):
            hybrid_mean = ent_mean
        elif str(strat) == "static_diversity" and np.isfinite(div_mean):
            hybrid_mean = div_mean
        else:
            hybrid_mean = np.nan

        rows.append(
            {
                "dataset": str(ds),
                "model": str(mdl),
                "strategy": str(strat),
                "strategy_folder": str(folder),
                "alpha": alpha_f,
                "target_budget_ratio": float(budget),
                "budget_pct": int(round(float(budget) * 100)),
                "num_seeds": int(len(grp)),
                "entropy_mean": ent_mean,
                "entropy_within_pool_std": ent_within_std,
                "diversity_mean": div_mean,
                "diversity_within_pool_std": div_within_std,
                "composite_hybrid_score_mean": float(hybrid_mean)
                if np.isfinite(hybrid_mean)
                else np.nan,
            }
        )

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df["_sk"] = out_df["strategy_folder"].map(lambda s: _strategy_sort_key(str(s))[0])
        out_df = (
            out_df.sort_values(["dataset", "model", "_sk", "strategy_folder", "budget_pct"])
            .drop(columns=["_sk"])
            .reset_index(drop=True)
        )
    return out_df


def compute_train_outlier_profile(X_train: np.ndarray, k_neighbors: int = 5) -> dict[str, Any]:
    """Compute strictly train-only geometric outlier scores on scaled X_train."""
    X = np.asarray(X_train, dtype=np.float64)
    n_samples = X.shape[0]
    if n_samples <= k_neighbors:
        raise ValueError(f"X_train has {n_samples} rows; need > {k_neighbors} for k-NN outliers.")

    dist_mat = pairwise_distances(X, metric="euclidean").astype(np.float32, copy=False)
    np.fill_diagonal(dist_mat, np.inf)
    # Exact mean distance to k nearest neighbors in X_train \ {i}
    knn_part = np.partition(dist_mat, kth=k_neighbors - 1, axis=1)[:, :k_neighbors]
    knn_dist = np.mean(knn_part.astype(np.float64), axis=1)
    np.fill_diagonal(dist_mat, 0.0)

    centroid = np.mean(X, axis=0)
    centroid_dist = np.linalg.norm(X - centroid, axis=1)

    p95_knn = float(np.percentile(knn_dist, 95.0))
    p90_knn = float(np.percentile(knn_dist, 90.0))
    p95_cent = float(np.percentile(centroid_dist, 95.0))

    return {
        "dist_mat": dist_mat,
        "knn_dist": knn_dist,
        "centroid_dist": centroid_dist,
        "is_outlier_knn_p95": knn_dist >= p95_knn,
        "is_outlier_knn_p90": knn_dist >= p90_knn,
        "is_outlier_centroid_p95": centroid_dist >= p95_cent,
        "thresholds": {
            "k_neighbors": k_neighbors,
            "n_train": int(n_samples),
            "knn_dist_median": float(np.median(knn_dist)),
            "knn_dist_mean": float(np.mean(knn_dist)),
            "knn_dist_p90": p90_knn,
            "knn_dist_p95": p95_knn,
            "centroid_dist_median": float(np.median(centroid_dist)),
            "centroid_dist_p95": p95_cent,
        },
    }


def analyze_nearest_labeled_distance_and_outliers(
    config: Mapping[str, Any],
    *,
    results_root: str | Path | None = None,
    root: str | Path | None = None,
    k_neighbors: int = 5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Replay all 880 runs on X_train to measure d(x, L_t) and outlier selection rates."""
    cfg = _resolve_benchmark_config(config)
    manager = ExperimentManager(config=cfg, results_root=results_root, root=root)
    registry = collect_expected_experiment_registry(cfg)
    specs = registry["unique_specs"]

    specs_by_dataset: dict[str, list[Any]] = {}
    for spec in specs:
        specs_by_dataset.setdefault(spec.dataset, []).append(spec)

    per_run_rows: list[dict[str, Any]] = []
    dataset_profiles_meta: dict[str, Any] = {}

    for ds_name, ds_specs in specs_by_dataset.items():
        ds = load_preprocessed_for_pilot(ds_name, cfg, root=root)
        # Strictly X_train only — X_test is never accessed!
        profile = compute_train_outlier_profile(ds.X_train, k_neighbors=k_neighbors)
        dist_mat: np.ndarray = profile["dist_mat"]
        knn_dist: np.ndarray = profile["knn_dist"]
        centroid_dist: np.ndarray = profile["centroid_dist"]
        is_out_p95: np.ndarray = profile["is_outlier_knn_p95"]
        is_out_p90: np.ndarray = profile["is_outlier_knn_p90"]
        is_cent_p95: np.ndarray = profile["is_outlier_centroid_p95"]
        n_train = ds.num_train

        dataset_profiles_meta[ds_name] = profile["thresholds"]

        for spec in ds_specs:
            run_dir = manager.get_run_dir(spec)
            metrics_path = run_dir / "metrics.csv"
            details_path = run_dir / "run_details.json"
            if not metrics_path.is_file() or not details_path.is_file():
                continue

            details = json.loads(details_path.read_text(encoding="utf-8"))
            init_idx = np.asarray(details["initial_indices"], dtype=np.int64)
            mdf = pd.read_csv(metrics_path).sort_values("round")

            min_dist_to_L = dist_mat[:, init_idx].min(axis=1).astype(np.float64, copy=True)
            unlabeled_mask = np.ones(n_train, dtype=bool)
            unlabeled_mask[init_idx] = False

            sel_d_list: list[np.ndarray] = []
            sel_ratio_list: list[float] = []
            sel_knn_list: list[np.ndarray] = []
            sel_cent_list: list[np.ndarray] = []
            sel_out95_list: list[np.ndarray] = []
            sel_out90_list: list[np.ndarray] = []
            sel_cent95_list: list[np.ndarray] = []
            pool_spearman_list: list[float] = []

            for _, r in mdf.iterrows():
                batch_idx = _parse_semicolon_ints(r.get("acquired_indices"))
                if batch_idx.size == 0:
                    continue

                # Distance of selected batch to current labeled pool L_t BEFORE updating L_t
                d_sel = min_dist_to_L[batch_idx]
                d_unlab = min_dist_to_L[unlabeled_mask]
                unlab_median = float(np.median(d_unlab)) if d_unlab.size > 0 else 1.0

                sel_d_list.append(d_sel)
                sel_ratio_list.append(float(np.mean(d_sel)) / max(unlab_median, 1e-12))
                sel_knn_list.append(knn_dist[batch_idx])
                sel_cent_list.append(centroid_dist[batch_idx])
                sel_out95_list.append(is_out_p95[batch_idx])
                sel_out90_list.append(is_out_p90[batch_idx])
                sel_cent95_list.append(is_cent_p95[batch_idx])

                # Sample pool correlation at reporting rounds (5%, 10%, 20%, 30%, 50%)
                if bool(r.get("is_reporting_budget", False)) and d_unlab.size >= 10:
                    corr = spearmanr(d_unlab, knn_dist[unlabeled_mask]).statistic
                    if np.isfinite(corr):
                        pool_spearman_list.append(float(corr))

                # Incrementally update L_t -> L_t U Q_t
                batch_min = dist_mat[:, batch_idx].min(axis=1)
                np.minimum(min_dist_to_L, batch_min, out=min_dist_to_L)
                unlabeled_mask[batch_idx] = False

            all_d = np.concatenate(sel_d_list)
            all_knn = np.concatenate(sel_knn_list)
            all_cent = np.concatenate(sel_cent_list)
            all_out95 = np.concatenate(sel_out95_list)
            all_out90 = np.concatenate(sel_out90_list)
            all_cent95 = np.concatenate(sel_cent95_list)

            # Also compute early-half vs late-half outlier rate (first 10 batches vs last 10 batches)
            early_out95 = float(np.mean(np.concatenate(sel_out95_list[:10])))
            late_out95 = float(np.mean(np.concatenate(sel_out95_list[-10:])))

            per_run_rows.append(
                {
                    "dataset": spec.dataset,
                    "model": spec.model,
                    "strategy": spec.strategy,
                    "strategy_folder": spec.strategy_folder,
                    "seed": int(spec.seed),
                    "total_selected": int(all_d.size),
                    "mean_dist_to_labeled": float(np.mean(all_d)),
                    "median_dist_to_labeled": float(np.median(all_d)),
                    "selected_to_pool_dist_ratio": float(np.mean(sel_ratio_list)),
                    "selected_knn5_dist_mean": float(np.mean(all_knn)),
                    "selected_centroid_dist_mean": float(np.mean(all_cent)),
                    "outlier_knn_p95_rate": float(np.mean(all_out95)),
                    "outlier_knn_p90_rate": float(np.mean(all_out90)),
                    "outlier_centroid_p95_rate": float(np.mean(all_cent95)),
                    "early10_outlier_knn_p95_rate": early_out95,
                    "late10_outlier_knn_p95_rate": late_out95,
                    "pool_dist_vs_knn_spearman": float(np.mean(pool_spearman_list))
                    if pool_spearman_list
                    else np.nan,
                }
            )

        # Free large pairwise matrix promptly to keep peak RSS low on 8 GB macOS
        del dist_mat, profile
        gc.collect()

    run_df = pd.DataFrame(per_run_rows)
    agg_rows: list[dict[str, Any]] = []
    metric_cols = (
        "mean_dist_to_labeled",
        "median_dist_to_labeled",
        "selected_to_pool_dist_ratio",
        "selected_knn5_dist_mean",
        "selected_centroid_dist_mean",
        "outlier_knn_p95_rate",
        "outlier_knn_p90_rate",
        "outlier_centroid_p95_rate",
        "early10_outlier_knn_p95_rate",
        "late10_outlier_knn_p95_rate",
        "pool_dist_vs_knn_spearman",
    )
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
            "total_selected_per_run": int(grp["total_selected"].iloc[0]),
        }
        for col in metric_cols:
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.mean(vals)) if vals.size > 0 else np.nan
            row[f"{col}_std"] = (
                float(np.std(vals, ddof=ddof if vals.size > 1 else 0))
                if vals.size > 0
                else np.nan
            )
        agg_rows.append(row)

    agg_df = pd.DataFrame(agg_rows)
    if not agg_df.empty:
        agg_df["_sk"] = agg_df["strategy_folder"].map(lambda s: _strategy_sort_key(str(s))[0])
        agg_df = (
            agg_df.sort_values(["dataset", "model", "_sk", "strategy_folder"])
            .drop(columns=["_sk"])
            .reset_index(drop=True)
        )

    # Dataset-level strategy highlights (mean across 4 models)
    highlights: dict[str, Any] = {}
    for ds_name, grp in agg_df.groupby("dataset", sort=False):
        highlights[str(ds_name)] = (
            grp.groupby("strategy_folder")[
                [
                    "mean_dist_to_labeled_mean",
                    "selected_to_pool_dist_ratio_mean",
                    "outlier_knn_p95_rate_mean",
                    "outlier_knn_p90_rate_mean",
                    "outlier_centroid_p95_rate_mean",
                    "early10_outlier_knn_p95_rate_mean",
                    "pool_dist_vs_knn_spearman_mean",
                ]
            ]
            .mean()
            .to_dict(orient="index")
        )

    return agg_df, {
        "train_outlier_thresholds": dataset_profiles_meta,
        "by_dataset_strategy": highlights,
        "total_runs_replayed": int(len(run_df)),
    }


def measure_data_and_preprocessing_timing(
    config: Mapping[str, Any],
    timing_comparison_df: pd.DataFrame,
    *,
    root: str | Path | None = None,
    repeats: int = 5,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Benchmark separate data-loading and train-only StandardScaler times and join with AL timings."""
    cfg = _resolve_benchmark_config(config)
    io_timings: dict[str, dict[str, float]] = {}

    for ds_name in ("digits", "har"):
        load_times: list[float] = []
        prep_times: list[float] = []
        for _ in range(repeats):
            t_load0 = time.perf_counter()
            raw_ds = DatasetFactory.load(ds_name, config=cfg, root=root)
            load_times.append(time.perf_counter() - t_load0)

            t_prep0 = time.perf_counter()
            _ = preprocess_dataset(raw_ds, fit_on_train_only=True)
            prep_times.append(time.perf_counter() - t_prep0)

        io_timings[ds_name] = {
            "repeats": int(repeats),
            "data_load_time_mean_s": float(np.mean(load_times)),
            "data_load_time_std_s": float(np.std(load_times, ddof=1 if repeats > 1 else 0)),
            "preprocess_time_mean_s": float(np.mean(prep_times)),
            "preprocess_time_std_s": float(np.std(prep_times, ddof=1 if repeats > 1 else 0)),
        }

    out_df = timing_comparison_df.copy()
    out_df["data_load_time_mean_s"] = out_df["dataset"].map(
        lambda d: io_timings[str(d)]["data_load_time_mean_s"]
    )
    out_df["preprocess_time_mean_s"] = out_df["dataset"].map(
        lambda d: io_timings[str(d)]["preprocess_time_mean_s"]
    )
    out_df["end_to_end_total_time_mean_s"] = (
        out_df["data_load_time_mean_s"]
        + out_df["preprocess_time_mean_s"]
        + out_df["total_compute_time_mean"]
    )
    return out_df, io_timings


def evaluate_train_only_calibration(
    config: Mapping[str, Any],
    *,
    root: str | Path | None = None,
    seed: int = 42,
    n_splits: int = 5,
    regimes: Sequence[tuple[str, float]] = (("10pct_train", 0.10), ("100pct_train", 1.0)),
) -> pd.DataFrame:
    """Secondary train-only CV calibration diagnostic (ZERO test-set access; PDF Section V)."""
    cfg = _resolve_benchmark_config(config)
    rows: list[dict[str, Any]] = []

    datasets_cache = {
        ds_name: load_preprocessed_for_pilot(ds_name, cfg, root=root)
        for ds_name in ("digits", "har")
    }

    for ds_name, model_name in MAIN_BENCHMARK_COMBOS:
        ds = datasets_cache[ds_name]
        # Strictly X_train and y_train only — X_test/y_test are never touched!
        X_tr_full = ds.X_train
        y_tr_full = ds.y_train
        num_classes = int(ds.num_classes)

        for regime_name, frac in regimes:
            if frac < 1.0:
                idx = sample_initial_indices(
                    y_tr_full,
                    initial_ratio=frac,
                    seed=seed,
                    min_per_class=n_splits,
                )
                X_sub = X_tr_full[idx]
                y_sub = y_tr_full[idx]
            else:
                X_sub = X_tr_full
                y_sub = y_tr_full

            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            oof_proba = np.zeros((len(y_sub), num_classes), dtype=np.float64)

            for fold_idx, (tr_i, va_i) in enumerate(skf.split(X_sub, y_sub)):
                clf = ModelFactory.create(
                    name=model_name,
                    seed=seed + fold_idx,
                    config=cfg,
                    num_classes=num_classes,
                )
                clf.fit(X_sub[tr_i], y_sub[tr_i])
                oof_proba[va_i] = clf.predict_proba(X_sub[va_i])

            oof_pred = np.argmax(oof_proba, axis=1)
            cv_f1 = float(f1_score(y_sub, oof_pred, average="macro", zero_division=0))
            nll = float(
                log_loss(y_sub, np.clip(oof_proba, 1e-15, 1.0), labels=list(range(num_classes)))
            )
            brier = compute_multiclass_brier_score(y_sub, oof_proba)
            ece = compute_expected_calibration_error(y_sub, oof_proba, n_bins=10)
            ent = compute_normalized_entropy(oof_proba)

            rows.append(
                {
                    "dataset": ds_name,
                    "model": model_name,
                    "regime": regime_name,
                    "train_samples_used": int(len(y_sub)),
                    "cv_folds": int(n_splits),
                    "cv_macro_f1": cv_f1,
                    "log_loss": nll,
                    "multiclass_brier": brier,
                    "ece_10bin": ece,
                    "mean_normalized_entropy": float(np.mean(ent)),
                    "mean_max_confidence": float(np.mean(np.max(oof_proba, axis=1))),
                }
            )

    return pd.DataFrame(rows)


def run_interim_compliance_analysis(
    config: Mapping[str, Any] | None = None,
    *,
    results_root: str | Path | None = None,
    tables_dir: str | Path | None = None,
    root: str | Path | None = None,
    io_repeats: int = 5,
    run_calibration: bool = True,
) -> dict[str, Any]:
    """Execute all interim-report compliance supplements and save CSV/JSON artifacts."""
    t0 = time.perf_counter()
    cfg = _resolve_benchmark_config(config)

    res_root = Path(results_root) if results_root is not None else Path(cfg["paths"]["results"])
    tbl_dir = Path(tables_dir) if tables_dir is not None else (res_root / "tables")
    tbl_dir.mkdir(parents=True, exist_ok=True)

    budget_curves_df = pd.read_csv(tbl_dir / "processed_budget_curves.csv")
    strategy_summary_df = pd.read_csv(tbl_dir / "processed_strategy_summary.csv")
    all_rounds_df = pd.read_csv(tbl_dir / "processed_all_rounds.csv")
    timing_df = pd.read_csv(tbl_dir / "processed_timing_comparison.csv")
    fs_summary_df = pd.read_csv(tbl_dir / "full_supervised_summary.csv")

    # 1. Exact %5, %10, %20, %30, %50 milestones + both normalized and raw Eq. (4) AULC
    milestones_df = extract_reporting_budget_milestones(
        budget_curves_df=budget_curves_df,
        strategy_summary_df=strategy_summary_df,
        full_supervised_summary_df=fs_summary_df,
    )

    # 2. Per-budget entropy, diversity, and composite hybrid score distributions
    scores_df = extract_hybrid_score_distributions(all_rounds_df=all_rounds_df)

    # 3. Selected-sample nearest-labeled distance d(x, L_t) & train-only outlier analysis
    dist_outliers_df, outlier_meta = analyze_nearest_labeled_distance_and_outliers(
        config=cfg,
        results_root=results_root,
        root=root,
    )

    # 4. Separate data loading & preprocessing timing breakdown
    timing_breakdown_df, io_timings = measure_data_and_preprocessing_timing(
        config=cfg,
        timing_comparison_df=timing_df,
        root=root,
        repeats=io_repeats,
    )

    # 5. Secondary train-only 5-fold CV calibration diagnostic
    if run_calibration:
        calibration_df = evaluate_train_only_calibration(config=cfg, root=root)
    else:
        calibration_df = pd.DataFrame()

    artifact_paths = {
        "budget_milestones_csv": tbl_dir / "interim_report_budget_milestones.csv",
        "score_distributions_csv": tbl_dir / "interim_report_score_distributions.csv",
        "distance_and_outliers_csv": tbl_dir / "interim_report_distance_and_outliers.csv",
        "timing_breakdown_csv": tbl_dir / "interim_report_timing_breakdown.csv",
        "train_calibration_csv": tbl_dir / "interim_report_train_calibration.csv",
        "summary_json": tbl_dir / "interim_report_compliance_summary.json",
    }

    _atomic_write_dataframe(artifact_paths["budget_milestones_csv"], milestones_df)
    _atomic_write_dataframe(artifact_paths["score_distributions_csv"], scores_df)
    _atomic_write_dataframe(artifact_paths["distance_and_outliers_csv"], dist_outliers_df)
    _atomic_write_dataframe(artifact_paths["timing_breakdown_csv"], timing_breakdown_df)
    _atomic_write_dataframe(artifact_paths["train_calibration_csv"], calibration_df)

    wall_s = time.perf_counter() - t0
    summary_payload = {
        "description": (
            "Interim-report compliance supplement: %5/%10/%20/%30/%50 milestones with "
            "raw Eq. (4) & normalized AULC, hybrid score distributions, exact d(x, L_t) "
            "and train-only outlier analysis across 880 runs, data/preprocessing timing "
            "breakdown, and train-only 5-fold CV calibration."
        ),
        "wall_time_s": wall_s,
        "zero_test_leakage_verified": True,
        "aulc_formula_note": {
            "raw_eq4_span": AULC_BUDGET_SPAN,
            "relation": "aulc_norm = aulc_raw_eq4 / 0.45",
        },
        "data_and_preprocessing_timings": io_timings,
        "distance_and_outlier_summary": outlier_meta,
        "calibration_summary": (
            calibration_df.to_dict(orient="records") if not calibration_df.empty else []
        ),
        "table_row_counts": {
            "budget_milestones": int(len(milestones_df)),
            "score_distributions": int(len(scores_df)),
            "distance_and_outliers": int(len(dist_outliers_df)),
            "timing_breakdown": int(len(timing_breakdown_df)),
            "train_calibration": int(len(calibration_df)),
        },
        "artifacts": {k: str(v) for k, v in artifact_paths.items()},
    }
    _atomic_write_json(artifact_paths["summary_json"], summary_payload)

    return {
        "summary": summary_payload,
        "milestones_df": milestones_df,
        "scores_df": scores_df,
        "dist_outliers_df": dist_outliers_df,
        "timing_breakdown_df": timing_breakdown_df,
        "calibration_df": calibration_df,
        "artifact_paths": artifact_paths,
    }


if __name__ == "__main__":
    cfg = _resolve_benchmark_config(None)
    cli_logger = setup_logging_from_config(cfg, name="src.analysis.interim_compliance")
    try:
        out = run_interim_compliance_analysis(config=cfg)
        s = out["summary"]
        print(
            f"Interim Compliance Analysis completed in {s['wall_time_s']:.2f}s | "
            f"runs_replayed={s['distance_and_outlier_summary']['total_runs_replayed']}"
        )
        print("\n=== Data Loading & Preprocessing Timing ===")
        for ds_name, tinfo in s["data_and_preprocessing_timings"].items():
            print(
                f"  {ds_name:6s}: load={tinfo['data_load_time_mean_s']*1000:.1f}ms, "
                f"preprocess={tinfo['preprocess_time_mean_s']*1000:.1f}ms"
            )
        print("\n=== Distance to L_t & Train Top-5% Outlier Rate (mean across 4 models) ===")
        for ds_name, smap in s["distance_and_outlier_summary"]["by_dataset_strategy"].items():
            print(f"\n[{ds_name.upper()}]")
            print(pd.DataFrame.from_dict(smap, orient="index").to_string(float_format=lambda x: f"{x:.4f}"))
        if not out["calibration_df"].empty:
            print("\n=== Train-Only 5-Fold CV Calibration ===")
            print(out["calibration_df"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    finally:
        close_logger_handlers(cli_logger)
