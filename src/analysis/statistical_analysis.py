"""Phase 21 Statistical Analysis: paired Wilcoxon Signed-Rank tests with Holm correction."""

from __future__ import annotations

import itertools
import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from src.experiments.experiment_manager import (
    _atomic_write_dataframe,
    _atomic_write_json,
)
from src.experiments.full_supervised import _resolve_benchmark_config
from src.experiments.main_benchmark import MAIN_BENCHMARK_COMBOS
from src.utils.logging_utils import setup_logging_from_config

logger = logging.getLogger(__name__)

ALPHA_SIGNIFICANCE: float = 0.05
PRACTICAL_DIFF_THRESHOLD: float = 0.005  # 0.50 Macro F1 percentage points
AULC_BUDGET_SPAN: float = 0.45  # 50% - 5% budget span (Eq. 4 raw AULC = norm AULC * 0.45)

PREREGISTERED_PRIMARY_PAIRS: tuple[tuple[str, str], ...] = (
    ("dynamic_hybrid", "random"),
    ("dynamic_hybrid", "entropy"),
    ("dynamic_hybrid", "static_diversity"),
    ("dynamic_hybrid", "static_hybrid"),
)

MAIN_BASELINES: tuple[str, ...] = (
    "random",
    "least_confidence",
    "margin",
    "entropy",
    "static_diversity",
    "qbc",
)

MAIN_SEVEN_STRATEGIES: tuple[str, ...] = (
    "random",
    "least_confidence",
    "margin",
    "entropy",
    "static_diversity",
    "qbc",
    "dynamic_hybrid",
)

SENSITIVITY_FOLDERS: tuple[str, ...] = (
    "dynamic_hybrid_alpha_0.00",
    "dynamic_hybrid_alpha_0.25",
    "dynamic_hybrid",
    "dynamic_hybrid_alpha_0.75",
    "entropy",
)

ABLATION_FOLDERS: tuple[str, ...] = (
    "entropy",
    "dynamic_hybrid_alpha_0.00",
    "static_hybrid",
    "dynamic_hybrid",
)


def holm_bonferroni_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Apply Holm-Bonferroni step-down FWER adjustment to raw p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"p_values must be 1D, got {p.ndim}D.")
    m = p.size
    if m == 0:
        return np.empty(0, dtype=np.float64)
    if not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("All p_values must be finite and lie in [0, 1].")

    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    scaled = sorted_p * np.arange(m, 0, -1, dtype=np.float64)
    # Step-down monotonicity enforcement: p_adj_(k) = min(1, max_{j<=k} (m - j + 1) * p_(j))
    adjusted_sorted = np.minimum(1.0, np.maximum.accumulate(scaled))

    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return adjusted


def classify_practical_magnitude(
    abs_diff: float,
    negligible_threshold: float = 0.002,
    small_threshold: float = 0.005,
    moderate_threshold: float = 0.015,
) -> str:
    """Classify absolute Macro F1 / AULC difference into practical effect tiers."""
    val = abs(float(abs_diff))
    if val < negligible_threshold:
        return "negligible"
    if val < small_threshold:
        return "small"
    if val < moderate_threshold:
        return "moderate"
    return "large"


def classify_combined_interpretation(
    stat_sig_holm: bool,
    practically_meaningful: bool,
) -> str:
    """Separate statistical significance (Holm) from practical performance difference."""
    if stat_sig_holm and practically_meaningful:
        return "statistically_and_practically_significant"
    if stat_sig_holm and not practically_meaningful:
        return "statistically_significant_only_small_practical"
    if not stat_sig_holm and practically_meaningful:
        return "practically_notable_not_holm_significant"
    return "neither_statistically_nor_practically_significant"


def paired_wilcoxon_comparison(
    values_a: Sequence[float],
    values_b: Sequence[float],
    alpha: float = ALPHA_SIGNIFICANCE,
    practical_threshold: float = PRACTICAL_DIFF_THRESHOLD,
) -> dict[str, Any]:
    """Compute paired two-sided Wilcoxon Signed-Rank test and practical effect sizes."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size:
        raise ValueError("values_a and values_b must be 1D arrays of identical length.")
    if a.size == 0:
        raise ValueError("Paired arrays must not be empty.")

    diff = a - b
    n = int(diff.size)
    ddof = 1 if n > 1 else 0

    mean_a = float(np.mean(a))
    std_a = float(np.std(a, ddof=ddof))
    mean_b = float(np.mean(b))
    std_b = float(np.std(b, ddof=ddof))
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=ddof))
    median_diff = float(np.median(diff))

    tol = 1e-12
    nonzero_mask = np.abs(diff) > tol
    wins_a = int(np.sum(diff > tol))
    losses_a = int(np.sum(diff < -tol))
    ties = int(n - wins_a - losses_a)

    # Paired Cohen's d_z (standardized mean difference)
    if std_diff > 1e-15:
        cohens_dz = float(mean_diff / std_diff)
    elif abs(mean_diff) <= tol:
        cohens_dz = 0.0
    else:
        cohens_dz = float(np.sign(mean_diff) * np.inf)

    # Wilcoxon Signed-Rank & matched-pairs rank-biserial correlation
    nz_diff = diff[nonzero_mask]
    if nz_diff.size == 0:
        w_stat = 0.0
        p_raw = 1.0
        rank_biserial_r = 0.0
        wilcoxon_method = "degenerate_all_zero"
    else:
        abs_nz = np.abs(nz_diff)
        ranks = rankdata(abs_nz)
        w_plus = float(ranks[nz_diff > 0.0].sum())
        w_minus = float(ranks[nz_diff < 0.0].sum())
        total_rank_sum = w_plus + w_minus
        rank_biserial_r = float((w_plus - w_minus) / total_rank_sum) if total_rank_sum > 0 else 0.0

        has_ties = len(np.unique(abs_nz)) < abs_nz.size
        method_used = "approx" if has_ties else "exact"
        res = wilcoxon(
            nz_diff,
            zero_method="wilcox",
            alternative="two-sided",
            method=method_used,
        )
        w_stat = float(res.statistic)
        p_raw = float(res.pvalue)
        wilcoxon_method = method_used

    magnitude = classify_practical_magnitude(abs(mean_diff))
    practically_meaningful = bool(abs(mean_diff) >= practical_threshold)
    direction = (
        "tie"
        if abs(mean_diff) <= tol
        else ("method_a_better" if mean_diff > 0.0 else "method_b_better")
    )

    return {
        "n_pairs": n,
        "n_nonzero_pairs": int(nz_diff.size),
        "mean_a": mean_a,
        "std_a": std_a,
        "mean_b": mean_b,
        "std_b": std_b,
        "mean_diff": mean_diff,
        "mean_diff_pp": mean_diff * 100.0,
        "std_diff": std_diff,
        "median_diff": median_diff,
        "min_diff": float(np.min(diff)),
        "max_diff": float(np.max(diff)),
        "wins_a": wins_a,
        "ties": ties,
        "losses_a": losses_a,
        "direction": direction,
        "cohens_dz": cohens_dz,
        "rank_biserial_r": rank_biserial_r,
        "wilcoxon_statistic": w_stat,
        "wilcoxon_method": wilcoxon_method,
        "p_raw": p_raw,
        "stat_sig_raw": bool(p_raw < alpha),
        "practical_magnitude": magnitude,
        "practically_meaningful": practically_meaningful,
    }


def evaluate_comparison_family(
    per_run_df: pd.DataFrame,
    pairs: Sequence[tuple[str, str]],
    metric_col: str = "aulc_macro_f1",
    family_name: str = "comparison",
    combos: Sequence[tuple[str, str]] = MAIN_BENCHMARK_COMBOS,
    alpha: float = ALPHA_SIGNIFICANCE,
    practical_threshold: float = PRACTICAL_DIFF_THRESHOLD,
) -> pd.DataFrame:
    """Run paired Wilcoxon tests across ``combos x pairs`` with per-combo Holm adjustment."""
    rows: list[dict[str, Any]] = []

    for ds_name, model_name in combos:
        sub = per_run_df[
            (per_run_df["dataset"] == ds_name) & (per_run_df["model"] == model_name)
        ]
        if sub.empty:
            continue

        combo_rows: list[dict[str, Any]] = []
        for method_a, method_b in pairs:
            df_a = sub[sub["strategy_folder"] == method_a].sort_values("seed")
            df_b = sub[sub["strategy_folder"] == method_b].sort_values("seed")
            if df_a.empty or df_b.empty:
                continue

            merged = df_a[["seed", metric_col]].merge(
                df_b[["seed", metric_col]],
                on="seed",
                suffixes=("_a", "_b"),
                how="inner",
            )
            if merged.empty:
                continue

            vals_a = merged[f"{metric_col}_a"].to_numpy(dtype=np.float64)
            vals_b = merged[f"{metric_col}_b"].to_numpy(dtype=np.float64)
            stats = paired_wilcoxon_comparison(
                vals_a,
                vals_b,
                alpha=alpha,
                practical_threshold=practical_threshold,
            )
            combo_rows.append(
                {
                    "family": family_name,
                    "metric": metric_col,
                    "dataset": ds_name,
                    "model": model_name,
                    "method_a": method_a,
                    "method_b": method_b,
                    "family_size_m": len(pairs),
                    **stats,
                }
            )

        if not combo_rows:
            continue

        raw_ps = [r["p_raw"] for r in combo_rows]
        holm_ps = holm_bonferroni_adjust(raw_ps)
        for row, p_holm in zip(combo_rows, holm_ps, strict=True):
            stat_holm = bool(p_holm < alpha)
            row["p_holm"] = float(p_holm)
            row["stat_sig_holm"] = stat_holm
            row["combined_interpretation"] = classify_combined_interpretation(
                stat_sig_holm=stat_holm,
                practically_meaningful=bool(row["practically_meaningful"]),
            )
            rows.append(row)

    return pd.DataFrame(rows)


def _summarize_family(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"total_tests": 0}
    quadrants = df["combined_interpretation"].value_counts().to_dict()
    return {
        "total_tests": int(len(df)),
        "stat_sig_raw_count": int(df["stat_sig_raw"].sum()),
        "stat_sig_holm_count": int(df["stat_sig_holm"].sum()),
        "practically_meaningful_count": int(df["practically_meaningful"].sum()),
        "holm_a_better_count": int(
            ((df["stat_sig_holm"]) & (df["mean_diff"] > 0.0)).sum()
        ),
        "holm_b_better_count": int(
            ((df["stat_sig_holm"]) & (df["mean_diff"] < 0.0)).sum()
        ),
        "quadrant_counts": {str(k): int(v) for k, v in quadrants.items()},
    }


def run_statistical_analysis(
    config: Mapping[str, Any] | None = None,
    per_run_csv_path: str | Path | None = None,
    stats_dir: str | Path | None = None,
    alpha: float = ALPHA_SIGNIFICANCE,
    practical_threshold: float = PRACTICAL_DIFF_THRESHOLD,
) -> dict[str, Any]:
    """Execute full Phase 21 paired Wilcoxon + Holm statistical suite and save outputs."""
    t0 = time.perf_counter()
    cfg = _resolve_benchmark_config(config)

    tables_dir = Path(cfg["paths"]["results_tables"])
    out_stats_dir = Path(stats_dir) if stats_dir is not None else Path(cfg["paths"]["results_stats"])
    out_stats_dir.mkdir(parents=True, exist_ok=True)

    per_run_path = (
        Path(per_run_csv_path)
        if per_run_csv_path is not None
        else (tables_dir / "processed_per_run_metrics.csv")
    )
    if not per_run_path.is_file():
        raise FileNotFoundError(
            f"Per-run metrics CSV not found at {per_run_path}. Run Phase 20 first."
        )
    per_run_df = pd.read_csv(per_run_path)

    # Family 0 (Pre-registered primary family from interim report Section IV.C, m=4 per combo = 32 tests):
    # DH vs Random (AL gain), DH vs Entropy (diversity gain), DH vs Static Diversity (entropy+dynamic gain),
    # DH vs Static Hybrid (per-sample dynamic update gain).
    df_primary_m4 = evaluate_comparison_family(
        per_run_df,
        pairs=PREREGISTERED_PRIMARY_PAIRS,
        metric_col="aulc_macro_f1",
        family_name="preregistered_primary_m4",
        alpha=alpha,
        practical_threshold=practical_threshold,
    )
    if not df_primary_m4.empty:
        df_primary_m4["mean_a_raw_aulc"] = df_primary_m4["mean_a"] * AULC_BUDGET_SPAN
        df_primary_m4["mean_b_raw_aulc"] = df_primary_m4["mean_b"] * AULC_BUDGET_SPAN
        df_primary_m4["mean_diff_raw_aulc"] = df_primary_m4["mean_diff"] * AULC_BUDGET_SPAN

    # Family 1: Main Benchmark Dynamic Hybrid (alpha=0.50) vs 6 Baselines (AULC Macro F1)
    pairs_dh050 = [("dynamic_hybrid", b) for b in MAIN_BASELINES]
    df_dh050 = evaluate_comparison_family(
        per_run_df,
        pairs=pairs_dh050,
        metric_col="aulc_macro_f1",
        family_name="main_dynamic_hybrid_050_vs_baselines",
        alpha=alpha,
        practical_threshold=practical_threshold,
    )

    # Family 2: Tuned Dynamic Hybrid (alpha=0.75) vs 6 Baselines (AULC Macro F1)
    pairs_dh075 = [("dynamic_hybrid_alpha_0.75", b) for b in MAIN_BASELINES]
    df_dh075 = evaluate_comparison_family(
        per_run_df,
        pairs=pairs_dh075,
        metric_col="aulc_macro_f1",
        family_name="sensitivity_dynamic_hybrid_075_vs_baselines",
        alpha=alpha,
        practical_threshold=practical_threshold,
    )

    # Family 3: Sensitivity All-Pairs across 5 alphas (10 pairs x 8 combos = 80 tests)
    pairs_sens = list(itertools.combinations(SENSITIVITY_FOLDERS, 2))
    df_sens = evaluate_comparison_family(
        per_run_df,
        pairs=pairs_sens,
        metric_col="aulc_macro_f1",
        family_name="sensitivity_alpha_pairwise",
        alpha=alpha,
        practical_threshold=practical_threshold,
    )

    # Family 4: Ablation All-Pairs across 4 components (6 pairs x 8 combos = 48 tests)
    pairs_abl = [
        ("dynamic_hybrid", "static_hybrid"),
        ("dynamic_hybrid", "dynamic_hybrid_alpha_0.00"),
        ("dynamic_hybrid", "entropy"),
        ("static_hybrid", "dynamic_hybrid_alpha_0.00"),
        ("static_hybrid", "entropy"),
        ("entropy", "dynamic_hybrid_alpha_0.00"),
    ]
    df_abl = evaluate_comparison_family(
        per_run_df,
        pairs=pairs_abl,
        metric_col="aulc_macro_f1",
        family_name="ablation_component_pairwise",
        alpha=alpha,
        practical_threshold=practical_threshold,
    )

    # Family 5: Main Benchmark Complete All-Pairs (21 pairs x 8 combos = 168 tests)
    pairs_main_all = list(itertools.combinations(MAIN_SEVEN_STRATEGIES, 2))
    df_main_all = evaluate_comparison_family(
        per_run_df,
        pairs=pairs_main_all,
        metric_col="aulc_macro_f1",
        family_name="main_benchmark_all_pairs",
        alpha=alpha,
        practical_threshold=practical_threshold,
    )

    # Family 6: Final Budget (@50% Macro F1) for Dynamic Hybrid (0.50 & 0.75) vs 6 Baselines
    df_f50_050 = evaluate_comparison_family(
        per_run_df,
        pairs=pairs_dh050,
        metric_col="f1_at_50",
        family_name="f1_at_50_dynamic_hybrid_050_vs_baselines",
        alpha=alpha,
        practical_threshold=practical_threshold,
    )
    df_f50_075 = evaluate_comparison_family(
        per_run_df,
        pairs=pairs_dh075,
        metric_col="f1_at_50",
        family_name="f1_at_50_dynamic_hybrid_075_vs_baselines",
        alpha=alpha,
        practical_threshold=practical_threshold,
    )
    df_f50 = pd.concat([df_f50_050, df_f50_075], ignore_index=True)

    # Pairwise Win/Tie/Loss matrix across the 8 dataset-model combos for the 7 main strategies
    wtl_rows: list[dict[str, Any]] = []
    for strat in MAIN_SEVEN_STRATEGIES:
        sub_a = df_main_all[df_main_all["method_a"] == strat]
        sub_b = df_main_all[df_main_all["method_b"] == strat]
        holm_wins = int(
            ((sub_a["stat_sig_holm"]) & (sub_a["mean_diff"] > 0.0)).sum()
            + ((sub_b["stat_sig_holm"]) & (sub_b["mean_diff"] < 0.0)).sum()
        )
        holm_losses = int(
            ((sub_a["stat_sig_holm"]) & (sub_a["mean_diff"] < 0.0)).sum()
            + ((sub_b["stat_sig_holm"]) & (sub_b["mean_diff"] > 0.0)).sum()
        )
        total_opponents = int(len(sub_a) + len(sub_b))
        holm_ties = total_opponents - holm_wins - holm_losses
        mean_wins = int(
            (sub_a["mean_diff"] > 0.0).sum() + (sub_b["mean_diff"] < 0.0).sum()
        )
        wtl_rows.append(
            {
                "strategy": strat,
                "total_pairwise_comparisons": total_opponents,
                "holm_sig_wins": holm_wins,
                "holm_non_sig_ties": holm_ties,
                "holm_sig_losses": holm_losses,
                "net_holm_score": holm_wins - holm_losses,
                "raw_mean_wins": mean_wins,
            }
        )
    df_wtl = pd.DataFrame(wtl_rows).sort_values(
        ["net_holm_score", "raw_mean_wins"], ascending=False
    ).reset_index(drop=True)

    artifact_paths = {
        "preregistered_primary_m4_csv": out_stats_dir / "wilcoxon_preregistered_primary_m4.csv",
        "main_vs_dh050_csv": out_stats_dir / "wilcoxon_main_vs_dynamic_hybrid_050.csv",
        "main_vs_dh075_csv": out_stats_dir / "wilcoxon_main_vs_dynamic_hybrid_075.csv",
        "sensitivity_pairwise_csv": out_stats_dir / "wilcoxon_sensitivity_pairwise.csv",
        "ablation_pairwise_csv": out_stats_dir / "wilcoxon_ablation_pairwise.csv",
        "main_all_pairs_csv": out_stats_dir / "wilcoxon_main_all_pairs.csv",
        "f1_at_50_vs_dh_csv": out_stats_dir / "wilcoxon_f1_at_50_vs_dynamic_hybrid.csv",
        "main_win_tie_loss_csv": out_stats_dir / "main_benchmark_holm_win_tie_loss.csv",
        "summary_json": out_stats_dir / "phase21_statistical_summary.json",
    }

    _atomic_write_dataframe(artifact_paths["preregistered_primary_m4_csv"], df_primary_m4)
    _atomic_write_dataframe(artifact_paths["main_vs_dh050_csv"], df_dh050)
    _atomic_write_dataframe(artifact_paths["main_vs_dh075_csv"], df_dh075)
    _atomic_write_dataframe(artifact_paths["sensitivity_pairwise_csv"], df_sens)
    _atomic_write_dataframe(artifact_paths["ablation_pairwise_csv"], df_abl)
    _atomic_write_dataframe(artifact_paths["main_all_pairs_csv"], df_main_all)
    _atomic_write_dataframe(artifact_paths["f1_at_50_vs_dh_csv"], df_f50)
    _atomic_write_dataframe(artifact_paths["main_win_tie_loss_csv"], df_wtl)

    # Extract focused ablation dynamic-update & alpha=0.75 vs alpha=0.50 / entropy highlights
    dyn_vs_static = df_abl[
        (df_abl["method_a"] == "dynamic_hybrid") & (df_abl["method_b"] == "static_hybrid")
    ]
    a075_vs_a050 = df_sens[
        (df_sens["method_a"] == "dynamic_hybrid")
        & (df_sens["method_b"] == "dynamic_hybrid_alpha_0.75")
    ]
    a075_vs_ent = df_dh075[df_dh075["method_b"] == "entropy"]

    wall_s = time.perf_counter() - t0
    summary_payload = {
        "phase": 21,
        "description": (
            "Paired Wilcoxon Signed-Rank statistical tests with Holm-Bonferroni FWER "
            "correction and separate statistical vs practical significance evaluation."
        ),
        "wall_time_s": wall_s,
        "significance_alpha": alpha,
        "practical_diff_threshold_f1": practical_threshold,
        "min_exact_two_sided_p_for_n10": float(2.0 / (2**10)),
        "families": {
            "preregistered_primary_m4": _summarize_family(df_primary_m4),
            "main_dynamic_hybrid_050_vs_baselines": _summarize_family(df_dh050),
            "sensitivity_dynamic_hybrid_075_vs_baselines": _summarize_family(df_dh075),
            "sensitivity_alpha_pairwise": _summarize_family(df_sens),
            "ablation_component_pairwise": _summarize_family(df_abl),
            "main_benchmark_all_pairs": _summarize_family(df_main_all),
            "f1_at_50_vs_dynamic_hybrid": _summarize_family(df_f50),
        },
        "key_hypotheses": {
            "dynamic_hybrid_050_vs_random_holm_wins": int(
                (
                    (df_dh050["method_b"] == "random")
                    & (df_dh050["stat_sig_holm"])
                    & (df_dh050["mean_diff"] > 0.0)
                ).sum()
            ),
            "dynamic_hybrid_050_vs_static_diversity_holm_wins": int(
                (
                    (df_dh050["method_b"] == "static_diversity")
                    & (df_dh050["stat_sig_holm"])
                    & (df_dh050["mean_diff"] > 0.0)
                ).sum()
            ),
            "dynamic_hybrid_075_vs_random_holm_wins": int(
                (
                    (df_dh075["method_b"] == "random")
                    & (df_dh075["stat_sig_holm"])
                    & (df_dh075["mean_diff"] > 0.0)
                ).sum()
            ),
            "dynamic_hybrid_075_vs_050_holm_wins": int(
                ((a075_vs_a050["stat_sig_holm"]) & (a075_vs_a050["mean_diff"] < 0.0)).sum()
            ),
            "dynamic_hybrid_075_vs_entropy_summary": [
                {
                    "dataset": str(r["dataset"]),
                    "model": str(r["model"]),
                    "mean_diff": float(r["mean_diff"]),
                    "p_raw": float(r["p_raw"]),
                    "p_holm": float(r["p_holm"]),
                    "stat_sig_holm": bool(r["stat_sig_holm"]),
                    "practical_magnitude": str(r["practical_magnitude"]),
                    "combined_interpretation": str(r["combined_interpretation"]),
                }
                for _, r in a075_vs_ent.iterrows()
            ],
            "ablation_dynamic_vs_static_summary": [
                {
                    "dataset": str(r["dataset"]),
                    "model": str(r["model"]),
                    "mean_diff": float(r["mean_diff"]),
                    "p_raw": float(r["p_raw"]),
                    "p_holm": float(r["p_holm"]),
                    "stat_sig_holm": bool(r["stat_sig_holm"]),
                    "practical_magnitude": str(r["practical_magnitude"]),
                    "combined_interpretation": str(r["combined_interpretation"]),
                }
                for _, r in dyn_vs_static.iterrows()
            ],
        },
        "main_benchmark_holm_win_tie_loss": df_wtl.to_dict(orient="records"),
        "artifacts": {k: str(v) for k, v in artifact_paths.items()},
    }
    _atomic_write_json(artifact_paths["summary_json"], summary_payload)

    return {
        "summary": summary_payload,
        "df_primary_m4": df_primary_m4,
        "df_dh050": df_dh050,
        "df_dh075": df_dh075,
        "df_sens": df_sens,
        "df_abl": df_abl,
        "df_main_all": df_main_all,
        "df_f50": df_f50,
        "df_wtl": df_wtl,
        "artifact_paths": artifact_paths,
    }


if __name__ == "__main__":
    cfg = _resolve_benchmark_config(None)
    setup_logging_from_config(cfg, name="src.analysis.statistical_analysis")
    out = run_statistical_analysis(config=cfg)
    s = out["summary"]
    print(f"Phase 21 Statistical Analysis completed in {s['wall_time_s']:.2f}s")
    print("\n=== Main Benchmark Holm Win/Tie/Loss (7 strategies, 21 pairs x 8 combos = 168 tests) ===")
    print(out["df_wtl"].to_string(index=False))
    print("\n=== Dynamic Hybrid (alpha=0.50) vs 6 Baselines (AULC Macro F1, Holm m=6) ===")
    cols = [
        "dataset",
        "model",
        "method_b",
        "mean_diff",
        "wins_a",
        "p_raw",
        "p_holm",
        "stat_sig_holm",
        "practical_magnitude",
        "combined_interpretation",
    ]
    print(out["df_dh050"][cols].to_string(index=False))
    print("\n=== Dynamic Hybrid (alpha=0.75) vs Entropy (AULC Macro F1, Holm m=6) ===")
    print(
        out["df_dh075"][out["df_dh075"]["method_b"] == "entropy"][cols].to_string(
            index=False
        )
    )
    print("\n=== Ablation: Dynamic Hybrid vs Static Hybrid (AULC Macro F1, Holm m=6) ===")
    print(
        out["df_abl"][
            (out["df_abl"]["method_a"] == "dynamic_hybrid")
            & (out["df_abl"]["method_b"] == "static_hybrid")
        ][cols].to_string(index=False)
    )
