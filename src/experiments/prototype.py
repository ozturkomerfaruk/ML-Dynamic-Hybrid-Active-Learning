"""Phase 13 end-to-end working prototype on Digits + Logistic Regression."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.active_learning import ActiveLearner, ActiveLearningRunResult
from src.datasets import Dataset, DatasetFactory
from src.preprocessing import load_processed_dataset, preprocess_dataset
from src.strategies import (
    BaseStrategy,
    DynamicHybridSampling,
    EntropySampling,
    RandomSampling,
)
from src.utils.config import DEFAULT_CONFIG_PATH, load_config
from src.utils.logging_utils import setup_logging_from_config
from src.visualization.prototype_plots import plot_prototype_learning_curve

logger = logging.getLogger(__name__)

PROTOTYPE_STRATEGIES: tuple[str, ...] = ("random", "entropy", "dynamic_hybrid")


def _load_digits_preprocessed(
    config: Mapping[str, Any],
    root: str | Path | None = None,
) -> Dataset:
    rel_processed = Path(config["paths"]["data_processed"])
    processed_dir = (
        (Path(root) / rel_processed)
        if (root is not None and not rel_processed.is_absolute())
        else rel_processed
    )
    try:
        ds, _ = load_processed_dataset("digits", processed_dir=processed_dir)
        return ds
    except FileNotFoundError:
        raw = DatasetFactory.load("digits", config=config, root=root)
        return preprocess_dataset(raw, fit_on_train_only=True).dataset


def _build_prototype_strategy(
    name: str,
    seed: int,
    alpha: float,
    chunk_size: int,
) -> BaseStrategy:
    if name == "random":
        return RandomSampling(seed=seed)
    if name == "entropy":
        return EntropySampling(seed=seed)
    if name == "dynamic_hybrid":
        return DynamicHybridSampling(
            alpha=alpha,
            seed=seed,
            distance_chunk_size=chunk_size,
        )
    raise ValueError(f"Unsupported prototype strategy: {name!r}")


def _compare_selected_indices(
    runs: Mapping[str, ActiveLearningRunResult],
) -> dict[str, Any]:
    acquired_sets: dict[str, set[int]] = {}
    acquired_ordered: dict[str, list[int]] = {}
    per_strategy_stats: dict[str, dict[str, Any]] = {}

    for name, run in runs.items():
        indices = [idx for rec in run.records for idx in rec.acquired_indices]
        labels = [lbl for rec in run.records for lbl in rec.acquired_labels]
        idx_set = set(indices)
        acquired_sets[name] = idx_set
        acquired_ordered[name] = indices
        per_strategy_stats[name] = {
            "total_acquired": len(indices),
            "unique_acquired": len(idx_set),
            "acquired_class_counts": {
                str(cls): int(labels.count(cls)) for cls in range(10)
            },
            "first_round_indices": list(run.records[1].acquired_indices)
            if len(run.records) > 1
            else [],
        }

    pairwise: dict[str, dict[str, Any]] = {}
    names = list(runs.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            set_a, set_b = acquired_sets[a], acquired_sets[b]
            inter = sorted(set_a & set_b)
            union = set_a | set_b
            jaccard = float(len(inter) / len(union)) if union else 1.0
            pairwise[f"{a}_vs_{b}"] = {
                "overlap_count": len(inter),
                "union_count": len(union),
                "jaccard_similarity": jaccard,
                "shared_indices": inter,
            }

    return {
        "per_strategy": per_strategy_stats,
        "pairwise_overlap": pairwise,
    }


def _assert_runs_match(
    first_runs: Mapping[str, ActiveLearningRunResult],
    second_runs: Mapping[str, ActiveLearningRunResult],
) -> bool:
    for name, run1 in first_runs.items():
        run2 = second_runs[name]
        if not np.array_equal(run1.initial_indices, run2.initial_indices):
            return False
        if len(run1.records) != len(run2.records):
            return False
        for r1, r2 in zip(run1.records, run2.records):
            if r1.acquired_indices != r2.acquired_indices:
                return False
            if r1.acquired_labels != r2.acquired_labels:
                return False
            if not np.isclose(r1.accuracy, r2.accuracy, atol=1e-12):
                return False
            if not np.isclose(r1.f1_score, r2.f1_score, atol=1e-12):
                return False
    return True


def run_prototype_experiment(
    config: Mapping[str, Any] | None = None,
    seed: int = 42,
    initial_ratio: float = 0.05,
    target_budget_ratio: float = 0.10,
    batch_ratio: float = 0.01,
    alpha: float = 0.50,
    output_dir: str | Path | None = None,
    figure_dir: str | Path | None = None,
    root: str | Path | None = None,
    verify_reproducibility: bool = True,
) -> dict[str, Any]:
    """Run the Phase 13 Digits + Logistic Regression prototype across 3 strategies."""
    cfg = dict(config) if config is not None else load_config(DEFAULT_CONFIG_PATH)
    chunk_size = int(cfg["hardware"]["distance_chunk_size"])
    digits = _load_digits_preprocessed(cfg, root=root)

    if output_dir is not None:
        tables_dir = Path(output_dir)
    else:
        rel_tables = Path(cfg["paths"]["results_tables"])
        tables_dir = (
            (Path(root) / rel_tables)
            if (root is not None and not rel_tables.is_absolute())
            else rel_tables
        )
    if figure_dir is not None:
        figs_dir = Path(figure_dir)
    else:
        rel_figs = Path(cfg["paths"]["results_figures"])
        figs_dir = (
            (Path(root) / rel_figs)
            if (root is not None and not rel_figs.is_absolute())
            else rel_figs
        )
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    reporting_budgets = [0.05, 0.10]

    def _execute_all() -> dict[str, ActiveLearningRunResult]:
        executed: dict[str, ActiveLearningRunResult] = {}
        for strat_name in PROTOTYPE_STRATEGIES:
            strategy = _build_prototype_strategy(
                name=strat_name,
                seed=seed,
                alpha=alpha,
                chunk_size=chunk_size,
            )
            learner = ActiveLearner(
                dataset=digits,
                model_name="logistic_regression",
                strategy=strategy,
                config=cfg,
                seed=seed,
                initial_labeled_ratio=initial_ratio,
                target_budget_ratio=target_budget_ratio,
                batch_ratio=batch_ratio,
                reporting_budgets=reporting_budgets,
            )
            executed[strat_name] = learner.run()
        return executed

    runs = _execute_all()

    # Verify identical initial pool and Round 0 scores across all 3 strategies
    ref_init = runs["random"].initial_indices
    ref_r0_f1 = runs["random"].records[0].f1_score
    for strat_name, run in runs.items():
        if not np.array_equal(run.initial_indices, ref_init):
            raise RuntimeError(
                f"Initial pool mismatch for strategy '{strat_name}'."
            )
        if not np.isclose(run.records[0].f1_score, ref_r0_f1, atol=1e-12):
            raise RuntimeError(
                f"Round 0 Macro F1 mismatch for strategy '{strat_name}'."
            )

    reproducibility_verified = False
    if verify_reproducibility:
        runs_repeat = _execute_all()
        reproducibility_verified = _assert_runs_match(runs, runs_repeat)
        if not reproducibility_verified:
            raise RuntimeError("Phase 13 prototype failed reproducibility verification.")

    combined_df = pd.concat(
        [runs[name].dataframe for name in PROTOTYPE_STRATEGIES],
        ignore_index=True,
    )
    csv_path = tables_dir / "phase13_prototype_digits_lr.csv"
    combined_df.to_csv(csv_path, index=False)

    png_path, pdf_path = plot_prototype_learning_curve(
        combined_df,
        figs_dir / "phase13_prototype_macro_f1",
    )

    index_comparison = _compare_selected_indices(runs)

    strategy_summaries: dict[str, dict[str, Any]] = {}
    for name in PROTOTYPE_STRATEGIES:
        run = runs[name]
        f1_curve = [r.f1_score for r in run.records]
        acc_curve = [r.accuracy for r in run.records]
        budgets_pct = [r.target_budget_ratio for r in run.records]
        # Normalized AULC over [initial_ratio, target_budget_ratio] via trapezoidal rule
        span = budgets_pct[-1] - budgets_pct[0]
        aulc_f1 = (
            float(np.trapezoid(f1_curve, budgets_pct) / span)
            if span > 0.0
            else float(f1_curve[0])
        )
        strategy_summaries[name] = {
            "round0_labeled": run.records[0].labeled_count,
            "final_labeled": run.final_record.labeled_count,
            "round0_f1": run.records[0].f1_score,
            "final_f1": run.final_record.f1_score,
            "final_accuracy": run.final_record.accuracy,
            "aulc_macro_f1": aulc_f1,
            "total_training_time": run.total_training_time,
            "total_selection_time": run.total_selection_time,
            "f1_by_round": [
                {
                    "round": r.round_index,
                    "labeled_count": r.labeled_count,
                    "target_budget_ratio": r.target_budget_ratio,
                    "accuracy": r.accuracy,
                    "f1_score": r.f1_score,
                }
                for r in run.records
            ],
        }

    summary_payload = {
        "phase": 13,
        "dataset": "digits",
        "model": "logistic_regression",
        "strategies": list(PROTOTYPE_STRATEGIES),
        "seed": seed,
        "initial_labeled_ratio": initial_ratio,
        "target_budget_ratio": target_budget_ratio,
        "batch_ratio": batch_ratio,
        "alpha": alpha,
        "initial_pool_size": int(ref_init.size),
        "shared_initial_pool_verified": True,
        "reproducibility_verified": reproducibility_verified,
        "strategy_summaries": strategy_summaries,
        "index_comparison": index_comparison,
        "artifacts": {
            "csv": str(csv_path),
            "figure_png": str(png_path),
            "figure_pdf": str(pdf_path),
        },
    }

    json_path = tables_dir / "phase13_prototype_summary.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2, ensure_ascii=False)

    logger.info(
        "Phase 13 prototype completed (reproducible=%s). Saved CSV=%s, Figure=%s",
        reproducibility_verified,
        csv_path,
        png_path,
    )
    return {
        "dataframe": combined_df,
        "summary": summary_payload,
        "csv_path": csv_path,
        "json_path": json_path,
        "figure_png": png_path,
        "figure_pdf": pdf_path,
    }


if __name__ == "__main__":
    cfg = load_config(DEFAULT_CONFIG_PATH)
    setup_logging_from_config(cfg, name="src.experiments.prototype")
    result = run_prototype_experiment(config=cfg)
    cols = [
        "strategy",
        "round",
        "labeled_count",
        "target_budget_ratio",
        "accuracy",
        "f1_score",
        "training_time",
        "selection_time",
    ]
    print(result["dataframe"][cols].to_string(index=False))
    print("\nPairwise index overlap:")
    print(json.dumps(result["summary"]["index_comparison"]["pairwise_overlap"], indent=2))
    print("\nReproducibility verified:", result["summary"]["reproducibility_verified"])
