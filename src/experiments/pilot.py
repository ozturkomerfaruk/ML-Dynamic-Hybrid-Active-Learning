"""Phase 14 pilot experiments, within-train CV evaluation, and Apple M2 optimization."""

from __future__ import annotations

import json
import logging
import os
import platform
import resource
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.active_learning import ActiveLearner
from src.datasets import Dataset, DatasetFactory
from src.evaluation import Evaluator, measure_training
from src.models import ModelFactory
from src.preprocessing import load_processed_dataset, preprocess_dataset
from src.strategies import (
    BaseStrategy,
    DynamicDiversitySampling,
    DynamicHybridSampling,
    EntropySampling,
    LeastConfidenceSampling,
    MarginSampling,
    QueryByCommitteeSampling,
    RandomSampling,
    StaticDiversitySampling,
    StaticHybridSampling,
    compute_min_euclidean_distances,
)
from src.utils.config import DEFAULT_CONFIG_PATH, load_config, merge_configs, save_config
from src.utils.logging_utils import setup_logging_from_config
from src.utils.seed import set_seed

logger = logging.getLogger(__name__)

ALL_PILOT_STRATEGIES: tuple[str, ...] = (
    "random",
    "least_confidence",
    "margin",
    "entropy",
    "static_diversity",
    "qbc",
    "dynamic_hybrid",
    "static_hybrid",
    "dynamic_diversity",
)

DEFAULT_CV_GRIDS: dict[str, list[dict[str, Any]]] = {
    "logistic_regression": [
        {"C": 0.1, "max_iter": 1000, "solver": "lbfgs"},
        {"C": 1.0, "max_iter": 1000, "solver": "lbfgs"},
        {"C": 10.0, "max_iter": 1000, "solver": "lbfgs"},
    ],
    "random_forest": [
        {"n_estimators": 100, "max_depth": None},
        {"n_estimators": 100, "max_depth": 20},
        {"n_estimators": 200, "max_depth": None},
    ],
    "svm": [
        {"kernel": "rbf", "C": 1.0, "gamma": "scale", "probability": True},
        {"kernel": "rbf", "C": 5.0, "gamma": "scale", "probability": True},
        {"kernel": "rbf", "C": 10.0, "gamma": "scale", "probability": True},
    ],
    "xgboost": [
        {
            "n_estimators": 100,
            "max_depth": 4,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "device": "cpu",
            "eval_metric": "mlogloss",
        },
        {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "device": "cpu",
            "eval_metric": "mlogloss",
        },
        {
            "n_estimators": 150,
            "max_depth": 5,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "device": "cpu",
            "eval_metric": "mlogloss",
        },
        {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.1,
            "tree_method": "hist",
            "device": "cpu",
            "eval_metric": "mlogloss",
        },
    ],
}


def get_memory_usage_mb() -> dict[str, float]:
    """Return current RSS and peak RSS in MiB for the active Python process."""
    ru_max = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
    peak_mb = (
        float(ru_max) / (1024.0 * 1024.0)
        if platform.system() == "Darwin"
        else float(ru_max) / 1024.0
    )
    current_mb = peak_mb
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            text=True,
        ).strip()
        if out:
            current_mb = float(int(out)) / 1024.0
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return {"current_rss_mb": current_mb, "peak_rss_mb": peak_mb}


def load_preprocessed_for_pilot(
    dataset_name: str,
    config: Mapping[str, Any],
    root: str | Path | None = None,
) -> Dataset:
    """Load preprocessed dataset from disk or preprocess on the fly."""
    rel_processed = Path(config["paths"]["data_processed"])
    processed_dir = (
        (Path(root) / rel_processed)
        if (root is not None and not rel_processed.is_absolute())
        else rel_processed
    )
    try:
        ds, _ = load_processed_dataset(dataset_name, processed_dir=processed_dir)
        return ds
    except FileNotFoundError:
        raw = DatasetFactory.load(dataset_name, config=config, root=root)
        return preprocess_dataset(raw, fit_on_train_only=True).dataset


def create_strategy_from_config(
    name: str,
    seed: int,
    config: Mapping[str, Any],
    alpha: float | None = None,
) -> BaseStrategy:
    """Instantiate any supported Phase 10/11 strategy with YAML defaults."""
    normalized = name.strip().lower()
    al_cfg = config.get("active_learning", {})
    hw_cfg = config.get("hardware", {})
    chunk_size = int(hw_cfg.get("distance_chunk_size", 512))
    alpha_val = float(alpha if alpha is not None else al_cfg.get("alpha", 0.50))
    committee_size = int(al_cfg.get("qbc_committee_size", 5))

    if normalized == "random":
        return RandomSampling(seed=seed)
    if normalized == "least_confidence":
        return LeastConfidenceSampling(seed=seed)
    if normalized == "margin":
        return MarginSampling(seed=seed)
    if normalized == "entropy":
        return EntropySampling(seed=seed)
    if normalized == "static_diversity":
        return StaticDiversitySampling(seed=seed, distance_chunk_size=chunk_size)
    if normalized == "qbc":
        return QueryByCommitteeSampling(seed=seed, committee_size=committee_size)
    if normalized == "dynamic_hybrid":
        return DynamicHybridSampling(
            alpha=alpha_val, seed=seed, distance_chunk_size=chunk_size
        )
    if normalized == "static_hybrid":
        return StaticHybridSampling(
            alpha=alpha_val, seed=seed, distance_chunk_size=chunk_size
        )
    if normalized == "dynamic_diversity":
        return DynamicDiversitySampling(seed=seed, distance_chunk_size=chunk_size)
    raise ValueError(f"Unsupported strategy: {name!r}")


def evaluate_models_within_train_cv(
    config: Mapping[str, Any] | None = None,
    datasets: Sequence[str] = ("digits", "har"),
    models: Sequence[str] = ModelFactory.SUPPORTED_MODELS,
    param_grids: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    seed: int = 42,
    root: str | Path | None = None,
) -> pd.DataFrame:
    """Evaluate candidate model hyperparameters strictly inside X_train via CV.

    Uses StratifiedKFold(5) on Digits and StratifiedGroupKFold(3) grouped by
    ``train_subjects`` on HAR to prevent both test-set and subject leakage.
    """
    cfg = dict(config) if config is not None else load_config(DEFAULT_CONFIG_PATH)
    grids = param_grids if param_grids is not None else DEFAULT_CV_GRIDS
    n_jobs = int(cfg["hardware"]["n_jobs"])

    rows: list[dict[str, Any]] = []
    for ds_name in datasets:
        ds = load_preprocessed_for_pilot(ds_name, cfg, root=root)
        evaluator = Evaluator(num_classes=ds.num_classes)

        if ds.train_subjects is not None:
            splitter = StratifiedGroupKFold(n_splits=3)
            folds = list(splitter.split(ds.X_train, ds.y_train, groups=ds.train_subjects))
            cv_scheme = "StratifiedGroupKFold(3, subject-disjoint)"
        else:
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            folds = list(splitter.split(ds.X_train, ds.y_train))
            cv_scheme = "StratifiedKFold(5)"

        for model_name in models:
            candidates = grids.get(model_name, [{}])
            for cand_idx, cand_params in enumerate(candidates):
                params = dict(cand_params)
                if model_name in {"random_forest", "xgboost"} and "n_jobs" not in params:
                    params["n_jobs"] = n_jobs

                fold_f1s: list[float] = []
                fold_accs: list[float] = []
                fold_times: list[float] = []

                for fold_idx, (tr_idx, val_idx) in enumerate(folds):
                    set_seed(seed)
                    model = ModelFactory.create(
                        name=model_name,
                        seed=seed,
                        num_classes=ds.num_classes,
                        **params,
                    )
                    fitted, tr_time = measure_training(
                        model, ds.X_train[tr_idx], ds.y_train[tr_idx]
                    )
                    ev = evaluator.evaluate(
                        fitted,
                        ds.X_train[val_idx],
                        ds.y_train[val_idx],
                        training_time=tr_time,
                    )
                    fold_f1s.append(ev.f1_score)
                    fold_accs.append(ev.accuracy)
                    fold_times.append(ev.training_time)

                rows.append(
                    {
                        "dataset": ds.name,
                        "model": model_name,
                        "cv_scheme": cv_scheme,
                        "candidate_id": cand_idx,
                        "params_json": json.dumps(params, sort_keys=True),
                        "cv_macro_f1_mean": float(np.mean(fold_f1s)),
                        "cv_macro_f1_std": float(np.std(fold_f1s)),
                        "cv_accuracy_mean": float(np.mean(fold_accs)),
                        "cv_train_time_mean_s": float(np.mean(fold_times)),
                    }
                )
                logger.info(
                    "CV [%s | %s | cand=%d] F1=%.4f±%.4f time=%.3fs params=%s",
                    ds.name,
                    model_name,
                    cand_idx,
                    float(np.mean(fold_f1s)),
                    float(np.std(fold_f1s)),
                    float(np.mean(fold_times)),
                    params,
                )

    return pd.DataFrame(rows)


def profile_hardware_settings(
    config: Mapping[str, Any] | None = None,
    chunk_sizes: Sequence[int] = (256, 512, 1024),
    thread_counts: Sequence[int] = (1, 2, 4),
    seed: int = 42,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Benchmark chunked distance calculations and CPU thread limits on HAR."""
    cfg = dict(config) if config is not None else load_config(DEFAULT_CONFIG_PATH)
    har = load_preprocessed_for_pilot("har", cfg, root=root)

    # 1. Chunked Euclidean distance benchmark on HAR (~50% split: 3676 ref vs 3676 cand)
    X_ref = har.X_train[:3676]
    X_cand = har.X_train[3676:]
    chunk_results: list[dict[str, Any]] = []
    ref_dists: np.ndarray | None = None

    for csize in chunk_sizes:
        t0 = time.perf_counter()
        dists = compute_min_euclidean_distances(X_cand, X_ref, chunk_size=int(csize))
        elapsed = time.perf_counter() - t0
        if ref_dists is None:
            ref_dists = dists
        max_diff = float(np.abs(dists - ref_dists).max())
        mem = get_memory_usage_mb()
        chunk_results.append(
            {
                "chunk_size": int(csize),
                "elapsed_s": elapsed,
                "max_abs_diff_vs_first": max_diff,
                "rss_mb": mem["current_rss_mb"],
                "peak_rss_mb": mem["peak_rss_mb"],
            }
        )

    # 2. CPU n_jobs scaling benchmark on HAR 25% subset (~1838 samples, typical AL mid-budget)
    n_sub = 1838
    X_sub = har.X_train[:n_sub]
    y_sub = har.y_train[:n_sub]
    thread_results: list[dict[str, Any]] = []

    for model_name in ("random_forest", "xgboost"):
        for nj in thread_counts:
            model = ModelFactory.create(
                name=model_name,
                seed=seed,
                config=cfg,
                num_classes=har.num_classes,
                n_jobs=int(nj),
            )
            _, elapsed = measure_training(model, X_sub, y_sub)
            mem = get_memory_usage_mb()
            thread_results.append(
                {
                    "model": model_name,
                    "n_jobs": int(nj),
                    "sample_count": n_sub,
                    "train_time_s": elapsed,
                    "rss_mb": mem["current_rss_mb"],
                    "peak_rss_mb": mem["peak_rss_mb"],
                }
            )

    return {
        "distance_chunk_benchmark": chunk_results,
        "cpu_thread_benchmark": thread_results,
    }


def run_pilot_matrix(
    config: Mapping[str, Any] | None = None,
    datasets: Sequence[str] = ("digits", "har"),
    models: Sequence[str] = ModelFactory.SUPPORTED_MODELS,
    strategies: Sequence[str] = ALL_PILOT_STRATEGIES,
    seed: int = 42,
    initial_ratio: float = 0.05,
    target_budget_ratio: float = 0.10,
    batch_ratio: float = 0.01,
    root: str | Path | None = None,
) -> pd.DataFrame:
    """Run pilot active learning sweeps across datasets, models, and all strategies."""
    cfg = dict(config) if config is not None else load_config(DEFAULT_CONFIG_PATH)
    rows: list[dict[str, Any]] = []

    for ds_name in datasets:
        ds = load_preprocessed_for_pilot(ds_name, cfg, root=root)
        for model_name in models:
            for strat_name in strategies:
                strategy = create_strategy_from_config(
                    name=strat_name,
                    seed=seed,
                    config=cfg,
                )
                t0 = time.perf_counter()
                run = ActiveLearner(
                    dataset=ds,
                    model_name=model_name,
                    strategy=strategy,
                    config=cfg,
                    seed=seed,
                    initial_labeled_ratio=initial_ratio,
                    target_budget_ratio=target_budget_ratio,
                    batch_ratio=batch_ratio,
                    reporting_budgets=[initial_ratio, target_budget_ratio],
                ).run()
                wall_time = time.perf_counter() - t0
                mem = get_memory_usage_mb()

                rows.append(
                    {
                        "dataset": ds.name,
                        "model": model_name,
                        "strategy": strat_name,
                        "seed": seed,
                        "num_rounds": run.num_rounds,
                        "initial_labeled": run.records[0].labeled_count,
                        "final_labeled": run.final_record.labeled_count,
                        "round0_f1": run.records[0].f1_score,
                        "final_f1": run.final_record.f1_score,
                        "final_accuracy": run.final_record.accuracy,
                        "total_training_time_s": run.total_training_time,
                        "avg_train_time_per_round_s": run.total_training_time / run.num_rounds,
                        "total_selection_time_s": run.total_selection_time,
                        "avg_selection_time_per_step_s": (
                            run.total_selection_time / max(1, run.num_rounds - 1)
                        ),
                        "wall_time_s": wall_time,
                        "current_rss_mb": mem["current_rss_mb"],
                        "peak_rss_mb": mem["peak_rss_mb"],
                    }
                )
                logger.info(
                    "Pilot [%s | %s | %s] F1: %.4f->%.4f train=%.2fs sel=%.2fs peak_rss=%.1fMB",
                    ds.name,
                    model_name,
                    strat_name,
                    run.records[0].f1_score,
                    run.final_record.f1_score,
                    run.total_training_time,
                    run.total_selection_time,
                    mem["peak_rss_mb"],
                )

    return pd.DataFrame(rows)


def freeze_benchmark_config(
    base_config: Mapping[str, Any],
    overrides: Mapping[str, Any] | None = None,
    output_path: str | Path = Path("configs/frozen_benchmark.yaml"),
) -> tuple[dict[str, Any], Path]:
    """Produce and save the frozen main benchmark YAML configuration."""
    frozen = merge_configs(base_config, overrides or {})
    frozen["project"]["config_frozen"] = True
    frozen["project"]["frozen_at_phase"] = 14
    saved = save_config(frozen, output_path)
    return frozen, saved


def run_phase14_pilot(
    config: Mapping[str, Any] | None = None,
    datasets: Sequence[str] = ("digits", "har"),
    models: Sequence[str] = ModelFactory.SUPPORTED_MODELS,
    strategies: Sequence[str] = ALL_PILOT_STRATEGIES,
    seed: int = 42,
    run_cv: bool = True,
    run_hw_profile: bool = True,
    output_dir: str | Path | None = None,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Execute full Phase 14 pilot experiment, profiling, and CV evaluation."""
    cfg = dict(config) if config is not None else load_config(DEFAULT_CONFIG_PATH)

    if output_dir is not None:
        tables_dir = Path(output_dir)
    else:
        rel_tables = Path(cfg["paths"]["results_tables"])
        tables_dir = (
            (Path(root) / rel_tables)
            if (root is not None and not rel_tables.is_absolute())
            else rel_tables
        )
    tables_dir.mkdir(parents=True, exist_ok=True)

    cv_df: pd.DataFrame | None = None
    cv_csv_path: Path | None = None
    if run_cv:
        cv_df = evaluate_models_within_train_cv(
            config=cfg, datasets=datasets, models=models, seed=seed, root=root
        )
        cv_csv_path = tables_dir / "phase14_cv_tuning.csv"
        cv_df.to_csv(cv_csv_path, index=False)

    hw_profile: dict[str, Any] | None = None
    if run_hw_profile:
        hw_profile = profile_hardware_settings(config=cfg, seed=seed, root=root)

    pilot_df = run_pilot_matrix(
        config=cfg,
        datasets=datasets,
        models=models,
        strategies=strategies,
        seed=seed,
        root=root,
    )
    pilot_csv_path = tables_dir / "phase14_pilot_runs.csv"
    pilot_df.to_csv(pilot_csv_path, index=False)

    mem_final = get_memory_usage_mb()
    summary: dict[str, Any] = {
        "phase": 14,
        "seed": seed,
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "hardware_config": cfg["hardware"],
        "models_config": cfg["models"],
        "pilot_runs_completed": int(len(pilot_df)),
        "peak_rss_mb": mem_final["peak_rss_mb"],
        "current_rss_mb": mem_final["current_rss_mb"],
        "hardware_profile": hw_profile,
        "timing_by_dataset_model": (
            pilot_df.groupby(["dataset", "model"], as_index=False)[
                ["avg_train_time_per_round_s", "avg_selection_time_per_step_s", "wall_time_s"]
            ]
            .mean()
            .to_dict(orient="records")
        ),
        "timing_by_strategy": (
            pilot_df.groupby(["dataset", "strategy"], as_index=False)[
                ["total_selection_time_s", "avg_selection_time_per_step_s", "wall_time_s"]
            ]
            .mean()
            .to_dict(orient="records")
        ),
        "artifacts": {
            "cv_csv": str(cv_csv_path) if cv_csv_path is not None else None,
            "pilot_csv": str(pilot_csv_path),
        },
    }

    json_path = tables_dir / "phase14_pilot_summary.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    return {
        "cv_df": cv_df,
        "pilot_df": pilot_df,
        "summary": summary,
        "cv_csv_path": cv_csv_path,
        "pilot_csv_path": pilot_csv_path,
        "json_path": json_path,
    }


if __name__ == "__main__":
    cfg = load_config(DEFAULT_CONFIG_PATH)
    setup_logging_from_config(cfg, name="src.experiments.pilot")
    res = run_phase14_pilot(config=cfg)
    print("\n=== CV SUMMARY ===")
    if res["cv_df"] is not None:
        print(res["cv_df"].to_string(index=False))
    print("\n=== PILOT SUMMARY (mean by dataset & strategy) ===")
    print(
        res["pilot_df"]
        .groupby(["dataset", "strategy"])[
            ["total_training_time_s", "total_selection_time_s", "final_f1"]
        ]
        .mean()
        .to_string()
    )
    print(f"\nPeak RSS: {res['summary']['peak_rss_mb']:.1f} MiB")
