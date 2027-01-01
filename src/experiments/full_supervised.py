"""Phase 16 Full Supervised Benchmark (2 datasets x 4 classifiers x 10 seeds = 80 runs)."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.datasets import DatasetFactory
from src.evaluation import Evaluator, measure_training
from src.experiments.experiment_manager import (
    _atomic_write_dataframe,
    _atomic_write_json,
    _utc_now_iso,
)
from src.experiments.pilot import load_preprocessed_for_pilot
from src.experiments.supervised_smoke_test import verify_probabilities
from src.models import ModelFactory
from src.utils.config import DEFAULT_CONFIG_PATH, load_config
from src.utils.logging_utils import setup_logging_from_config
from src.utils.seed import set_seed

logger = logging.getLogger(__name__)

FROZEN_CONFIG_PATH = Path("configs/frozen_benchmark.yaml")


def _resolve_benchmark_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    if config is not None:
        return dict(config)
    if FROZEN_CONFIG_PATH.is_file():
        return load_config(FROZEN_CONFIG_PATH)
    return load_config(DEFAULT_CONFIG_PATH)


def summarize_full_supervised_runs(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed full-supervised runs into Mean ± Std per (dataset, model)."""
    summary_rows: list[dict[str, Any]] = []
    grouped = runs_df.groupby(["dataset", "model"], sort=False)
    for (dataset_name, model_name), grp in grouped:
        n_seeds = int(len(grp))
        ddof = 1 if n_seeds > 1 else 0
        row: dict[str, Any] = {
            "dataset": dataset_name,
            "model": model_name,
            "num_seeds": n_seeds,
            "train_samples": int(grp["train_samples"].iloc[0]),
            "test_samples": int(grp["test_samples"].iloc[0]),
        }
        for col in (
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "training_time",
            "inference_time",
        ):
            vals = grp[col].to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.mean(vals))
            row[f"{col}_std"] = float(np.std(vals, ddof=ddof))
        row["all_proba_valid"] = bool(grp["proba_valid"].all())
        summary_rows.append(row)
    return pd.DataFrame(summary_rows)


def run_full_supervised_benchmark(
    config: Mapping[str, Any] | None = None,
    datasets: Sequence[str] | None = None,
    models: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    output_dir: str | Path | None = None,
    root: str | Path | None = None,
    force: bool = False,
    show_progress: bool = False,
    model_overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Train and evaluate all classifiers on 100% of training data across all seeds."""
    cfg = _resolve_benchmark_config(config)
    dataset_names = (
        tuple(datasets) if datasets is not None else DatasetFactory.available_datasets()
    )
    model_names = (
        tuple(models) if models is not None else ModelFactory.available_models()
    )
    seed_list = tuple(
        int(s) for s in (seeds if seeds is not None else cfg["project"]["seeds"])
    )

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

    runs_csv_path = tables_dir / "full_supervised_runs.csv"
    summary_csv_path = tables_dir / "full_supervised_summary.csv"
    summary_json_path = tables_dir / "full_supervised_summary.json"

    existing_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    if not force and runs_csv_path.is_file():
        prev_df = pd.read_csv(runs_csv_path)
        for rec in prev_df.to_dict(orient="records"):
            key = (str(rec["dataset"]), str(rec["model"]), int(rec["seed"]))
            existing_by_key[key] = rec

    tasks = [
        (ds_name, model_name, seed)
        for ds_name in dataset_names
        for model_name in model_names
        for seed in seed_list
    ]
    dataset_cache = {
        ds_name: load_preprocessed_for_pilot(ds_name, cfg, root=root)
        for ds_name in dataset_names
    }
    evaluators = {
        ds_name: Evaluator(num_classes=dataset_cache[ds_name].num_classes)
        for ds_name in dataset_names
    }

    records: list[dict[str, Any]] = []
    executed_count = 0
    skipped_count = 0

    iterator = tqdm(tasks, desc="full-supervised", unit="run") if show_progress else tasks
    for ds_name, model_name, seed in iterator:
        key = (ds_name, model_name, seed)
        if not force and key in existing_by_key:
            records.append(existing_by_key[key])
            skipped_count += 1
            continue

        ds = dataset_cache[ds_name]
        evaluator = evaluators[ds_name]
        set_seed(seed)

        overrides = (
            dict(model_overrides.get(model_name, {}))
            if model_overrides is not None
            else {}
        )
        model = ModelFactory.create(
            name=model_name,
            seed=seed,
            config=cfg,
            num_classes=ds.num_classes,
            **overrides,
        )

        started_at = _utc_now_iso()
        fitted_model, training_time = measure_training(model, ds.X_train, ds.y_train)
        eval_res = evaluator.evaluate(
            fitted_model,
            ds.X_test,
            ds.y_test,
            training_time=training_time,
        )
        proba = fitted_model.predict_proba(ds.X_test)
        proba_check = verify_probabilities(
            proba,
            expected_samples=ds.num_test,
            expected_classes=ds.num_classes,
        )

        row = {
            "dataset": ds.name,
            "model": model_name,
            "seed": seed,
            "labeled_ratio": 1.0,
            "train_samples": ds.num_train,
            "test_samples": ds.num_test,
            "num_features": ds.num_features,
            "num_classes": ds.num_classes,
            "accuracy": eval_res.accuracy,
            "precision": eval_res.precision,
            "recall": eval_res.recall,
            "f1_score": eval_res.f1_score,
            "training_time": eval_res.training_time,
            "inference_time": eval_res.inference_time,
            "proba_valid": proba_check["proba_valid"],
            "proba_max_row_sum_error": proba_check["proba_max_row_sum_error"],
            "started_at": started_at,
            "finished_at": _utc_now_iso(),
        }
        records.append(row)
        existing_by_key[key] = row
        executed_count += 1

        # Incremental checkpoint after every run for crash safety
        _atomic_write_dataframe(runs_csv_path, pd.DataFrame(records))

        logger.info(
            "Full Supervised [%s | %s | seed=%d] acc=%.4f f1=%.4f train=%.3fs",
            ds.name,
            model_name,
            seed,
            eval_res.accuracy,
            eval_res.f1_score,
            eval_res.training_time,
        )

    runs_df = pd.DataFrame(records)
    _atomic_write_dataframe(runs_csv_path, runs_df)

    summary_df = summarize_full_supervised_runs(runs_df)
    _atomic_write_dataframe(summary_csv_path, summary_df)

    summary_payload = {
        "phase": 16,
        "description": "Full supervised 100%-train reference benchmark with frozen Phase 14 config.",
        "config_frozen": bool(cfg.get("project", {}).get("config_frozen", False)),
        "datasets": list(dataset_names),
        "models": list(model_names),
        "seeds": list(seed_list),
        "total_runs": int(len(runs_df)),
        "executed_runs": executed_count,
        "skipped_runs": skipped_count,
        "all_probabilities_valid": bool(runs_df["proba_valid"].all()),
        "total_training_time_s": float(runs_df["training_time"].sum()),
        "summary_by_dataset_model": summary_df.to_dict(orient="records"),
        "artifacts": {
            "runs_csv": str(runs_csv_path),
            "summary_csv": str(summary_csv_path),
        },
    }
    _atomic_write_json(summary_json_path, summary_payload)

    return {
        "runs_df": runs_df,
        "summary_df": summary_df,
        "summary": summary_payload,
        "runs_csv_path": runs_csv_path,
        "summary_csv_path": summary_csv_path,
        "summary_json_path": summary_json_path,
    }


if __name__ == "__main__":
    cfg = _resolve_benchmark_config(None)
    setup_logging_from_config(cfg, name="src.experiments.full_supervised")
    res = run_full_supervised_benchmark(config=cfg, show_progress=True)
    cols = [
        "dataset",
        "model",
        "num_seeds",
        "accuracy_mean",
        "accuracy_std",
        "f1_score_mean",
        "f1_score_std",
        "training_time_mean",
    ]
    print("\n=== FULL SUPERVISED BENCHMARK SUMMARY (80 RUNS) ===")
    print(res["summary_df"][cols].to_string(index=False))
    print(f"\nTotal runs: {res['summary']['total_runs']}, All proba valid: {res['summary']['all_probabilities_valid']}")
    print(f"Total training time: {res['summary']['total_training_time_s']:.2f}s")
