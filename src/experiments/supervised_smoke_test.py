"""Phase 7 supervised learning smoke test across Digits and HAR for all 4 models."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.datasets import Dataset, DatasetFactory
from src.evaluation import Evaluator, measure_training
from src.models import ModelFactory
from src.preprocessing import load_processed_dataset, preprocess_dataset
from src.utils.config import DEFAULT_CONFIG_PATH, load_config
from src.utils.logging_utils import setup_logging_from_config
from src.utils.seed import set_seed

logger = logging.getLogger(__name__)


def verify_probabilities(
    proba: np.ndarray,
    expected_samples: int,
    expected_classes: int,
    atol: float = 1e-9,
) -> dict[str, Any]:
    """Validate predicted probability shape, bounds, finiteness, and unit row sums."""
    arr = np.asarray(proba, dtype=np.float64)
    expected_shape = (expected_samples, expected_classes)
    if arr.shape != expected_shape:
        raise ValueError(
            f"Probability matrix shape mismatch: expected {expected_shape}, got {arr.shape}."
        )
    if not np.isfinite(arr).all():
        raise ValueError("Probability matrix contains NaN or infinite values.")
    if arr.min() < -atol or arr.max() > 1.0 + atol:
        raise ValueError(
            f"Probabilities out of [0, 1] bounds: min={arr.min()}, max={arr.max()}."
        )

    row_sums = arr.sum(axis=1)
    max_error = float(np.abs(row_sums - 1.0).max())
    if not np.allclose(row_sums, 1.0, atol=atol):
        raise ValueError(
            f"Probability row sums deviate from 1.0 (max abs error={max_error:.3e})."
        )

    return {
        "proba_shape": list(arr.shape),
        "proba_valid": True,
        "proba_max_row_sum_error": max_error,
    }


def _load_ready_dataset(
    name: str,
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
        dataset, _ = load_processed_dataset(name, processed_dir=processed_dir)
        return dataset
    except FileNotFoundError:
        raw = DatasetFactory.load(name, config=config, root=root)
        return preprocess_dataset(raw, fit_on_train_only=True).dataset


def run_supervised_smoke_test(
    config: Mapping[str, Any] | None = None,
    datasets: Sequence[str] | None = None,
    models: Sequence[str] | None = None,
    seed: int | None = None,
    output_dir: str | Path | None = None,
    root: str | Path | None = None,
    model_overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Train and evaluate all classifiers on Digits and HAR (100% train split)."""
    cfg = dict(config) if config is not None else load_config(DEFAULT_CONFIG_PATH)
    run_seed = int(seed if seed is not None else cfg["project"]["seed"])
    dataset_names = (
        tuple(datasets) if datasets is not None else DatasetFactory.available_datasets()
    )
    model_names = (
        tuple(models) if models is not None else ModelFactory.available_models()
    )

    if output_dir is not None:
        out_dir = Path(output_dir)
    else:
        rel_tables = Path(cfg["paths"]["results_tables"])
        out_dir = (
            (Path(root) / rel_tables)
            if (root is not None and not rel_tables.is_absolute())
            else rel_tables
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    detailed_records: list[dict[str, Any]] = []

    for ds_name in dataset_names:
        dataset = _load_ready_dataset(ds_name, config=cfg, root=root)
        evaluator = Evaluator(num_classes=dataset.num_classes)

        for model_name in model_names:
            set_seed(run_seed)
            overrides = (
                dict(model_overrides.get(model_name, {}))
                if model_overrides is not None
                else {}
            )
            model = ModelFactory.create(
                name=model_name,
                seed=run_seed,
                config=cfg,
                num_classes=dataset.num_classes,
                **overrides,
            )

            logger.info(
                "Smoke test: dataset=%s model=%s seed=%d",
                dataset.name,
                model_name,
                run_seed,
            )
            fitted_model, training_time = measure_training(
                model, dataset.X_train, dataset.y_train
            )
            eval_res = evaluator.evaluate(
                fitted_model,
                dataset.X_test,
                dataset.y_test,
                training_time=training_time,
            )
            proba = fitted_model.predict_proba(dataset.X_test)
            proba_check = verify_probabilities(
                proba,
                expected_samples=dataset.num_test,
                expected_classes=dataset.num_classes,
            )

            row = {
                "dataset": dataset.name,
                "model": model_name,
                "seed": run_seed,
                "train_samples": dataset.num_train,
                "test_samples": dataset.num_test,
                "num_features": dataset.num_features,
                "num_classes": dataset.num_classes,
                "accuracy": eval_res.accuracy,
                "precision": eval_res.precision,
                "recall": eval_res.recall,
                "f1_score": eval_res.f1_score,
                "training_time": eval_res.training_time,
                "inference_time": eval_res.inference_time,
                "proba_rows": proba_check["proba_shape"][0],
                "proba_cols": proba_check["proba_shape"][1],
                "proba_valid": proba_check["proba_valid"],
                "proba_max_row_sum_error": proba_check["proba_max_row_sum_error"],
            }
            rows.append(row)
            detailed_records.append(
                {
                    **row,
                    "confusion_matrix": (
                        eval_res.confusion_matrix.tolist()
                        if eval_res.confusion_matrix is not None
                        else None
                    ),
                }
            )
            logger.info(
                "Completed %s / %s -> acc=%.4f macro_f1=%.4f train_time=%.3fs proba_err=%.2e",
                dataset.name,
                model_name,
                eval_res.accuracy,
                eval_res.f1_score,
                eval_res.training_time,
                proba_check["proba_max_row_sum_error"],
            )

    df = pd.DataFrame(rows)
    csv_path = out_dir / "supervised_smoke_test.csv"
    json_path = out_dir / "supervised_smoke_test.json"

    df.to_csv(csv_path, index=False)
    payload = {
        "phase": 7,
        "description": "Supervised learning smoke test with initial YAML hyperparameters (pre-tuning).",
        "seed": run_seed,
        "total_runs": len(detailed_records),
        "all_probabilities_valid": all(r["proba_valid"] for r in detailed_records),
        "runs": detailed_records,
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    return {
        "results": df,
        "csv_path": csv_path,
        "json_path": json_path,
        "payload": payload,
    }


if __name__ == "__main__":
    cfg = load_config(DEFAULT_CONFIG_PATH)
    setup_logging_from_config(cfg, name="src.experiments.supervised_smoke_test")
    output = run_supervised_smoke_test(config=cfg)
    print(output["results"].to_string(index=False))
