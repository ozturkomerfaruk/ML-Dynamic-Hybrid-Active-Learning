"""Unit and integration tests for Phase 7 Supervised Learning Smoke Test."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.experiments.supervised_smoke_test import (
    run_supervised_smoke_test,
    verify_probabilities,
)
from src.models import ModelFactory
from src.utils.config import DEFAULT_CONFIG_PATH, load_config


def test_verify_probabilities_accepts_valid_and_rejects_corrupted_matrices() -> None:
    valid = np.array([[0.2, 0.5, 0.3], [0.0, 1.0, 0.0]], dtype=np.float64)
    check = verify_probabilities(valid, expected_samples=2, expected_classes=3)
    assert check["proba_valid"] is True
    assert check["proba_shape"] == [2, 3]
    assert check["proba_max_row_sum_error"] < 1e-12

    with pytest.raises(ValueError, match="shape mismatch"):
        verify_probabilities(valid, expected_samples=2, expected_classes=4)

    bad_sum = np.array([[0.2, 0.5, 0.5], [0.5, 0.5, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="row sums"):
        verify_probabilities(bad_sum, expected_samples=2, expected_classes=3)

    bad_nan = np.array([[np.nan, 0.5, 0.5], [0.5, 0.5, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="NaN or infinite"):
        verify_probabilities(bad_nan, expected_samples=2, expected_classes=3)

    bad_neg = np.array([[-0.2, 0.7, 0.5], [0.5, 0.5, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="out of \\[0, 1\\] bounds"):
        verify_probabilities(bad_neg, expected_samples=2, expected_classes=3)


def test_run_supervised_smoke_test_digits_all_four_models(tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    output = run_supervised_smoke_test(
        config=cfg,
        datasets=("digits",),
        models=ModelFactory.SUPPORTED_MODELS,
        seed=42,
        output_dir=tmp_path,
        model_overrides={
            "random_forest": {"n_estimators": 30},
            "xgboost": {"n_estimators": 30},
        },
    )

    csv_path = output["csv_path"]
    json_path = output["json_path"]
    assert csv_path.is_file()
    assert json_path.is_file()

    df = pd.read_csv(csv_path)
    assert len(df) == 4
    assert set(df["model"].tolist()) == set(ModelFactory.SUPPORTED_MODELS)
    assert (df["proba_rows"] == 360).all()
    assert (df["proba_cols"] == 10).all()
    assert df["proba_valid"].all()
    assert (df["proba_max_row_sum_error"] < 1e-9).all()
    assert (df["training_time"] > 0.0).all()
    assert (df["accuracy"] >= 0.90).all()
    assert (df["f1_score"] >= 0.90).all()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["total_runs"] == 4
    assert payload["all_probabilities_valid"] is True
    for run in payload["runs"]:
        cm = np.asarray(run["confusion_matrix"])
        assert cm.shape == (10, 10)
        assert int(cm.sum()) == 360
