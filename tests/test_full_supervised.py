"""Unit and integrity tests for Phase 16 Full Supervised Benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.experiments.full_supervised import (
    FROZEN_CONFIG_PATH,
    run_full_supervised_benchmark,
)
from src.utils.config import load_config


def test_full_supervised_runner_and_resume_on_digits_subset(tmp_path: Path) -> None:
    cfg = load_config(FROZEN_CONFIG_PATH)
    res1 = run_full_supervised_benchmark(
        config=cfg,
        datasets=("digits",),
        models=("logistic_regression", "random_forest"),
        seeds=(42, 123),
        output_dir=tmp_path,
        show_progress=False,
        model_overrides={"random_forest": {"n_estimators": 20}},
    )

    assert res1["runs_csv_path"].is_file()
    assert res1["summary_csv_path"].is_file()
    assert res1["summary_json_path"].is_file()
    assert res1["summary"]["total_runs"] == 4
    assert res1["summary"]["executed_runs"] == 4
    assert res1["summary"]["skipped_runs"] == 0
    assert res1["summary"]["all_probabilities_valid"] is True
    assert len(res1["summary_df"]) == 2
    assert (res1["summary_df"]["f1_score_mean"] >= 0.90).all()

    # Re-running without force skips all 4 completed runs
    res2 = run_full_supervised_benchmark(
        config=cfg,
        datasets=("digits",),
        models=("logistic_regression", "random_forest"),
        seeds=(42, 123),
        output_dir=tmp_path,
        show_progress=False,
    )
    assert res2["summary"]["executed_runs"] == 0
    assert res2["summary"]["skipped_runs"] == 4


def test_phase16_repo_artifacts_integrity_if_present() -> None:
    runs_path = Path("results/tables/full_supervised_runs.csv")
    summary_path = Path("results/tables/full_supervised_summary.csv")
    json_path = Path("results/tables/full_supervised_summary.json")
    if not runs_path.is_file():
        pytest.skip("Full supervised 80-run artifacts not generated yet.")

    runs_df = pd.read_csv(runs_path)
    summary_df = pd.read_csv(summary_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))

    assert len(runs_df) == 80
    assert set(runs_df["dataset"].unique().tolist()) == {"digits", "har"}
    assert set(runs_df["model"].unique().tolist()) == {
        "logistic_regression",
        "random_forest",
        "svm",
        "xgboost",
    }
    assert runs_df["seed"].nunique() == 10
    assert runs_df["proba_valid"].all()
    assert (runs_df["labeled_ratio"] == 1.0).all()
    assert len(summary_df) == 8
    assert (summary_df["num_seeds"] == 10).all()
    assert payload["total_runs"] == 80
    assert payload["all_probabilities_valid"] is True
