"""Unit and repository-integrity tests for interim-report compliance supplement."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis.interim_compliance import (
    compute_expected_calibration_error,
    compute_multiclass_brier_score,
    compute_train_outlier_profile,
)


def test_calibration_metrics_perfect_and_uniform_cases() -> None:
    y = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    perfect = np.eye(3, dtype=np.float64)[y]
    assert compute_multiclass_brier_score(y, perfect) == pytest.approx(0.0, abs=1e-12)
    assert compute_expected_calibration_error(y, perfect, n_bins=10) == pytest.approx(
        0.0, abs=1e-12
    )

    # Constant 0.80 confidence when accuracy is 0.50 -> ECE = 0.30
    y_bin = np.array([0, 0, 1, 1], dtype=np.int64)
    proba_over = np.array(
        [[0.8, 0.2], [0.2, 0.8], [0.2, 0.8], [0.8, 0.2]], dtype=np.float64
    )
    assert compute_expected_calibration_error(y_bin, proba_over, n_bins=10) == pytest.approx(
        0.30, abs=1e-12
    )


def test_train_outlier_profile_flags_injected_isolated_outliers() -> None:
    rng = np.random.default_rng(42)
    inliers = rng.normal(loc=0.0, scale=0.2, size=(95, 4))
    outliers = np.full((5, 4), 10.0) + rng.normal(loc=0.0, scale=0.05, size=(5, 4))
    # Give outliers wider separation so k=5 distance is strictly larger than all inliers
    outliers += np.arange(5, dtype=np.float64)[:, None] * 5.0
    X = np.vstack([inliers, outliers])

    prof = compute_train_outlier_profile(X, k_neighbors=5)
    assert prof["is_outlier_knn_p95"][-5:].all()
    assert not prof["is_outlier_knn_p95"][:95].any()
    assert prof["is_outlier_centroid_p95"][-5:].all()


def test_interim_compliance_repo_outputs_integrity_if_present() -> None:
    summary_path = Path("results/tables/interim_report_compliance_summary.json")
    if not summary_path.is_file():
        pytest.skip("Interim compliance outputs not generated yet.")

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["zero_test_leakage_verified"] is True
    assert payload["distance_and_outlier_summary"]["total_runs_replayed"] == 880

    for rel_path in payload["artifacts"].values():
        assert Path(rel_path).is_file(), f"Missing compliance artifact: {rel_path}"

    milestones = pd.read_csv(payload["artifacts"]["budget_milestones_csv"])
    assert len(milestones) == 88
    for pct in ("05", "10", "20", "30", "50"):
        assert f"f1_at_{pct}_mean" in milestones.columns
        assert milestones[f"f1_at_{pct}_mean"].notna().all()
    assert np.allclose(
        milestones["aulc_raw_eq4_mean"],
        milestones["aulc_norm_mean"] * 0.45,
        atol=1e-12,
    )

    dist_df = pd.read_csv(payload["artifacts"]["distance_and_outliers_csv"])
    assert len(dist_df) == 88
    # Random selection must be near the 5% top-5% outlier base rate on both datasets
    for ds_name in ("digits", "har"):
        rand_out = dist_df[
            (dist_df["dataset"] == ds_name) & (dist_df["strategy_folder"] == "random")
        ]["outlier_knn_p95_rate_mean"].mean()
        assert 0.03 <= rand_out <= 0.07

    cal_df = pd.read_csv(payload["artifacts"]["train_calibration_csv"])
    assert len(cal_df) == 16  # 2 datasets x 4 models x 2 regimes
    assert (cal_df["ece_10bin"] >= 0.0).all() and (cal_df["ece_10bin"] <= 1.0).all()
