"""Unit and integrity tests for Phase 21 Statistical Analysis (Wilcoxon + Holm)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis.statistical_analysis import (
    classify_combined_interpretation,
    classify_practical_magnitude,
    holm_bonferroni_adjust,
    paired_wilcoxon_comparison,
)


def test_holm_bonferroni_adjust_exact_values_and_monotonicity() -> None:
    raw = [0.01, 0.04, 0.03, 0.005]
    # Sorted: 0.005 (*4=0.02), 0.01 (*3=0.03), 0.03 (*2=0.06), 0.04 (*1=0.04 -> max=0.06)
    adj = holm_bonferroni_adjust(raw)
    expected = np.array([0.03, 0.06, 0.06, 0.02])
    assert np.allclose(adj, expected, atol=1e-12)
    assert np.all(adj >= np.asarray(raw) - 1e-12)
    assert np.all((adj >= 0.0) & (adj <= 1.0))


def test_paired_wilcoxon_consistent_win_and_degenerate_tie() -> None:
    # 10/10 consistent positive differences -> exact two-sided p = 2 / 2^10 = 0.001953125
    b = np.linspace(0.90, 0.91, 10)
    a = b + np.linspace(0.010, 0.019, 10)  # all positive, no ties in |d|
    res = paired_wilcoxon_comparison(a, b)
    assert res["n_pairs"] == 10
    assert res["wins_a"] == 10
    assert res["losses_a"] == 0
    assert res["p_raw"] == pytest.approx(2.0 / 1024.0, abs=1e-12)
    assert res["rank_biserial_r"] == pytest.approx(1.0, abs=1e-12)
    assert res["stat_sig_raw"] is True
    assert res["practically_meaningful"] is True
    assert res["practical_magnitude"] == "moderate"

    # Exact identical arrays -> degenerate zero diff, p = 1.0, no warning
    tie_res = paired_wilcoxon_comparison(b, b)
    assert tie_res["p_raw"] == 1.0
    assert tie_res["ties"] == 10
    assert tie_res["rank_biserial_r"] == 0.0
    assert tie_res["stat_sig_raw"] is False
    assert tie_res["practically_meaningful"] is False


def test_separate_statistical_and_practical_significance_quadrants() -> None:
    assert classify_practical_magnitude(0.0010) == "negligible"
    assert classify_practical_magnitude(0.0035) == "small"
    assert classify_practical_magnitude(0.0100) == "moderate"
    assert classify_practical_magnitude(0.0250) == "large"

    assert (
        classify_combined_interpretation(True, True)
        == "statistically_and_practically_significant"
    )
    assert (
        classify_combined_interpretation(True, False)
        == "statistically_significant_only_small_practical"
    )
    assert (
        classify_combined_interpretation(False, True)
        == "practically_notable_not_holm_significant"
    )
    assert (
        classify_combined_interpretation(False, False)
        == "neither_statistically_nor_practically_significant"
    )


def test_phase21_repo_statistical_outputs_integrity_if_present() -> None:
    summary_path = Path("results/stats/phase21_statistical_summary.json")
    if not summary_path.is_file():
        pytest.skip("Phase 21 statistical outputs not generated yet.")

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["families"]["preregistered_primary_m4"]["total_tests"] == 32
    assert payload["families"]["main_dynamic_hybrid_050_vs_baselines"]["total_tests"] == 48
    assert payload["families"]["sensitivity_dynamic_hybrid_075_vs_baselines"]["total_tests"] == 48
    assert payload["families"]["sensitivity_alpha_pairwise"]["total_tests"] == 80
    assert payload["families"]["ablation_component_pairwise"]["total_tests"] == 48
    assert payload["families"]["main_benchmark_all_pairs"]["total_tests"] == 168
    assert payload["families"]["f1_at_50_vs_dynamic_hybrid"]["total_tests"] == 96

    for key, rel_path in payload["artifacts"].items():
        path = Path(rel_path)
        assert path.is_file(), f"Missing Phase 21 artifact: {rel_path}"
        if key.endswith("_csv") and "win_tie_loss" not in key:
            df = pd.read_csv(path)
            assert (df["n_pairs"] == 10).all()
            assert (df["p_holm"] >= df["p_raw"] - 1e-12).all()
            assert ((df["p_holm"] >= 0.0) & (df["p_holm"] <= 1.0)).all()
            assert df["combined_interpretation"].notna().all()
