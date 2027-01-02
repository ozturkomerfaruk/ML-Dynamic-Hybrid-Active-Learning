"""Unit and integrity tests for Phase 18 Sensitivity Analysis (alpha grid)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.experiments.experiment_manager import ExperimentManager
from src.experiments.full_supervised import FROZEN_CONFIG_PATH
from src.experiments.main_benchmark import MAIN_BENCHMARK_COMBOS
from src.experiments.sensitivity import (
    DEFAULT_ALPHA_GRID,
    build_sensitivity_specs,
    run_sensitivity_analysis,
)
from src.utils.config import load_config


def test_build_sensitivity_specs_canonical_400_and_reuse_mapping() -> None:
    cfg = load_config(FROZEN_CONFIG_PATH)
    entries = build_sensitivity_specs(cfg)

    assert len(entries) == 400  # 2 datasets x 4 models x 5 alphas x 10 seeds
    assert len({e["spec"].experiment_id for e in entries}) == 400

    reused_entries = [e for e in entries if e["reused_from_main_benchmark"]]
    new_entries = [e for e in entries if not e["reused_from_main_benchmark"]]
    assert len(reused_entries) == 160  # 80 alpha=0.50 + 80 alpha=1.00 (entropy)
    assert len(new_entries) == 240  # 80 alpha=0.00 + 80 alpha=0.25 + 80 alpha=0.75

    folder_by_alpha = {
        e["sensitivity_alpha"]: e["spec"].strategy_folder
        for e in entries
        if e["spec"].dataset == "digits"
        and e["spec"].model == "logistic_regression"
        and e["spec"].seed == 42
    }
    assert folder_by_alpha == {
        0.0: "dynamic_hybrid_alpha_0.00",
        0.25: "dynamic_hybrid_alpha_0.25",
        0.50: "dynamic_hybrid",
        0.75: "dynamic_hybrid_alpha_0.75",
        1.0: "entropy",
    }


def test_run_sensitivity_analysis_reuses_alpha_050_and_entropy(tmp_path: Path) -> None:
    cfg = load_config(FROZEN_CONFIG_PATH)
    res_root = tmp_path / "results"
    mgr = ExperimentManager(config=cfg, results_root=res_root)

    # Simulate Phase 17 already having completed dynamic_hybrid (0.50) and entropy
    for seed in (42, 123):
        mgr.run_experiment(
            dataset="digits",
            model="logistic_regression",
            strategy="dynamic_hybrid",
            seed=seed,
            alpha=0.50,
            initial_labeled_ratio=0.05,
            target_budget_ratio=0.08,
            batch_ratio=0.01,
        )
        mgr.run_experiment(
            dataset="digits",
            model="logistic_regression",
            strategy="entropy",
            seed=seed,
            initial_labeled_ratio=0.05,
            target_budget_ratio=0.08,
            batch_ratio=0.01,
        )

    out = run_sensitivity_analysis(
        config=cfg,
        combos=(("digits", "logistic_regression"),),
        alphas=DEFAULT_ALPHA_GRID,
        seeds=(42, 123),
        results_root=res_root,
        initial_labeled_ratio=0.05,
        target_budget_ratio=0.08,
        batch_ratio=0.01,
        show_progress=False,
    )

    summary = out["summary"]
    assert summary["total_expected_runs"] == 10
    assert summary["completed_runs"] == 10
    assert summary["missing_or_incomplete_runs"] == 0
    # Exactly 6 new runs (alpha=0.0, 0.25, 0.75 x 2 seeds) and 4 skipped/reused (0.50, 1.0 x 2 seeds)
    assert summary["executed_this_invocation"] == 6
    assert summary["skipped_this_invocation"] == 4

    summary_df = out["summary_df"]
    assert list(summary_df["sensitivity_alpha"]) == [0.0, 0.25, 0.50, 0.75, 1.0]
    assert (summary_df["num_seeds"] == 2).all()

    # Round-0 F1 must be identical across all 5 alphas for every seed
    cons_df = out["consolidated_df"]
    r0 = cons_df[cons_df["round"] == 0]
    for seed, grp in r0.groupby("seed"):
        assert len(grp) == 5
        assert np.allclose(grp["f1_score"].to_numpy(), grp["f1_score"].iloc[0]), f"seed {seed}"


def test_phase18_repo_400_runs_integrity_if_present() -> None:
    cons_path = Path("results/tables/sensitivity_consolidated.csv")
    manifest_path = Path("results/tables/sensitivity_manifest.csv")
    summary_path = Path("results/tables/sensitivity_summary.csv")
    json_path = Path("results/tables/sensitivity_summary.json")
    if not cons_path.is_file():
        pytest.skip("Phase 18 400-run sensitivity artifacts not generated yet.")

    cons_df = pd.read_csv(cons_path)
    manifest_df = pd.read_csv(manifest_path)
    summary_df = pd.read_csv(summary_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))

    assert payload["total_expected_runs"] == 400
    assert payload["completed_runs"] == 400
    assert payload["missing_or_incomplete_runs"] == 0
    assert len(manifest_df) == 400
    assert (manifest_df["status"] == "completed").all()
    assert len(cons_df) == 400 * 46  # 18,400 rows
    assert cons_df[["accuracy", "precision", "recall", "f1_score"]].notna().all().all()
    assert len(summary_df) == len(MAIN_BENCHMARK_COMBOS) * 5  # 40 rows
    assert (summary_df["num_seeds"] == 10).all()

    # Verify all 5 alphas share exact round-0 F1 for every (dataset, model, seed)
    r0 = cons_df[cons_df["round"] == 0]
    for (ds, mdl, seed), grp in r0.groupby(["dataset", "model", "seed"]):
        assert len(grp) == 5, f"Missing alpha at round 0 for {(ds, mdl, seed)}"
        assert np.allclose(grp["f1_score"].to_numpy(), grp["f1_score"].iloc[0])
