"""Unit and integrity tests for Phase 19 Ablation Study (4 components, 320 runs)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.active_learning import ActiveLearner
from src.experiments.ablation import (
    ABLATION_VARIANTS,
    build_ablation_specs,
    run_ablation_study,
)
from src.experiments.experiment_manager import ExperimentManager
from src.experiments.full_supervised import FROZEN_CONFIG_PATH
from src.experiments.main_benchmark import MAIN_BENCHMARK_COMBOS
from src.experiments.pilot import load_preprocessed_for_pilot
from src.strategies import DynamicDiversitySampling, DynamicHybridSampling
from src.utils.config import load_config


def test_build_ablation_specs_canonical_320_and_reuse_mapping() -> None:
    cfg = load_config(FROZEN_CONFIG_PATH)
    entries = build_ablation_specs(cfg)

    assert len(entries) == 320  # 2 datasets x 4 models x 4 variants x 10 seeds
    assert len({e["spec"].experiment_id for e in entries}) == 320

    reused_entries = [e for e in entries if e["reused_from_prior_phase"]]
    new_entries = [e for e in entries if not e["reused_from_prior_phase"]]
    assert len(reused_entries) == 240  # 80 entropy + 80 dynamic_diversity(a=0) + 80 dynamic_hybrid
    assert len(new_entries) == 80  # 80 static_hybrid

    folder_by_variant = {
        e["ablation_variant"]: (e["spec"].strategy_folder, e["reused_from_phase"])
        for e in entries
        if e["spec"].dataset == "digits"
        and e["spec"].model == "logistic_regression"
        and e["spec"].seed == 42
    }
    assert folder_by_variant == {
        "entropy": ("entropy", 17),
        "dynamic_diversity": ("dynamic_hybrid_alpha_0.00", 18),
        "static_hybrid": ("static_hybrid", None),
        "dynamic_hybrid": ("dynamic_hybrid", 17),
    }


def test_dynamic_diversity_and_alpha_zero_are_bit_exact_in_active_learner() -> None:
    """Verify reusing Phase 18 alpha=0.00 for dynamic_diversity introduces zero approximation."""
    cfg = load_config(FROZEN_CONFIG_PATH)
    ds = load_preprocessed_for_pilot("digits", cfg)

    run_dd = ActiveLearner(
        dataset=ds,
        model_name="logistic_regression",
        strategy=DynamicDiversitySampling(seed=42, distance_chunk_size=512),
        config=cfg,
        seed=42,
        initial_labeled_ratio=0.05,
        target_budget_ratio=0.09,
        batch_ratio=0.01,
    ).run()
    run_a0 = ActiveLearner(
        dataset=ds,
        model_name="logistic_regression",
        strategy=DynamicHybridSampling(alpha=0.0, seed=42, distance_chunk_size=512),
        config=cfg,
        seed=42,
        initial_labeled_ratio=0.05,
        target_budget_ratio=0.09,
        batch_ratio=0.01,
    ).run()

    assert np.array_equal(run_dd.initial_indices, run_a0.initial_indices)
    assert run_dd.num_rounds == run_a0.num_rounds
    for r_dd, r_a0 in zip(run_dd.records, run_a0.records, strict=True):
        assert r_dd.acquired_indices == r_a0.acquired_indices
        assert r_dd.acquired_labels == r_a0.acquired_labels
        assert r_dd.f1_score == pytest.approx(r_a0.f1_score, abs=1e-12)
        assert r_dd.accuracy == pytest.approx(r_a0.accuracy, abs=1e-12)


def test_run_ablation_study_reuses_prior_components_and_runs_static_hybrid(
    tmp_path: Path,
) -> None:
    cfg = load_config(FROZEN_CONFIG_PATH)
    res_root = tmp_path / "results"
    mgr = ExperimentManager(config=cfg, results_root=res_root)

    # Pre-populate the 3 reused variants from Phases 17 & 18
    for seed in (42, 123):
        mgr.run_experiment(
            dataset="digits",
            model="logistic_regression",
            strategy="entropy",
            seed=seed,
            initial_labeled_ratio=0.05,
            target_budget_ratio=0.08,
            batch_ratio=0.01,
        )
        mgr.run_experiment(
            dataset="digits",
            model="logistic_regression",
            strategy="dynamic_hybrid",
            seed=seed,
            alpha=0.0,
            initial_labeled_ratio=0.05,
            target_budget_ratio=0.08,
            batch_ratio=0.01,
        )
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

    out = run_ablation_study(
        config=cfg,
        combos=(("digits", "logistic_regression"),),
        variants=ABLATION_VARIANTS,
        seeds=(42, 123),
        results_root=res_root,
        initial_labeled_ratio=0.05,
        target_budget_ratio=0.08,
        batch_ratio=0.01,
        show_progress=False,
    )

    summary = out["summary"]
    assert summary["total_expected_runs"] == 8
    assert summary["completed_runs"] == 8
    assert summary["missing_or_incomplete_runs"] == 0
    # Only static_hybrid (2 seeds) executed; 6 runs reused from prior phases
    assert summary["executed_this_invocation"] == 2
    assert summary["skipped_this_invocation"] == 6
    assert len(summary["component_effects"]) == 1
    assert summary["component_effects"][0]["dynamic_update_effect_aulc"] is not None

    summary_df = out["summary_df"]
    assert list(summary_df["ablation_variant"]) == list(ABLATION_VARIANTS)
    assert (summary_df["num_seeds"] == 2).all()

    # Round-0 F1 must be identical across all 4 variants per seed
    cons_df = out["consolidated_df"]
    r0 = cons_df[cons_df["round"] == 0]
    for seed, grp in r0.groupby("seed"):
        assert len(grp) == 4
        assert np.allclose(grp["f1_score"].to_numpy(), grp["f1_score"].iloc[0]), f"seed {seed}"


def test_phase19_repo_320_runs_integrity_if_present() -> None:
    cons_path = Path("results/tables/ablation_consolidated.csv")
    manifest_path = Path("results/tables/ablation_manifest.csv")
    summary_path = Path("results/tables/ablation_summary.csv")
    json_path = Path("results/tables/ablation_summary.json")
    if not cons_path.is_file():
        pytest.skip("Phase 19 320-run ablation artifacts not generated yet.")

    cons_df = pd.read_csv(cons_path)
    manifest_df = pd.read_csv(manifest_path)
    summary_df = pd.read_csv(summary_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))

    assert payload["total_expected_runs"] == 320
    assert payload["completed_runs"] == 320
    assert payload["missing_or_incomplete_runs"] == 0
    assert len(manifest_df) == 320
    assert (manifest_df["status"] == "completed").all()
    assert len(cons_df) == 320 * 46  # 14,720 rows
    assert cons_df[["accuracy", "precision", "recall", "f1_score"]].notna().all().all()
    assert len(summary_df) == len(MAIN_BENCHMARK_COMBOS) * 4  # 32 rows
    assert (summary_df["num_seeds"] == 10).all()

    # Verify all 4 ablation variants share exact round-0 F1 per (dataset, model, seed)
    r0 = cons_df[cons_df["round"] == 0]
    for (ds, mdl, seed), grp in r0.groupby(["dataset", "model", "seed"]):
        assert len(grp) == 4, f"Missing ablation variant at round 0 for {(ds, mdl, seed)}"
        assert np.allclose(grp["f1_score"].to_numpy(), grp["f1_score"].iloc[0])
