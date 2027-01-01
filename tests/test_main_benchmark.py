"""Unit and integrity tests for Phase 17 Main Benchmark (560 runs)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.experiments.full_supervised import FROZEN_CONFIG_PATH
from src.experiments.main_benchmark import (
    MAIN_BENCHMARK_COMBOS,
    MAIN_BENCHMARK_STRATEGIES,
    build_main_benchmark_specs,
    run_main_benchmark,
)
from src.utils.config import load_config


def test_build_main_benchmark_specs_canonical_560_order() -> None:
    cfg = load_config(FROZEN_CONFIG_PATH)
    specs = build_main_benchmark_specs(cfg)

    assert len(specs) == 560
    assert len({s.experiment_id for s in specs}) == 560

    # Verify exact block ordering: 70 runs per (dataset, model) combo
    for block_idx, (ds_name, model_name) in enumerate(MAIN_BENCHMARK_COMBOS):
        block = specs[block_idx * 70 : (block_idx + 1) * 70]
        assert all(s.dataset == ds_name and s.model == model_name for s in block)
        assert [s.strategy for s in block[::10]] == list(MAIN_BENCHMARK_STRATEGIES)


def test_run_main_benchmark_mini_subset_in_tmp_path(tmp_path: Path) -> None:
    cfg = load_config(FROZEN_CONFIG_PATH)
    res = run_main_benchmark(
        config=cfg,
        combos=(("digits", "logistic_regression"),),
        strategies=("random", "entropy", "dynamic_hybrid"),
        seeds=(42, 123),
        results_root=tmp_path / "results",
        initial_labeled_ratio=0.05,
        target_budget_ratio=0.10,
        batch_ratio=0.01,
        show_progress=False,
    )

    assert res["summary"]["completed_runs"] == 6
    assert res["summary"]["missing_or_incomplete_runs"] == 0
    assert len(res["summary_df"]) == 3
    assert (res["summary_df"]["num_seeds"] == 2).all()
    assert res["summary_df"]["aulc_macro_f1_mean"].notna().all()
    assert res["summary_df"]["f1_at_10_mean"].notna().all()


def test_phase17_repo_560_runs_integrity_if_present() -> None:
    cons_path = Path("results/tables/main_benchmark_consolidated.csv")
    manifest_path = Path("results/tables/main_benchmark_manifest.csv")
    summary_path = Path("results/tables/main_benchmark_summary.csv")
    json_path = Path("results/tables/main_benchmark_summary.json")
    if not cons_path.is_file():
        pytest.skip("Phase 17 560-run main benchmark artifacts not generated yet.")

    cons_df = pd.read_csv(cons_path)
    manifest_df = pd.read_csv(manifest_path)
    summary_df = pd.read_csv(summary_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))

    assert payload["total_expected_runs"] == 560
    assert payload["completed_runs"] == 560
    assert payload["missing_or_incomplete_runs"] == 0
    assert len(manifest_df) == 560
    assert (manifest_df["status"] == "completed").all()
    assert len(cons_df) == 560 * 46  # 25,760 rows
    assert cons_df[["accuracy", "precision", "recall", "f1_score"]].notna().all().all()
    assert len(summary_df) == 56  # 2 datasets x 4 models x 7 strategies
    assert (summary_df["num_seeds"] == 10).all()
