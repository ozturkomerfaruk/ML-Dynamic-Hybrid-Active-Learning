"""Unit and integrity tests for Phase 22 Visualization System (PNG + PDF)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.experiments.full_supervised import FROZEN_CONFIG_PATH
from src.utils.config import load_config
from src.visualization.benchmark_plots import generate_all_figures

EXPECTED_MAIN_STEMS = (
    "fig01_learning_curves_all_combos",
    "fig02_accuracy_comparison",
    "fig03_macro_f1_comparison",
    "fig04_aulc_comparison",
    "fig05_alpha_sensitivity",
    "fig06_ablation_study",
    "fig07_training_times",
    "fig08_selection_times",
    "fig09_full_supervised_ratio",
    "fig10_seed_distributions",
    "fig11_entropy_diversity_distributions",
    "fig12_outlier_and_distance_analysis",
)


def test_generate_all_figures_into_tmp_dir(tmp_path: Path) -> None:
    if not Path("results/tables/processed_per_run_metrics.csv").is_file():
        pytest.skip("Processed Phase 20 tables not available.")

    cfg = load_config(FROZEN_CONFIG_PATH)
    out = generate_all_figures(config=cfg, figures_dir=tmp_path / "figs")
    manifest = out["manifest"]

    # 12 main figure groups + 8 individual learning curve figures = 20 stems (40 PNG+PDF files)
    assert manifest["total_figure_stems"] == 20
    assert manifest["total_files_generated"] == 40
    assert out["manifest_path"].is_file()

    for stem in EXPECTED_MAIN_STEMS:
        assert stem in manifest["figures"]
        png = Path(manifest["figures"][stem]["png"])
        pdf = Path(manifest["figures"][stem]["pdf"])
        assert png.is_file() and png.stat().st_size > 10_000
        assert pdf.is_file() and pdf.stat().st_size > 5_000


def test_phase22_repo_figures_integrity_if_present() -> None:
    manifest_path = Path("results/figures/phase22_visualization_manifest.json")
    if not manifest_path.is_file():
        pytest.skip("Phase 22 repository figures not generated yet.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["total_figure_stems"] == 20
    assert manifest["total_files_generated"] == 40

    for stem, paths in manifest["figures"].items():
        png = Path(paths["png"])
        pdf = Path(paths["pdf"])
        assert png.is_file() and png.stat().st_size > 10_000, f"Invalid PNG for {stem}"
        assert pdf.is_file() and pdf.stat().st_size > 5_000, f"Invalid PDF for {stem}"
