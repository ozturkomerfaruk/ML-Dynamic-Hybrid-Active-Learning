"""Integration tests for Phase 13 End-to-End Prototype on Digits + Logistic Regression."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.experiments.prototype import run_prototype_experiment
from src.utils.config import DEFAULT_CONFIG_PATH, load_config


def test_phase13_prototype_end_to_end_reproducibility_and_artifacts(
    tmp_path: Path,
) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    output = run_prototype_experiment(
        config=cfg,
        seed=42,
        initial_ratio=0.05,
        target_budget_ratio=0.10,
        batch_ratio=0.01,
        alpha=0.50,
        output_dir=tmp_path / "tables",
        figure_dir=tmp_path / "figures",
        verify_reproducibility=True,
    )

    assert output["csv_path"].is_file()
    assert output["json_path"].is_file()
    assert output["figure_png"].is_file() and output["figure_png"].stat().st_size > 0
    assert output["figure_pdf"].is_file() and output["figure_pdf"].stat().st_size > 0

    df = pd.read_csv(output["csv_path"])
    assert len(df) == 18  # 3 strategies x 6 rounds (5%, 6%, 7%, 8%, 9%, 10%)
    assert set(df["strategy"].unique().tolist()) == {
        "random",
        "entropy",
        "dynamic_hybrid",
    }

    # Exact labeled sample counts across all 3 strategies
    for strat in ("random", "entropy", "dynamic_hybrid"):
        sub = df[df["strategy"] == strat].sort_values("round")
        assert sub["labeled_count"].tolist() == [72, 86, 101, 115, 129, 144]

    # Identical Round 0 Macro F1 across all 3 strategies (shared initial pool)
    round0_f1s = df[df["round"] == 0]["f1_score"].tolist()
    assert round0_f1s[0] == pytest.approx(round0_f1s[1])
    assert round0_f1s[0] == pytest.approx(round0_f1s[2])

    summary = json.loads(output["json_path"].read_text(encoding="utf-8"))
    assert summary["shared_initial_pool_verified"] is True
    assert summary["reproducibility_verified"] is True

    overlaps = summary["index_comparison"]["pairwise_overlap"]
    assert set(overlaps.keys()) == {
        "random_vs_entropy",
        "random_vs_dynamic_hybrid",
        "entropy_vs_dynamic_hybrid",
    }
    # Strategies must select genuinely distinct index sets
    for pair_info in overlaps.values():
        assert 0 <= pair_info["overlap_count"] < 72
        assert 0.0 <= pair_info["jaccard_similarity"] < 1.0
