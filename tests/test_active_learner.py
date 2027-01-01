"""Unit and integration tests for Phase 12 Active Learning Engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.active_learning import (
    ActiveLearner,
    build_budget_schedule,
)
from src.datasets import Dataset, DatasetFactory
from src.preprocessing import load_processed_dataset, preprocess_dataset
from src.strategies import (
    BaseStrategy,
    DynamicHybridSampling,
    EntropySampling,
    RandomSampling,
)
from src.utils.config import DEFAULT_CONFIG_PATH, load_config


def _make_synthetic_dataset(seed: int = 42) -> Dataset:
    rng = np.random.default_rng(seed)
    X_parts, y_parts = [], []
    for cls in range(4):
        center = np.zeros(8, dtype=np.float64)
        center[cls * 2] = 3.0
        center[cls * 2 + 1] = -1.5
        X_parts.append(rng.normal(loc=center, scale=1.0, size=(40, 8)))
        y_parts.append(np.full(40, cls, dtype=np.int64))
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    perm = rng.permutation(X.shape[0])
    X, y = X[perm], y[perm]
    return Dataset(
        name="synthetic_al",
        X_train=X[:120],
        y_train=y[:120],
        X_test=X[120:],
        y_test=y[120:],
        num_classes=4,
    )


def test_budget_schedule_hits_exact_reporting_budgets_on_digits_and_har() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    rep_budgets = cfg["active_learning"]["reporting_budgets"]

    # Digits: N=1437, 5% -> 50%, batch 1% => 46 rounds hitting exact milestones
    digits_sched = build_budget_schedule(
        num_train=1437,
        initial_count=72,
        initial_ratio=0.05,
        target_budget_ratio=0.50,
        batch_ratio=0.01,
        reporting_budgets=rep_budgets,
    )
    assert len(digits_sched) == 46
    assert digits_sched[0].target_count == 72
    assert digits_sched[-1].target_count == round(1437 * 0.50)  # 718 (banker's rounding of 718.5)
    reporting_counts = [s.target_count for s in digits_sched if s.is_reporting_budget]
    expected_digits_rep = [round(1437 * b) for b in rep_budgets]
    assert reporting_counts == expected_digits_rep
    # All batch increments are 14 or 15 (~1% of 1437)
    diffs = np.diff([s.target_count for s in digits_sched])
    assert set(diffs.tolist()).issubset({14, 15})

    # HAR: N=7352, 5% -> 50%, batch 1% => 46 rounds hitting exact milestones
    har_sched = build_budget_schedule(
        num_train=7352,
        initial_count=368,
        initial_ratio=0.05,
        target_budget_ratio=0.50,
        batch_ratio=0.01,
        reporting_budgets=rep_budgets,
    )
    assert len(har_sched) == 46
    assert har_sched[0].target_count == 368
    assert har_sched[-1].target_count == 3676
    har_rep_counts = [s.target_count for s in har_sched if s.is_reporting_budget]
    expected_har_rep = [round(7352 * b) for b in rep_budgets]
    assert har_rep_counts == expected_har_rep
    har_diffs = np.diff([s.target_count for s in har_sched])
    assert set(har_diffs.tolist()).issubset({73, 74})


def test_active_learner_fresh_model_no_leakage_shared_round0_and_reproducibility(
    tmp_path: Path,
) -> None:
    ds = _make_synthetic_dataset(seed=42)

    # Spy strategy verifying X_test is never exposed and model instance is freshly created
    seen_model_ids: list[int] = []

    class _SpyRandomStrategy(BaseStrategy):
        def __init__(self, seed: int = 42) -> None:
            super().__init__(name="spy_random", seed=seed)

        def select(
            self,
            model: Any,
            X_labeled: np.ndarray,
            y_labeled: np.ndarray,
            X_unlabeled: np.ndarray,
            batch_size: int,
        ) -> np.ndarray:
            seen_model_ids.append(id(model))
            _, _, X_unlab, k = self._validate_inputs(
                X_labeled, y_labeled, X_unlabeled, batch_size
            )
            # Ensure unlabeled data has zero overlap with X_test rows
            assert X_unlab.shape[0] + X_labeled.shape[0] == ds.num_train
            return self._rng.choice(X_unlab.shape[0], size=k, replace=False).astype(np.int64)

    spy_run = ActiveLearner(
        dataset=ds,
        model_name="logistic_regression",
        strategy=_SpyRandomStrategy(seed=42),
        seed=42,
        initial_labeled_ratio=0.10,
        target_budget_ratio=0.30,
        batch_ratio=0.05,
        reporting_budgets=[0.10, 0.20, 0.30],
    ).run()

    # 5 rounds: 10%, 15%, 20%, 25%, 30% -> 4 selections, each seeing a fresh model object
    assert spy_run.num_rounds == 5
    assert len(seen_model_ids) == 4
    assert len(set(seen_model_ids)) == 4

    # All acquired indices across all rounds + initial indices must be strictly unique
    all_acquired = [idx for r in spy_run.records for idx in r.acquired_indices]
    init_list = spy_run.initial_indices.tolist()
    assert len(all_acquired) == len(set(all_acquired))
    assert set(all_acquired).isdisjoint(set(init_list))
    assert len(init_list) + len(all_acquired) == spy_run.final_record.labeled_count

    # Compare Random, Entropy, and Dynamic Hybrid under identical seed:
    # 1) Exact same initial indices and Round 0 metrics
    # 2) Reproducibility on repeated Dynamic Hybrid run
    csv_path = tmp_path / "dh_run.csv"
    json_path = tmp_path / "dh_run.json"

    res_rand = ActiveLearner(
        dataset=ds,
        model_name="logistic_regression",
        strategy=RandomSampling(seed=42),
        seed=42,
        initial_labeled_ratio=0.10,
        target_budget_ratio=0.30,
        batch_ratio=0.05,
        reporting_budgets=[0.10, 0.20, 0.30],
    ).run()

    res_ent = ActiveLearner(
        dataset=ds,
        model_name="logistic_regression",
        strategy=EntropySampling(seed=42),
        seed=42,
        initial_labeled_ratio=0.10,
        target_budget_ratio=0.30,
        batch_ratio=0.05,
        reporting_budgets=[0.10, 0.20, 0.30],
    ).run()

    res_dh_1 = ActiveLearner(
        dataset=ds,
        model_name="logistic_regression",
        strategy=DynamicHybridSampling(alpha=0.50, seed=42),
        seed=42,
        initial_labeled_ratio=0.10,
        target_budget_ratio=0.30,
        batch_ratio=0.05,
        reporting_budgets=[0.10, 0.20, 0.30],
    ).run(csv_path=csv_path, json_path=json_path)

    res_dh_2 = ActiveLearner(
        dataset=ds,
        model_name="logistic_regression",
        strategy=DynamicHybridSampling(alpha=0.50, seed=42),
        seed=42,
        initial_labeled_ratio=0.10,
        target_budget_ratio=0.30,
        batch_ratio=0.05,
        reporting_budgets=[0.10, 0.20, 0.30],
    ).run()

    # Identical initial pool and Round 0 score across all 3 strategies
    assert np.array_equal(res_rand.initial_indices, res_ent.initial_indices)
    assert np.array_equal(res_rand.initial_indices, res_dh_1.initial_indices)
    assert res_rand.records[0].accuracy == pytest.approx(res_ent.records[0].accuracy)
    assert res_rand.records[0].f1_score == pytest.approx(res_dh_1.records[0].f1_score)

    # Bit-for-bit reproducibility across two identical Dynamic Hybrid runs
    for r1, r2 in zip(res_dh_1.records, res_dh_2.records):
        assert r1.acquired_indices == r2.acquired_indices
        assert r1.acquired_labels == r2.acquired_labels
        assert r1.accuracy == pytest.approx(r2.accuracy)
        assert r1.f1_score == pytest.approx(r2.f1_score)

    # Verify saved CSV and JSON integrity
    assert csv_path.is_file() and json_path.is_file()
    df_csv = pd.read_csv(csv_path)
    assert len(df_csv) == 5
    assert df_csv["strategy"].unique().tolist() == ["dynamic_hybrid"]
    assert df_csv["alpha"].iloc[0] == pytest.approx(0.50)
    assert df_csv["is_reporting_budget"].sum() == 3

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["num_rounds"] == 5
    assert len(payload["initial_indices"]) == 12
    assert payload["rounds"][1]["entropy_mean"] is not None
    assert payload["rounds"][1]["diversity_mean"] is not None


def test_active_learner_end_to_end_on_real_digits_subset() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    try:
        ds, _ = load_processed_dataset("digits", processed_dir=cfg["paths"]["data_processed"])
    except FileNotFoundError:
        ds = preprocess_dataset(DatasetFactory.load("digits", config=cfg)).dataset

    run = ActiveLearner(
        dataset=ds,
        model_name="logistic_regression",
        strategy=DynamicHybridSampling(alpha=0.50, seed=42),
        config=cfg,
        seed=42,
        initial_labeled_ratio=0.05,
        target_budget_ratio=0.08,
        batch_ratio=0.01,
        reporting_budgets=[0.05, 0.08],
    ).run()

    assert run.num_rounds == 4  # 5%, 6%, 7%, 8%
    assert run.records[0].labeled_count == 72
    assert run.final_record.labeled_count == round(0.08 * 1437)
    assert run.final_record.f1_score >= 0.85
    assert run.total_training_time > 0.0
    assert run.total_selection_time > 0.0
