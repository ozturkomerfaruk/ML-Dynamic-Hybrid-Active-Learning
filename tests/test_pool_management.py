"""Unit and integration tests for Phase 8 Active Learning Pool Management."""

from __future__ import annotations

import numpy as np
import pytest

from src.active_learning import (
    Oracle,
    PoolManager,
    initialize_active_learning_pool,
    sample_initial_indices,
)
from src.datasets import DatasetFactory
from src.preprocessing import load_processed_dataset, preprocess_dataset
from src.utils.config import DEFAULT_CONFIG_PATH, load_config


def test_initial_sampling_covers_all_classes_and_is_seed_reproducible() -> None:
    # Imbalanced synthetic dataset: class 3 has only 2 samples out of 100
    y = np.array([0] * 48 + [1] * 30 + [2] * 20 + [3] * 2, dtype=np.int64)

    idx_a = sample_initial_indices(y, initial_ratio=0.05, seed=42)
    idx_b = sample_initial_indices(y, initial_ratio=0.05, seed=42)
    idx_other = sample_initial_indices(y, initial_ratio=0.05, seed=123)

    assert idx_a.shape == (5,)
    assert np.array_equal(idx_a, idx_b)
    assert not np.array_equal(idx_a, idx_other)
    assert np.unique(idx_a).size == 5
    # All 4 classes must be represented at least once
    assert set(np.unique(y[idx_a]).tolist()) == {0, 1, 2, 3}


def test_oracle_isolates_ground_truth_and_blocks_repeat_queries() -> None:
    y_true = np.array([0, 2, 1, 2, 0, 1], dtype=np.int64)
    oracle = Oracle(y_true)

    # No public attribute exposes unqueried labels
    assert not hasattr(oracle, "y_train")
    assert not hasattr(oracle, "y_true")
    assert "0, 2, 1" not in repr(oracle)

    # Mutating original external array must not alter Oracle's internal labels
    y_true[0] = 9
    revealed = oracle.query([0, 3])
    assert revealed.tolist() == [0, 2]
    assert oracle.queried_count == 2
    assert oracle.has_queried(0) is True
    assert oracle.has_queried(1) is False
    assert oracle.queried_indices.tolist() == [0, 3]

    # Re-querying an already revealed index must fail
    with pytest.raises(ValueError, match="already queried"):
        oracle.query([3, 4])

    # Duplicate indices inside one query must fail
    with pytest.raises(ValueError, match="Duplicate"):
        oracle.query([1, 1])

    # Out-of-bounds index must fail
    with pytest.raises(IndexError):
        oracle.query([6])


def test_pool_manager_operations_invariants_and_duplicate_protection() -> None:
    X = np.arange(40, dtype=np.float64).reshape(20, 2)
    y = np.tile(np.arange(4, dtype=np.int64), 5)

    pool, oracle, init_idx = initialize_active_learning_pool(
        X, y, initial_ratio=0.20, seed=42
    )

    assert pool.num_total == 20
    assert pool.num_labeled == 4
    assert pool.num_unlabeled == 16
    assert pool.get_labeled_ratio() == pytest.approx(0.20)
    assert np.array_equal(pool.initial_indices, init_idx)

    X_lab, y_lab = pool.get_labeled_data()
    X_unlab = pool.get_unlabeled_data()
    unlab_idx = pool.get_unlabeled_indices()

    assert X_lab.shape == (4, 2)
    assert y_lab.shape == (4,)
    assert X_unlab.shape == (16, 2)
    assert unlab_idx.shape == (16,)
    assert np.array_equal(X_unlab, X[unlab_idx])
    assert set(init_idx.tolist()).isdisjoint(set(unlab_idx.tolist()))
    assert set(init_idx.tolist()) | set(unlab_idx.tolist()) == set(range(20))

    # Mutating returned copies must not corrupt internal pool state
    X_lab[0, 0] = -999.0
    X_unlab[0, 0] = -888.0
    assert pool.get_labeled_data()[0][0, 0] != -999.0
    assert pool.get_unlabeled_data()[0, 0] != -888.0

    # Resolve local strategy positions -> query Oracle -> update pool
    selected_global = pool.resolve_unlabeled_positions([0, 5, 10])
    revealed_labels = oracle.query(selected_global)
    pool.add_labeled_samples(selected_global, revealed_labels)

    assert pool.num_labeled == 7
    assert pool.num_unlabeled == 13
    assert pool.get_labeled_ratio() == pytest.approx(7 / 20)
    assert oracle.queried_count == 7
    assert set(pool.get_labeled_indices().tolist()).isdisjoint(
        set(pool.get_unlabeled_indices().tolist())
    )
    assert np.array_equal(
        pool.get_unlabeled_data(), X[pool.get_unlabeled_indices()]
    )

    # Re-adding an already labeled sample must raise ValueError
    with pytest.raises(ValueError, match="already in the labeled pool"):
        pool.add_labeled_samples([int(selected_global[0])], [0])

    # Duplicate indices in a single update must raise ValueError
    rem = pool.get_unlabeled_indices()
    with pytest.raises(ValueError, match="Duplicate"):
        pool.add_labeled_samples([int(rem[0]), int(rem[0])], [0, 1])

    # Length mismatch between indices and labels must raise ValueError
    with pytest.raises(ValueError, match="lengths do not match"):
        pool.add_labeled_samples([int(rem[0]), int(rem[1])], [0])


@pytest.mark.parametrize(
    "dataset_name,expected_total,expected_initial,expected_classes",
    [
        ("digits", 1437, 72, 10),
        ("har", 7352, 368, 6),
    ],
)
def test_pool_management_on_real_digits_and_har_datasets(
    dataset_name: str,
    expected_total: int,
    expected_initial: int,
    expected_classes: int,
) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    try:
        ds, _ = load_processed_dataset(dataset_name, processed_dir=cfg["paths"]["data_processed"])
    except FileNotFoundError:
        ds = preprocess_dataset(DatasetFactory.load(dataset_name, config=cfg)).dataset

    pool_1, oracle_1, init_1 = initialize_active_learning_pool(
        ds.X_train,
        ds.y_train,
        initial_ratio=cfg["active_learning"]["initial_labeled_ratio"],
        seed=42,
    )
    pool_2, _, init_2 = initialize_active_learning_pool(
        ds.X_train,
        ds.y_train,
        initial_ratio=cfg["active_learning"]["initial_labeled_ratio"],
        seed=42,
    )

    # Identical initial pool across two strategies under same seed
    assert np.array_equal(init_1, init_2)
    assert np.array_equal(pool_1.get_labeled_indices(), pool_2.get_labeled_indices())

    assert pool_1.num_total == expected_total
    assert pool_1.num_labeled == expected_initial
    assert pool_1.num_unlabeled == expected_total - expected_initial
    assert pool_1.get_labeled_ratio() == pytest.approx(expected_initial / expected_total)

    _, y_lab = pool_1.get_labeled_data()
    assert np.unique(y_lab).size == expected_classes

    # Simulate 3 acquisition rounds of 1% batch size
    batch_size = max(1, int(round(expected_total * cfg["active_learning"]["batch_ratio"])))
    rng = np.random.default_rng(42)
    for _ in range(3):
        unlab_count = pool_1.num_unlabeled
        local_pos = rng.choice(unlab_count, size=batch_size, replace=False)
        global_idx = pool_1.resolve_unlabeled_positions(local_pos)
        labels = oracle_1.query(global_idx)
        pool_1.add_labeled_samples(global_idx, labels)

    assert pool_1.num_labeled == expected_initial + 3 * batch_size
    assert oracle_1.queried_count == pool_1.num_labeled
    assert pool_1.num_labeled + pool_1.num_unlabeled == expected_total
    assert set(pool_1.get_labeled_indices().tolist()).isdisjoint(
        set(pool_1.get_unlabeled_indices().tolist())
    )
    X_lab_final, y_lab_final = pool_1.get_labeled_data()
    labeled_idx = pool_1.get_labeled_indices()
    assert np.array_equal(X_lab_final, ds.X_train[labeled_idx])
    assert np.array_equal(y_lab_final, ds.y_train[labeled_idx])
