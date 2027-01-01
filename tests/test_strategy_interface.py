"""Unit tests for Phase 9 Sampling Strategy Interface and Registry."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.active_learning import initialize_active_learning_pool
from src.strategies import BaseStrategy, StrategyRegistry, select_top_k_with_tie_break


class _FirstKStrategy(BaseStrategy):
    """Minimal concrete test strategy selecting the first k unlabeled samples."""

    def __init__(self, seed: int = 42) -> None:
        super().__init__(name="first_k", seed=seed)

    def select(
        self,
        model: Any,
        X_labeled: np.ndarray,
        y_labeled: np.ndarray,
        X_unlabeled: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        del model
        _, _, X_unlab, k = self._validate_inputs(
            X_labeled, y_labeled, X_unlabeled, batch_size
        )
        selected = np.arange(k, dtype=np.int64)
        return self._validate_selected_indices(selected, X_unlab.shape[0], k)


class _NormScoreStrategy(BaseStrategy):
    """Minimal concrete test strategy ranking unlabeled samples by L2 norm."""

    def __init__(self, seed: int = 42) -> None:
        super().__init__(name="norm_score", seed=seed)

    def select(
        self,
        model: Any,
        X_labeled: np.ndarray,
        y_labeled: np.ndarray,
        X_unlabeled: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        del model
        _, _, X_unlab, k = self._validate_inputs(
            X_labeled, y_labeled, X_unlabeled, batch_size
        )
        if k == 0:
            return np.empty(0, dtype=np.int64)
        scores = np.linalg.norm(X_unlab, axis=1)
        selected = self._select_top_k(scores, k)
        return self._validate_selected_indices(selected, X_unlab.shape[0], k)


def test_base_strategy_is_abstract_and_enforces_select_method() -> None:
    with pytest.raises(TypeError):
        BaseStrategy(name="abstract")  # type: ignore[abstract]

    class _IncompleteStrategy(BaseStrategy):
        pass

    with pytest.raises(TypeError):
        _IncompleteStrategy(name="incomplete")  # type: ignore[abstract]


def test_concrete_strategies_are_interchangeable_with_pool_and_oracle() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 4))
    y = np.tile(np.arange(3, dtype=np.int64), 10)

    def run_one_step(strategy: BaseStrategy) -> np.ndarray:
        pool, oracle, _ = initialize_active_learning_pool(
            X, y, initial_ratio=0.20, seed=42
        )
        X_lab, y_lab = pool.get_labeled_data()
        X_unlab = pool.get_unlabeled_data()
        local_pos = strategy.select(
            model=None,
            X_labeled=X_lab,
            y_labeled=y_lab,
            X_unlabeled=X_unlab,
            batch_size=4,
        )
        global_idx = pool.resolve_unlabeled_positions(local_pos)
        labels = oracle.query(global_idx)
        pool.add_labeled_samples(global_idx, labels)
        assert pool.num_labeled == 10
        assert oracle.queried_count == 10
        return global_idx

    idx_first = run_one_step(_FirstKStrategy(seed=42))
    idx_norm = run_one_step(_NormScoreStrategy(seed=42))
    assert idx_first.shape == (4,)
    assert idx_norm.shape == (4,)
    assert not np.array_equal(idx_first, idx_norm)


def test_input_and_output_validation_invariants() -> None:
    strategy = _FirstKStrategy(seed=42)
    X_lab = np.ones((4, 3), dtype=np.float64)
    y_lab = np.array([0, 1, 0, 1], dtype=np.int64)
    X_unlab = np.zeros((2, 3), dtype=np.float64)

    # Clamps batch_size cleanly when unlabeled pool has fewer samples than batch_size
    selected = strategy.select(None, X_lab, y_lab, X_unlab, batch_size=5)
    assert selected.tolist() == [0, 1]

    # Handles empty unlabeled pool and batch_size == 0 cleanly
    assert strategy.select(None, X_lab, y_lab, np.empty((0, 3)), batch_size=3).size == 0
    assert strategy.select(None, X_lab, y_lab, X_unlab, batch_size=0).size == 0

    # Rejects invalid batch_size, mismatched features, and NaN
    with pytest.raises(ValueError, match="batch_size"):
        strategy.select(None, X_lab, y_lab, X_unlab, batch_size=-1)
    with pytest.raises(ValueError, match="Feature count mismatch"):
        strategy.select(None, X_lab, y_lab, np.zeros((2, 5)), batch_size=1)
    bad_unlab = X_unlab.copy()
    bad_unlab[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        strategy.select(None, X_lab, y_lab, bad_unlab, batch_size=1)

    # Rejects invalid outputs in _validate_selected_indices
    with pytest.raises(ValueError, match="duplicates"):
        BaseStrategy._validate_selected_indices(np.array([1, 1]), num_unlabeled=5, expected_count=2)
    with pytest.raises(IndexError):
        BaseStrategy._validate_selected_indices(np.array([0, 5]), num_unlabeled=5, expected_count=2)
    with pytest.raises(ValueError, match="Expected 2"):
        BaseStrategy._validate_selected_indices(np.array([0]), num_unlabeled=5, expected_count=2)


def test_seed_controlled_tie_breaking_preserves_strict_order() -> None:
    # Distinct top scores always win; equal scores break ties via RNG seed
    scores = np.array([0.5, 0.5, 0.5, 0.5, 0.9, 0.5, 0.5, 0.1], dtype=np.float64)

    sel_a = select_top_k_with_tie_break(scores, k=4, rng=np.random.default_rng(42))
    sel_b = select_top_k_with_tie_break(scores, k=4, rng=np.random.default_rng(42))
    sel_c = select_top_k_with_tie_break(scores, k=4, rng=np.random.default_rng(999))

    assert sel_a[0] == 4 and sel_b[0] == 4 and sel_c[0] == 4
    assert 7 not in sel_a and 7 not in sel_c
    assert np.array_equal(sel_a, sel_b)
    assert not np.array_equal(sel_a, sel_c)


def test_strategy_registry_register_create_and_cleanup() -> None:
    try:
        StrategyRegistry.register("test_first_k", _FirstKStrategy)
        assert "test_first_k" in StrategyRegistry.available_strategies()

        instance = StrategyRegistry.create("test_first_k", seed=77)
        assert isinstance(instance, _FirstKStrategy)
        assert instance.get_params() == {"name": "first_k", "seed": 77}

        with pytest.raises(ValueError, match="already registered"):
            StrategyRegistry.register("test_first_k", _FirstKStrategy)

        with pytest.raises(TypeError, match="BaseStrategy"):
            StrategyRegistry.register("bad_cls", dict)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="Unsupported strategy"):
            StrategyRegistry.create("nonexistent_strategy")
    finally:
        StrategyRegistry.unregister("test_first_k")
