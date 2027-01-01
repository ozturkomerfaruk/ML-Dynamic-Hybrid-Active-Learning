"""Comprehensive unit and mathematical equivalence tests for Phase 11 Hybrid Algorithms."""

from __future__ import annotations

import numpy as np
import pytest

from src.active_learning import initialize_active_learning_pool
from src.datasets import DatasetFactory
from src.models import ModelFactory
from src.preprocessing import load_processed_dataset, preprocess_dataset
from src.strategies import (
    DynamicDiversitySampling,
    DynamicHybridSampling,
    EntropySampling,
    StaticDiversitySampling,
    StaticHybridSampling,
    StrategyRegistry,
    compute_min_euclidean_distances,
    compute_normalized_entropy,
    minmax_normalize_distances,
)
from src.utils.config import DEFAULT_CONFIG_PATH, load_config


class _FixedProbaModel:
    """Deterministic stub model returning a predetermined probability matrix."""

    def __init__(self, probabilities: np.ndarray) -> None:
        self._proba = np.asarray(probabilities, dtype=np.float64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._proba[: X.shape[0]].copy()


def test_hybrid_and_ablation_strategies_registered_and_default_alpha() -> None:
    registered = set(StrategyRegistry.available_strategies())
    assert {"dynamic_hybrid", "static_hybrid", "dynamic_diversity"}.issubset(registered)

    dh = DynamicHybridSampling()
    sh = StaticHybridSampling()
    dd = DynamicDiversitySampling()

    assert dh.alpha == pytest.approx(0.50)
    assert sh.alpha == pytest.approx(0.50)
    assert dd.alpha == pytest.approx(0.0)

    with pytest.raises(ValueError, match="alpha"):
        DynamicHybridSampling(alpha=-0.1)
    with pytest.raises(ValueError, match="alpha"):
        DynamicHybridSampling(alpha=1.1)
    with pytest.raises(ValueError, match="alpha"):
        StaticHybridSampling(alpha=True)  # type: ignore[arg-type]


def test_minmax_normalize_distances_standard_and_equal_edge_case() -> None:
    norm = minmax_normalize_distances(np.array([2.0, 4.0, 6.0, 10.0]))
    assert np.allclose(norm, [0.0, 0.25, 0.50, 1.0])

    # All equal distances must return exact zeros without NaN or division by zero
    eq_norm = minmax_normalize_distances(np.array([5.0, 5.0, 5.0, 5.0]))
    assert np.array_equal(eq_norm, np.zeros(4, dtype=np.float64))

    single_norm = minmax_normalize_distances(np.array([3.5]))
    assert np.array_equal(single_norm, np.zeros(1, dtype=np.float64))


def test_alpha_one_matches_entropy_sampling_exact_and_tied() -> None:
    rng = np.random.default_rng(42)
    X_lab = rng.normal(size=(10, 4))
    y_lab = np.tile(np.arange(2, dtype=np.int64), 5)
    X_unlab = rng.normal(size=(20, 4))

    # Include exact ties in probabilities so tie-breaking equivalence is also verified
    probs = rng.dirichlet(np.ones(4), size=20)
    probs[3] = probs[0].copy()
    probs[7] = np.full(4, 0.25)
    probs[11] = np.full(4, 0.25)
    probs[15] = np.full(4, 0.25)
    model = _FixedProbaModel(probs)

    for seed in (42, 123, 999):
        sel_dh = DynamicHybridSampling(alpha=1.0, seed=seed).select(
            model, X_lab, y_lab, X_unlab, batch_size=8
        )
        sel_sh = StaticHybridSampling(alpha=1.0, seed=seed).select(
            model, X_lab, y_lab, X_unlab, batch_size=8
        )
        sel_ent = EntropySampling(seed=seed).select(
            model, X_lab, y_lab, X_unlab, batch_size=8
        )

        assert np.array_equal(sel_dh, sel_ent)
        assert np.array_equal(sel_sh, sel_ent)


def test_alpha_zero_matches_dynamic_diversity_and_static_hybrid_matches_static_diversity() -> None:
    rng = np.random.default_rng(17)
    X_lab = rng.normal(size=(8, 5))
    y_lab = np.tile(np.arange(2, dtype=np.int64), 4)
    X_unlab = rng.normal(size=(25, 5))
    # Duplicate one point to also test distance tie-breaking
    X_unlab[4] = X_unlab[1].copy()

    probs = rng.dirichlet(np.ones(3), size=25)
    model = _FixedProbaModel(probs)

    for seed in (42, 123, 999):
        sel_dh0 = DynamicHybridSampling(alpha=0.0, seed=seed, distance_chunk_size=4).select(
            model, X_lab, y_lab, X_unlab, batch_size=7
        )
        sel_dd = DynamicDiversitySampling(seed=seed, distance_chunk_size=4).select(
            None, X_lab, y_lab, X_unlab, batch_size=7
        )
        assert np.array_equal(sel_dh0, sel_dd)

        sel_sh0 = StaticHybridSampling(alpha=0.0, seed=seed, distance_chunk_size=4).select(
            model, X_lab, y_lab, X_unlab, batch_size=7
        )
        sel_sd = StaticDiversitySampling(seed=seed, distance_chunk_size=4).select(
            None, X_lab, y_lab, X_unlab, batch_size=7
        )
        assert np.array_equal(sel_sh0, sel_sd)


def test_dynamic_update_avoids_redundant_cluster_and_updates_min_distances_exactly() -> None:
    # Single labeled anchor at origin (0, 0).
    # Unlabeled candidates:
    #   idx 0: (10.00, 0.0) -> tight cluster A (far)
    #   idx 1: (10.02, 0.0) -> tight cluster A (farthest initially -> picked 1st!)
    #   idx 2: (10.01, 0.0) -> tight cluster A (very close to idx 1!)
    #   idx 3: (-9.50, 0.0) -> opposite side (far from both origin and cluster A!)
    #   idx 4: ( 1.00, 0.0) -> close to origin
    # All candidates have identical high entropy so diversity drives the separation.
    X_lab = np.array([[0.0, 0.0], [0.0, 0.1]], dtype=np.float64)
    y_lab = np.array([0, 1], dtype=np.int64)
    X_unlab = np.array(
        [
            [10.00, 0.0],
            [10.02, 0.0],
            [10.01, 0.0],
            [-9.50, 0.0],
            [1.00, 0.0],
        ],
        dtype=np.float64,
    )
    uniform_probs = np.full((5, 2), 0.5, dtype=np.float64)
    model = _FixedProbaModel(uniform_probs)

    # Static Hybrid picks 2 redundant points from cluster A ([1, 2])
    static_sel = StaticHybridSampling(alpha=0.50, seed=42).select(
        model, X_lab, y_lab, X_unlab, batch_size=2
    )
    assert static_sel.tolist() == [1, 2]

    # Dynamic Hybrid picks idx 1 first, updates distances (idx 0 -> 0.02, idx 2 -> 0.01,
    # idx 3 stays 9.50), and therefore picks idx 3 second!
    dh = DynamicHybridSampling(alpha=0.50, seed=42, distance_chunk_size=2)
    dyn_sel = dh.select(model, X_lab, y_lab, X_unlab, batch_size=2)
    assert dyn_sel.tolist() == [1, 3]

    # Verify incremental final_min_distances matches exact from-scratch computation
    # against L U {x_1} (the reference set after updating for step 0; step 1 is last pick
    # and has min_dists[chosen] = 0.0, so recompute for batch_size=3 to check full invariant!)
    dh3 = DynamicHybridSampling(alpha=0.50, seed=42, distance_chunk_size=2)
    dyn_sel3 = dh3.select(model, X_lab, y_lab, X_unlab, batch_size=3)
    assert dyn_sel3.shape == (3,)
    assert np.unique(dyn_sel3).size == 3
    # After step 0 (idx 1) and step 1 (idx 3), distances to L U {idx 1, idx 3}:
    # idx 4 is at (1.0, 0.0) -> dist 1.0 to origin vs idx 0 at (10.0, 0.0) -> dist 0.02 to idx 1!
    # So idx 4 wins 3rd pick!
    assert dyn_sel3.tolist() == [1, 3, 4]

    # Verify exact distance invariant after the first 2 selections (L U {idx 1, idx 3})
    ref_after_2 = np.vstack([X_lab, X_unlab[[1, 3]]])
    expected_dists = compute_min_euclidean_distances(X_unlab, ref_after_2)
    # Note: idx 4 was chosen on the final step (step 2) so its recorded final_min_distances is 0.0
    expected_dists[4] = 0.0
    assert np.allclose(dh3.last_diagnostics["final_min_distances"], expected_dists, atol=1e-12)  # type: ignore[index]


def test_hand_calculated_hybrid_score_alpha_weighting() -> None:
    X_lab = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    y_lab = np.array([0, 1], dtype=np.int64)
    # Distances to origin: [1.0, 5.0, 9.0] -> V = [0.0, 0.5, 1.0]
    X_unlab = np.array([[1.0, 0.0], [5.0, 0.0], [9.0, 0.0]], dtype=np.float64)
    # Binary entropies:
    # idx 0: [0.5, 0.5] -> H = 1.0
    # idx 1: [0.5, 0.5] -> H = 1.0
    # idx 2: [1.0, 0.0] -> H = 0.0
    probs = np.array([[0.5, 0.5], [0.5, 0.5], [1.0, 0.0]], dtype=np.float64)
    model = _FixedProbaModel(probs)

    # At alpha=0.50:
    # S(0) = 0.5*1.0 + 0.5*0.0 = 0.50
    # S(1) = 0.5*1.0 + 0.5*0.5 = 0.75  <- Winner!
    # S(2) = 0.5*0.0 + 0.5*1.0 = 0.50
    dh = DynamicHybridSampling(alpha=0.50, seed=42)
    sel = dh.select(model, X_lab, y_lab, X_unlab, batch_size=1)
    assert sel.tolist() == [1]
    expected_h = compute_normalized_entropy(probs)
    assert np.allclose(dh.last_diagnostics["entropy"], expected_h)  # type: ignore[index]
    assert np.allclose(dh.last_diagnostics["initial_hybrid_scores"], [0.50, 0.75, 0.50])  # type: ignore[index]


@pytest.mark.parametrize("strategy_name", ["dynamic_hybrid", "static_hybrid", "dynamic_diversity"])
def test_batch_size_boundaries_no_duplicates_and_real_digits_integration(
    strategy_name: str,
) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    try:
        ds, _ = load_processed_dataset("digits", processed_dir=cfg["paths"]["data_processed"])
    except FileNotFoundError:
        ds = preprocess_dataset(DatasetFactory.load("digits", config=cfg)).dataset

    pool, _, _ = initialize_active_learning_pool(ds.X_train, ds.y_train, initial_ratio=0.05, seed=42)
    X_lab, y_lab = pool.get_labeled_data()
    X_unlab = pool.get_unlabeled_data()

    model = ModelFactory.create("logistic_regression", seed=42, config=cfg, num_classes=10)
    model.fit(X_lab, y_lab)

    strategy = StrategyRegistry.create(strategy_name, seed=42)

    # Normal 1% batch on Digits (14 samples)
    sel = strategy.select(model, X_lab, y_lab, X_unlab, batch_size=14)
    assert sel.shape == (14,)
    assert sel.dtype == np.int64
    assert np.unique(sel).size == 14
    assert int(sel.min()) >= 0 and int(sel.max()) < X_unlab.shape[0]

    # Underflow: batch_size > remaining unlabeled samples
    sel_under = strategy.select(model, X_lab, y_lab, X_unlab[:5], batch_size=20)
    assert sel_under.shape == (5,)
    assert set(sel_under.tolist()) == {0, 1, 2, 3, 4}

    # Zero batch & empty pool
    assert strategy.select(model, X_lab, y_lab, X_unlab[:5], batch_size=0).size == 0
    assert strategy.select(model, X_lab, y_lab, np.empty((0, 64)), batch_size=5).size == 0

    # Real Digits equivalence check at alpha=1.0 and alpha=0.0
    if strategy_name == "dynamic_hybrid":
        sel_a1 = DynamicHybridSampling(alpha=1.0, seed=42).select(model, X_lab, y_lab, X_unlab, 14)
        sel_ent = EntropySampling(seed=42).select(model, X_lab, y_lab, X_unlab, 14)
        assert np.array_equal(sel_a1, sel_ent)

        sel_a0 = DynamicHybridSampling(alpha=0.0, seed=42).select(model, X_lab, y_lab, X_unlab, 14)
        sel_dd = DynamicDiversitySampling(seed=42).select(None, X_lab, y_lab, X_unlab, 14)
        assert np.array_equal(sel_a0, sel_dd)
