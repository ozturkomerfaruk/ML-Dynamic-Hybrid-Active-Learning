"""Comprehensive unit tests for all six Phase 10 Baseline Sampling Algorithms."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from src.models import ModelFactory
from src.strategies import (
    EntropySampling,
    LeastConfidenceSampling,
    MarginSampling,
    QueryByCommitteeSampling,
    RandomSampling,
    StaticDiversitySampling,
    StrategyRegistry,
    build_class_preserving_subsamples,
    compute_least_confidence_scores,
    compute_margin_scores,
    compute_min_euclidean_distances,
    compute_normalized_entropy,
    compute_vote_entropy,
)


class _FixedProbaModel:
    """Deterministic stub model returning a fixed probability matrix."""

    def __init__(self, probabilities: np.ndarray) -> None:
        self._proba = np.asarray(probabilities, dtype=np.float64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._proba[: X.shape[0]].copy()


class _FixedVoteMember:
    """Deterministic stub committee member returning fixed class votes."""

    def __init__(self, votes: np.ndarray) -> None:
        self._votes = np.asarray(votes, dtype=np.int64)
        self.seen_classes: set[int] = set()

    def fit(self, X: np.ndarray, y: np.ndarray) -> _FixedVoteMember:
        del X
        self.seen_classes = set(np.unique(y).tolist())
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._votes[: X.shape[0]].copy()


def _make_labeled_and_unlabeled(
    seed: int = 42,
    n_labeled: int = 30,
    n_unlabeled: int = 40,
    n_features: int = 6,
    n_classes: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_lab_parts, y_lab_parts = [], []
    per_cls = n_labeled // n_classes
    for cls in range(n_classes):
        center = np.zeros(n_features, dtype=np.float64)
        center[cls] = 2.5
        X_lab_parts.append(rng.normal(loc=center, scale=0.8, size=(per_cls, n_features)))
        y_lab_parts.append(np.full(per_cls, cls, dtype=np.int64))
    X_lab = np.vstack(X_lab_parts)
    y_lab = np.concatenate(y_lab_parts)
    X_unlab = rng.normal(loc=0.5, scale=1.5, size=(n_unlabeled, n_features))
    return X_lab, y_lab, X_unlab


def test_all_six_baselines_registered_in_strategy_registry() -> None:
    registered = set(StrategyRegistry.available_strategies())
    expected = {
        "random",
        "least_confidence",
        "margin",
        "entropy",
        "static_diversity",
        "qbc",
    }
    assert expected.issubset(registered)


@pytest.mark.parametrize(
    "strategy_name",
    ["random", "least_confidence", "margin", "entropy", "static_diversity", "qbc"],
)
def test_common_invariants_count_uniqueness_bounds_and_underflow(
    strategy_name: str,
) -> None:
    X_lab, y_lab, X_unlab = _make_labeled_and_unlabeled(seed=42)
    model = ModelFactory.create("logistic_regression", seed=42, num_classes=3)
    model.fit(X_lab, y_lab)

    strategy = StrategyRegistry.create(strategy_name, seed=42)

    # Normal batch
    selected = strategy.select(model, X_lab, y_lab, X_unlab, batch_size=7)
    assert selected.shape == (7,)
    assert selected.dtype == np.int64
    assert np.unique(selected).size == 7
    assert int(selected.min()) >= 0 and int(selected.max()) < X_unlab.shape[0]

    # Pool has fewer samples than batch_size -> must select all remaining without duplicates
    X_small = X_unlab[:4]
    selected_small = strategy.select(model, X_lab, y_lab, X_small, batch_size=10)
    assert selected_small.shape == (4,)
    assert set(selected_small.tolist()) == {0, 1, 2, 3}

    # Empty unlabeled pool -> returns empty int64 array
    selected_empty = strategy.select(
        model, X_lab, y_lab, np.empty((0, X_lab.shape[1]), dtype=np.float64), batch_size=5
    )
    assert selected_empty.shape == (0,)
    assert selected_empty.dtype == np.int64


def test_uncertainty_scoring_mathematics_distinguishes_lc_margin_and_entropy() -> None:
    # Carefully constructed 4-class distributions where LC, Margin, and Entropy disagree:
    # idx 0: [0.90, 0.04, 0.03, 0.03] -> confident (LC=0.10, MarginGap=0.86, low H)
    # idx 1: [0.50, 0.50, 0.00, 0.00] -> MarginGap=0.00 (TOP for Margin!), LC=0.50, H=ln(2)/ln(4)=0.50
    # idx 2: [0.40, 0.20, 0.20, 0.20] -> LC=0.60, MarginGap=0.20, high H
    # idx 3: [0.35, 0.25, 0.25, 0.15] -> LC=0.65 (TOP for LC!), MarginGap=0.10, highest H among non-uniform
    # idx 4: [0.25, 0.25, 0.25, 0.25] -> uniform: LC=0.75, MarginGap=0.00, H=1.00 (max)
    probs = np.array(
        [
            [0.90, 0.04, 0.03, 0.03],
            [0.50, 0.50, 0.00, 0.00],
            [0.40, 0.20, 0.20, 0.20],
            [0.35, 0.25, 0.25, 0.15],
            [0.25, 0.25, 0.25, 0.25],
        ],
        dtype=np.float64,
    )
    X_lab = np.zeros((4, 2), dtype=np.float64)
    y_lab = np.array([0, 1, 2, 3], dtype=np.int64)
    X_unlab = np.ones((5, 2), dtype=np.float64)
    stub = _FixedProbaModel(probs)

    # Exact score checks
    lc_scores = compute_least_confidence_scores(probs)
    assert np.allclose(lc_scores, [0.10, 0.50, 0.60, 0.65, 0.75])

    margin_scores = compute_margin_scores(probs)
    assert np.allclose(margin_scores, [0.14, 1.00, 0.80, 0.90, 1.00])

    ent_scores = compute_normalized_entropy(probs)
    assert ent_scores[4] == pytest.approx(1.0)
    assert ent_scores[1] == pytest.approx(0.5)
    assert ent_scores[3] > ent_scores[2] > ent_scores[1] > ent_scores[0]

    # Top-2 selection checks (on indices 0..3 excluding uniform idx 4 to see pure disagreement)
    stub_4 = _FixedProbaModel(probs[:4])
    X_unlab_4 = X_unlab[:4]

    assert LeastConfidenceSampling(seed=42).select(stub_4, X_lab, y_lab, X_unlab_4, 2).tolist() == [3, 2]
    assert MarginSampling(seed=42).select(stub_4, X_lab, y_lab, X_unlab_4, 2).tolist() == [1, 3]
    assert EntropySampling(seed=42).select(stub_4, X_lab, y_lab, X_unlab_4, 2).tolist() == [3, 2]


def test_static_diversity_exact_distances_and_chunk_invariance() -> None:
    X_lab = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float64)
    y_lab = np.array([0, 1], dtype=np.int64)
    X_unlab = np.array(
        [
            [0.0, 0.0],   # exact duplicate -> d = 0.0
            [1.0, 0.0],   # d = 1.0
            [5.0, 0.0],   # d = 5.0
            [0.0, 8.0],   # d = 8.0
            [10.0, 3.0],  # d = 3.0
        ],
        dtype=np.float64,
    )

    d_chunk1 = compute_min_euclidean_distances(X_unlab, X_lab, chunk_size=1)
    d_chunk2 = compute_min_euclidean_distances(X_unlab, X_lab, chunk_size=2)
    d_ref = cdist(X_unlab, X_lab, metric="euclidean").min(axis=1)

    assert np.allclose(d_chunk1, d_ref, atol=1e-12)
    assert np.allclose(d_chunk2, d_ref, atol=1e-12)
    assert d_chunk1[0] == 0.0

    sel = StaticDiversitySampling(seed=42, distance_chunk_size=2).select(
        None, X_lab, y_lab, X_unlab, batch_size=2
    )
    assert sel.tolist() == [3, 2]


def test_qbc_vote_entropy_math_and_class_preserving_distinct_subsamples() -> None:
    # 5 committee members voting on 4 unlabeled samples:
    # sample 0: [0,0,0,0,0] -> unanimous -> H = 0.0
    # sample 1: [0,0,0,0,1] -> 4-1 split -> -(0.8 ln 0.8 + 0.2 ln 0.2)
    # sample 2: [0,0,0,1,1] -> 3-2 split -> -(0.6 ln 0.6 + 0.4 ln 0.4)
    # sample 3: [0,1,2,3,4] -> 5-way disagreement -> ln(5)
    vote_matrix = np.array(
        [
            [0, 0, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 0, 2],
            [0, 0, 1, 3],
            [0, 1, 1, 4],
        ],
        dtype=np.int64,
    )
    ve = compute_vote_entropy(vote_matrix)
    assert ve[0] == pytest.approx(0.0)
    assert ve[1] == pytest.approx(-(0.8 * np.log(0.8) + 0.2 * np.log(0.2)))
    assert ve[2] == pytest.approx(-(0.6 * np.log(0.6) + 0.4 * np.log(0.4)))
    assert ve[3] == pytest.approx(np.log(5.0))

    # Build deterministic 5-member stub committee and verify selection order [3, 2]
    created_members: list[_FixedVoteMember] = []

    def stub_builder(member_seed: int) -> _FixedVoteMember:
        del member_seed
        idx = len(created_members)
        member = _FixedVoteMember(vote_matrix[idx])
        created_members.append(member)
        return member

    X_lab, y_lab, _ = _make_labeled_and_unlabeled(seed=42, n_labeled=30, n_unlabeled=4)
    X_unlab = np.ones((4, X_lab.shape[1]), dtype=np.float64)
    qbc = QueryByCommitteeSampling(seed=42, committee_size=5, model_builder=stub_builder)
    sel = qbc.select(None, X_lab, y_lab, X_unlab, batch_size=2)
    assert sel.tolist() == [3, 2]
    assert len(created_members) == 5

    # Verify all 5 committee subsamples preserve every class and are distinct
    subsamples = qbc.last_diagnostics["subsamples"]  # type: ignore[index]
    assert len(subsamples) == 5
    signatures = {tuple(sub.tolist()) for sub in subsamples}
    assert len(signatures) == 5
    for member, sub in zip(created_members, subsamples):
        assert member.seen_classes == {0, 1, 2}
        assert set(np.unique(y_lab[sub]).tolist()) == {0, 1, 2}

    # Also verify build_class_preserving_subsamples on tiny 2-per-class pool
    y_tiny = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    tiny_subs = build_class_preserving_subsamples(
        y_tiny, committee_size=5, subsample_ratio=0.8, rng=np.random.default_rng(42)
    )
    assert len(tiny_subs) == 5
    for sub in tiny_subs:
        assert set(np.unique(y_tiny[sub]).tolist()) == {0, 1, 2}


def test_qbc_works_with_all_four_real_model_factory_classifiers() -> None:
    X_lab, y_lab, X_unlab = _make_labeled_and_unlabeled(
        seed=42, n_labeled=36, n_unlabeled=15, n_classes=3
    )
    for model_name in ModelFactory.SUPPORTED_MODELS:
        overrides = {"n_estimators": 10} if model_name in {"random_forest", "xgboost"} else {}
        model = ModelFactory.create(model_name, seed=42, num_classes=3, **overrides)
        model.fit(X_lab, y_lab)

        qbc_a = QueryByCommitteeSampling(seed=42, committee_size=5)
        qbc_b = QueryByCommitteeSampling(seed=42, committee_size=5)
        sel_a = qbc_a.select(model, X_lab, y_lab, X_unlab, batch_size=4)
        sel_b = qbc_b.select(model, X_lab, y_lab, X_unlab, batch_size=4)

        assert sel_a.shape == (4,)
        assert np.unique(sel_a).size == 4
        assert np.array_equal(sel_a, sel_b)


def test_seed_controlled_tie_breaking_across_all_six_baselines() -> None:
    # Identical scores for all 12 unlabeled samples -> same seed matches, different seed differs
    n_unlab = 12
    X_lab = np.zeros((6, 2), dtype=np.float64)
    y_lab = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    # Place all unlabeled points at exact distance 1.0 from origin (unit circle)
    angles = np.linspace(0.0, 2.0 * np.pi, n_unlab, endpoint=False)
    X_unlab = np.column_stack([np.cos(angles), np.sin(angles)])

    # Uniform probability stub so LC, Margin, and Entropy produce exact ties
    uniform_proba = np.full((n_unlab, 3), 1.0 / 3.0, dtype=np.float64)
    uniform_model = _FixedProbaModel(uniform_proba)

    for cls in (
        RandomSampling,
        LeastConfidenceSampling,
        MarginSampling,
        EntropySampling,
    ):
        s_a = cls(seed=42).select(uniform_model, X_lab, y_lab, X_unlab, batch_size=5)
        s_b = cls(seed=42).select(uniform_model, X_lab, y_lab, X_unlab, batch_size=5)
        s_c = cls(seed=999).select(uniform_model, X_lab, y_lab, X_unlab, batch_size=5)
        assert np.array_equal(s_a, s_b)
        assert not np.array_equal(s_a, s_c)

    # Static Diversity with identical unit-radius points -> exact tie in Euclidean distance
    X_unlab_eq = np.tile(np.array([[1.0, 0.0]]), (n_unlab, 1))
    sd_a = StaticDiversitySampling(seed=42).select(None, X_lab, y_lab, X_unlab_eq, batch_size=5)
    sd_b = StaticDiversitySampling(seed=42).select(None, X_lab, y_lab, X_unlab_eq, batch_size=5)
    sd_c = StaticDiversitySampling(seed=999).select(None, X_lab, y_lab, X_unlab_eq, batch_size=5)
    assert np.array_equal(sd_a, sd_b)
    assert not np.array_equal(sd_a, sd_c)

    # QBC with unanimous zero-entropy votes on all candidates -> exact tie
    zero_votes = np.zeros(n_unlab, dtype=np.int64)
    qbc_a = QueryByCommitteeSampling(
        seed=42, committee_size=5, model_builder=lambda _s: _FixedVoteMember(zero_votes)
    ).select(None, X_lab, y_lab, X_unlab, batch_size=5)
    qbc_b = QueryByCommitteeSampling(
        seed=42, committee_size=5, model_builder=lambda _s: _FixedVoteMember(zero_votes)
    ).select(None, X_lab, y_lab, X_unlab, batch_size=5)
    qbc_c = QueryByCommitteeSampling(
        seed=999, committee_size=5, model_builder=lambda _s: _FixedVoteMember(zero_votes)
    ).select(None, X_lab, y_lab, X_unlab, batch_size=5)
    assert np.array_equal(qbc_a, qbc_b)
    assert not np.array_equal(qbc_a, qbc_c)
