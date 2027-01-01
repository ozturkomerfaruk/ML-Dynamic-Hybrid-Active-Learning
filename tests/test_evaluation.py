"""Unit tests for Phase 6 Evaluation Engine and timing helpers."""

from __future__ import annotations

import time

import numpy as np
import pytest

from src.evaluation import (
    EvaluationResult,
    Evaluator,
    Timer,
    measure_callable,
    measure_selection,
    measure_training,
)
from src.models import ModelFactory


def test_compute_metrics_matches_hand_calculated_values() -> None:
    # 3 classes:
    # Class 0: TP=2, FP=1, FN=0 -> P=2/3, R=1.0, F1=4/5=0.8
    # Class 1: TP=1, FP=1, FN=1 -> P=1/2, R=1/2, F1=1/2=0.5
    # Class 2: TP=1, FP=0, FN=1 -> P=1.0, R=1/2, F1=2/3
    y_true = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    y_pred = np.array([0, 0, 0, 1, 1, 2], dtype=np.int64)

    evaluator = Evaluator(num_classes=3)
    res = evaluator.compute_metrics(
        y_true,
        y_pred,
        training_time=0.25,
        selection_time=0.05,
        inference_time=0.01,
    )

    assert res.accuracy == pytest.approx(4 / 6)
    assert res.precision == pytest.approx((2 / 3 + 0.5 + 1.0) / 3)
    assert res.recall == pytest.approx((1.0 + 0.5 + 0.5) / 3)
    assert res.f1_score == pytest.approx((0.8 + 0.5 + 2 / 3) / 3)
    assert res.training_time == pytest.approx(0.25)
    assert res.selection_time == pytest.approx(0.05)
    assert res.inference_time == pytest.approx(0.01)

    expected_cm = np.array(
        [
            [2, 0, 0],
            [1, 1, 0],
            [0, 1, 1],
        ],
        dtype=np.int64,
    )
    assert res.confusion_matrix is not None
    assert np.array_equal(res.confusion_matrix, expected_cm)

    as_dict = res.to_dict(include_confusion_matrix=True)
    assert as_dict["accuracy"] == pytest.approx(4 / 6)
    assert as_dict["confusion_matrix"] == expected_cm.tolist()


def test_compute_metrics_zero_division_warning_free_when_class_unpredicted() -> None:
    # Class 2 is never predicted -> zero_division=0.0 must prevent warnings
    y_true = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    y_pred = np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)

    evaluator = Evaluator(num_classes=3)
    res = evaluator.compute_metrics(y_true, y_pred)

    assert res.accuracy == pytest.approx(4 / 6)
    # P0=2/3, P1=2/3, P2=0 -> macro P = 4/9
    assert res.precision == pytest.approx(4 / 9)
    # R0=1, R1=1, R2=0 -> macro R = 2/3
    assert res.recall == pytest.approx(2 / 3)
    assert res.confusion_matrix is not None
    assert res.confusion_matrix.shape == (3, 3)
    assert res.confusion_matrix[:, 2].sum() == 0


def test_timing_helpers_measure_training_and_selection_durations() -> None:
    with Timer() as t:
        time.sleep(0.01)
    assert t.elapsed >= 0.008

    value, elapsed = measure_callable(lambda x: x * 2, 21)
    assert value == 42
    assert elapsed >= 0.0

    class _DummyStrategy:
        def select(self, model, X_labeled, y_labeled, X_unlabeled, batch_size):
            del model, X_labeled, y_labeled, X_unlabeled
            return np.arange(batch_size, dtype=np.int64)

    selected, sel_time = measure_selection(
        _DummyStrategy(),
        model=None,
        X_labeled=np.zeros((2, 3)),
        y_labeled=np.array([0, 1]),
        X_unlabeled=np.ones((5, 3)),
        batch_size=3,
    )
    assert selected.tolist() == [0, 1, 2]
    assert sel_time >= 0.0


def test_evaluator_fit_and_evaluate_with_model_factory_classifier() -> None:
    rng = np.random.default_rng(42)
    X_parts, y_parts = [], []
    for cls in range(3):
        center = np.zeros(6, dtype=np.float64)
        center[cls] = 4.0
        X_parts.append(rng.normal(loc=center, scale=0.5, size=(30, 6)))
        y_parts.append(np.full(30, cls, dtype=np.int64))
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    perm = rng.permutation(X.shape[0])
    X, y = X[perm], y[perm]

    model = ModelFactory.create("logistic_regression", seed=42, num_classes=3)
    evaluator = Evaluator(num_classes=3)
    result = evaluator.fit_and_evaluate(
        model=model,
        X_train=X[:70],
        y_train=y[:70],
        X_test=X[70:],
        y_test=y[70:],
        selection_time=0.02,
    )

    assert isinstance(result, EvaluationResult)
    assert result.accuracy >= 0.90
    assert result.f1_score >= 0.90
    assert result.training_time > 0.0
    assert result.inference_time >= 0.0
    assert result.selection_time == pytest.approx(0.02)
    assert result.confusion_matrix is not None
    assert result.confusion_matrix.shape == (3, 3)
    assert int(result.confusion_matrix.sum()) == 20

    # Also test standalone measure_training + evaluate
    model2 = ModelFactory.create("logistic_regression", seed=42, num_classes=3)
    fitted, train_time = measure_training(model2, X[:70], y[:70])
    res2 = evaluator.evaluate(fitted, X[70:], y[70:], training_time=train_time)
    assert res2.accuracy == pytest.approx(result.accuracy)
    assert res2.f1_score == pytest.approx(result.f1_score)


def test_evaluation_result_and_evaluator_validation_errors() -> None:
    with pytest.raises(ValueError, match="accuracy"):
        EvaluationResult(accuracy=1.2, precision=0.5, recall=0.5, f1_score=0.5)

    with pytest.raises(ValueError, match="training_time"):
        EvaluationResult(
            accuracy=0.5, precision=0.5, recall=0.5, f1_score=0.5, training_time=-0.1
        )

    with pytest.raises(ValueError, match="square"):
        EvaluationResult(
            accuracy=0.5,
            precision=0.5,
            recall=0.5,
            f1_score=0.5,
            confusion_matrix=np.zeros((2, 3), dtype=np.int64),
        )

    evaluator = Evaluator(num_classes=2)
    with pytest.raises(ValueError, match="lengths do not match"):
        evaluator.compute_metrics(np.array([0, 1]), np.array([0]))

    with pytest.raises(ValueError, match="exceeds num_classes"):
        evaluator.compute_metrics(np.array([0, 2]), np.array([0, 1]))
