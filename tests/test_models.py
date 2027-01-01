"""Unit tests for Phase 5 Classifier Development and ModelFactory."""

from __future__ import annotations

import numpy as np
import pytest

from src.models import (
    BaseClassifier,
    LogisticRegressionClassifier,
    ModelFactory,
    RandomForestClassifierModel,
    SVMClassifier,
    XGBoostClassifierModel,
)
from src.utils.config import DEFAULT_CONFIG_PATH, load_config


def _make_multiclass_data(
    seed: int = 42,
    n_classes: int = 4,
    samples_per_class: int = 25,
    n_features: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_parts = []
    y_parts = []
    for cls in range(n_classes):
        center = np.zeros(n_features, dtype=np.float64)
        center[cls % n_features] = 3.0
        X_parts.append(rng.normal(loc=center, scale=0.8, size=(samples_per_class, n_features)))
        y_parts.append(np.full(samples_per_class, cls, dtype=np.int64))

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    perm = rng.permutation(X.shape[0])
    X, y = X[perm], y[perm]
    split = int(0.8 * X.shape[0])
    return X[:split], y[:split], X[split:], y[split:]


@pytest.mark.parametrize(
    "model_name,expected_cls",
    [
        ("logistic_regression", LogisticRegressionClassifier),
        ("random_forest", RandomForestClassifierModel),
        ("svm", SVMClassifier),
        ("xgboost", XGBoostClassifierModel),
    ],
)
def test_model_factory_creates_all_four_models_with_unified_interface(
    model_name: str,
    expected_cls: type[BaseClassifier],
) -> None:
    config = load_config(DEFAULT_CONFIG_PATH)
    X_train, y_train, X_test, _ = _make_multiclass_data(seed=42, n_classes=4)

    overrides = {"n_estimators": 20} if model_name in {"random_forest", "xgboost"} else {}
    model = ModelFactory.create(name=model_name, seed=42, config=config, **overrides)

    assert isinstance(model, expected_cls)
    assert model.is_fitted is False

    returned = model.fit(X_train, y_train)
    assert returned is model
    assert model.is_fitted is True
    assert model.classes_.tolist() == [0, 1, 2, 3]

    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)

    assert preds.shape == (X_test.shape[0],)
    assert preds.dtype == np.int64
    assert set(np.unique(preds).tolist()).issubset({0, 1, 2, 3})

    assert proba.shape == (X_test.shape[0], 4)
    assert proba.dtype == np.float64
    assert np.isfinite(proba).all()
    assert (proba >= 0.0).all() and (proba <= 1.0).all()
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-12)


@pytest.mark.parametrize("model_name", ModelFactory.SUPPORTED_MODELS)
def test_models_are_deterministic_for_fixed_seed(model_name: str) -> None:
    config = load_config(DEFAULT_CONFIG_PATH)
    X_train, y_train, X_test, _ = _make_multiclass_data(seed=7, n_classes=3)
    overrides = {"n_estimators": 15} if model_name in {"random_forest", "xgboost"} else {}

    m1 = ModelFactory.create(name=model_name, seed=42, config=config, **overrides)
    m2 = ModelFactory.create(name=model_name, seed=42, config=config, **overrides)

    m1.fit(X_train, y_train)
    m2.fit(X_train, y_train)

    assert np.array_equal(m1.predict(X_test), m2.predict(X_test))
    assert np.allclose(m1.predict_proba(X_test), m2.predict_proba(X_test), atol=1e-12)


def test_yaml_parameters_and_cpu_thread_limits_are_respected() -> None:
    config = load_config(DEFAULT_CONFIG_PATH)
    X_train, y_train, _, _ = _make_multiclass_data(seed=11, n_classes=3)

    lr = ModelFactory.create("logistic_regression", seed=42, config=config, C=0.5)
    lr.fit(X_train, y_train)
    assert lr.get_params()["C"] == 0.5
    assert lr.estimator.max_iter == 1000
    assert lr.estimator.alpha == pytest.approx(2.0)

    rf = ModelFactory.create("random_forest", seed=42, config=config)
    assert rf.get_params()["n_estimators"] == config["models"]["random_forest"]["n_estimators"]
    assert rf.get_params()["n_jobs"] == config["models"]["random_forest"]["n_jobs"]
    rf.fit(X_train, y_train)
    assert rf.estimator.n_jobs == config["models"]["random_forest"]["n_jobs"]

    svm = ModelFactory.create("svm", seed=42, config=config, C=2.0, gamma="auto")
    svm.fit(X_train, y_train)
    assert svm.estimator.estimator.kernel == "rbf"
    assert svm.estimator.estimator.C == 2.0
    assert svm.estimator.estimator.gamma == "auto"

    xgb = ModelFactory.create("xgboost", seed=42, config=config, n_estimators=12)
    xgb.fit(X_train, y_train)
    assert xgb.estimator.n_estimators == 12
    assert xgb.estimator.max_depth == config["models"]["xgboost"]["max_depth"]
    assert xgb.estimator.learning_rate == pytest.approx(config["models"]["xgboost"]["learning_rate"])
    assert xgb.estimator.device == "cpu"
    assert xgb.estimator.n_jobs == config["models"]["xgboost"]["n_jobs"]
    assert xgb.estimator.objective == "multi:softprob"


def test_non_contiguous_labels_and_small_class_counts_are_handled_cleanly() -> None:
    rng = np.random.default_rng(99)
    # Only classes 0 and 2 present out of num_classes=4, with 3 samples per class
    X_train = np.vstack([rng.normal(-2.0, 0.4, size=(3, 4)), rng.normal(2.0, 0.4, size=(3, 4))])
    y_train = np.array([0, 0, 0, 2, 2, 2], dtype=np.int64)
    X_test = np.array([[-2.0, -2.0, -2.0, -2.0], [2.0, 2.0, 2.0, 2.0]], dtype=np.float64)

    for model_name in ModelFactory.SUPPORTED_MODELS:
        overrides = {"n_estimators": 10} if model_name in {"random_forest", "xgboost"} else {}
        model = ModelFactory.create(
            name=model_name,
            seed=42,
            num_classes=4,
            **overrides,
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)

        assert set(preds.tolist()).issubset({0, 2})
        assert proba.shape == (2, 4)
        assert np.allclose(proba[:, [1, 3]], 0.0)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-12)


def test_model_factory_and_base_classifier_error_handling() -> None:
    assert ModelFactory.available_models() == (
        "logistic_regression",
        "random_forest",
        "svm",
        "xgboost",
    )
    with pytest.raises(ValueError, match="Unsupported model"):
        ModelFactory.create("neural_net", seed=42)

    model = ModelFactory.create("logistic_regression", seed=42)
    X = np.ones((4, 3), dtype=np.float64)
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict(X)
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict_proba(X)

    with pytest.raises(ValueError, match="at least 2 classes"):
        model.fit(X, np.zeros(4, dtype=np.int64))

    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        model.fit(X_nan, np.array([0, 1, 0, 1], dtype=np.int64))
