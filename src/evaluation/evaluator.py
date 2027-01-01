"""Independent model evaluation engine and high-resolution timing utilities."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.evaluation.result import EvaluationResult

T = TypeVar("T")


class Timer:
    """Monotonic wall-clock context manager based on ``time.perf_counter``."""

    def __init__(self) -> None:
        self._start: float | None = None
        self._elapsed: float = 0.0

    @property
    def elapsed(self) -> float:
        """Elapsed time in seconds."""
        if self._start is not None:
            return time.perf_counter() - self._start
        return self._elapsed

    def __enter__(self) -> Timer:
        self._start = time.perf_counter()
        self._elapsed = 0.0
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._start is not None:
            self._elapsed = time.perf_counter() - self._start
            self._start = None


def measure_callable(fn: Callable[..., T], *args: Any, **kwargs: Any) -> tuple[T, float]:
    """Execute ``fn(*args, **kwargs)`` and return ``(result, elapsed_seconds)``."""
    with Timer() as timer:
        output = fn(*args, **kwargs)
    return output, timer.elapsed


def measure_training(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple[Any, float]:
    """Fit ``model`` on ``(X_train, y_train)`` and return ``(model, training_time)``."""
    fitted, elapsed = measure_callable(model.fit, X_train, y_train)
    return (fitted if fitted is not None else model), elapsed


def measure_selection(
    strategy: Any,
    model: Any,
    X_labeled: np.ndarray,
    y_labeled: np.ndarray,
    X_unlabeled: np.ndarray,
    batch_size: int,
) -> tuple[Any, float]:
    """Run ``strategy.select(...)`` and return ``(selected_indices, selection_time)``."""
    return measure_callable(
        strategy.select,
        model,
        X_labeled,
        y_labeled,
        X_unlabeled,
        batch_size,
    )


class Evaluator:
    """Stateless evaluation engine computing macro metrics and confusion matrices."""

    def __init__(self, num_classes: int | None = None) -> None:
        if num_classes is not None and (
            isinstance(num_classes, bool)
            or not isinstance(num_classes, int)
            or num_classes < 2
        ):
            raise ValueError(
                f"num_classes must be an integer >= 2, got {num_classes!r}."
            )
        self.num_classes = num_classes

    @staticmethod
    def _validate_label_pair(
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        true_arr = np.asarray(y_true)
        pred_arr = np.asarray(y_pred)
        if true_arr.ndim != 1 or pred_arr.ndim != 1:
            raise ValueError(
                f"y_true and y_pred must be 1D arrays, got {true_arr.ndim}D and {pred_arr.ndim}D."
            )
        if true_arr.shape[0] == 0:
            raise ValueError("y_true and y_pred must be non-empty.")
        if true_arr.shape[0] != pred_arr.shape[0]:
            raise ValueError(
                f"y_true and y_pred lengths do not match: {true_arr.shape[0]} vs {pred_arr.shape[0]}."
            )
        if not np.issubdtype(true_arr.dtype, np.integer) or not np.issubdtype(
            pred_arr.dtype, np.integer
        ):
            raise ValueError("y_true and y_pred must contain integer class labels.")
        if true_arr.min() < 0 or pred_arr.min() < 0:
            raise ValueError("Class labels must be non-negative integers.")
        return (
            np.ascontiguousarray(true_arr, dtype=np.int64),
            np.ascontiguousarray(pred_arr, dtype=np.int64),
        )

    def _resolve_labels(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        num_classes: int | None,
    ) -> np.ndarray:
        resolved_n = num_classes if num_classes is not None else self.num_classes
        max_seen = int(max(y_true.max(), y_pred.max()))
        if resolved_n is not None:
            if max_seen >= resolved_n:
                raise ValueError(
                    f"Observed label {max_seen} exceeds num_classes={resolved_n}."
                )
            return np.arange(resolved_n, dtype=np.int64)
        return np.arange(max_seen + 1, dtype=np.int64)

    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        num_classes: int | None = None,
        training_time: float = 0.0,
        selection_time: float = 0.0,
        inference_time: float = 0.0,
    ) -> EvaluationResult:
        """Compute Accuracy, Macro Precision/Recall/F1, and Confusion Matrix."""
        true_arr, pred_arr = self._validate_label_pair(y_true, y_pred)
        labels = self._resolve_labels(true_arr, pred_arr, num_classes)

        acc = float(accuracy_score(true_arr, pred_arr))
        prec = float(
            precision_score(
                true_arr,
                pred_arr,
                labels=labels,
                average="macro",
                zero_division=0.0,
            )
        )
        rec = float(
            recall_score(
                true_arr,
                pred_arr,
                labels=labels,
                average="macro",
                zero_division=0.0,
            )
        )
        f1 = float(
            f1_score(
                true_arr,
                pred_arr,
                labels=labels,
                average="macro",
                zero_division=0.0,
            )
        )
        cm = np.asarray(
            confusion_matrix(true_arr, pred_arr, labels=labels),
            dtype=np.int64,
        )

        return EvaluationResult(
            accuracy=acc,
            precision=prec,
            recall=rec,
            f1_score=f1,
            training_time=training_time,
            selection_time=selection_time,
            inference_time=inference_time,
            confusion_matrix=cm,
        )

    def evaluate(
        self,
        model: Any,
        X_test: np.ndarray,
        y_test: np.ndarray,
        num_classes: int | None = None,
        training_time: float = 0.0,
        selection_time: float = 0.0,
    ) -> EvaluationResult:
        """Evaluate a fitted classifier on ``(X_test, y_test)`` with inference timing."""
        y_pred, inference_time = measure_callable(model.predict, X_test)
        inferred_classes = (
            num_classes
            if num_classes is not None
            else (
                self.num_classes
                if self.num_classes is not None
                else getattr(model, "num_classes", None)
            )
        )
        return self.compute_metrics(
            y_true=y_test,
            y_pred=y_pred,
            num_classes=inferred_classes,
            training_time=training_time,
            selection_time=selection_time,
            inference_time=inference_time,
        )

    def fit_and_evaluate(
        self,
        model: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        num_classes: int | None = None,
        selection_time: float = 0.0,
    ) -> EvaluationResult:
        """Fit ``model`` while timing training, then evaluate on ``(X_test, y_test)``."""
        fitted_model, training_time = measure_training(model, X_train, y_train)
        return self.evaluate(
            model=fitted_model,
            X_test=X_test,
            y_test=y_test,
            num_classes=num_classes,
            training_time=training_time,
            selection_time=selection_time,
        )
