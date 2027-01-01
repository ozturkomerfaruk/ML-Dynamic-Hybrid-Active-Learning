"""Shared EvaluationResult data model for classifier performance and timing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _validate_unit_metric(value: float, name: str) -> float:
    val = float(value)
    if not np.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be a finite float in [0, 1], got {value!r}.")
    return val


def _validate_non_negative_time(value: float, name: str) -> float:
    val = float(value)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be a finite float >= 0, got {value!r}.")
    return val


@dataclass
class EvaluationResult:
    """Standard container for test-set classification metrics and runtime timings."""

    accuracy: float
    precision: float
    recall: float
    f1_score: float
    training_time: float = 0.0
    selection_time: float = 0.0
    inference_time: float = 0.0
    confusion_matrix: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.accuracy = _validate_unit_metric(self.accuracy, "accuracy")
        self.precision = _validate_unit_metric(self.precision, "precision")
        self.recall = _validate_unit_metric(self.recall, "recall")
        self.f1_score = _validate_unit_metric(self.f1_score, "f1_score")
        self.training_time = _validate_non_negative_time(
            self.training_time, "training_time"
        )
        self.selection_time = _validate_non_negative_time(
            self.selection_time, "selection_time"
        )
        self.inference_time = _validate_non_negative_time(
            self.inference_time, "inference_time"
        )

        if self.confusion_matrix is not None:
            cm = np.asarray(self.confusion_matrix)
            if cm.ndim != 2 or cm.shape[0] != cm.shape[1] or cm.shape[0] == 0:
                raise ValueError(
                    "confusion_matrix must be a non-empty square 2D array, "
                    f"got shape {cm.shape}."
                )
            if not np.issubdtype(cm.dtype, np.integer) or cm.min() < 0:
                raise ValueError(
                    "confusion_matrix must contain non-negative integer counts."
                )
            self.confusion_matrix = np.ascontiguousarray(cm, dtype=np.int64)

    def to_dict(self, include_confusion_matrix: bool = False) -> dict[str, Any]:
        """Serialize metrics and timings to a plain JSON/CSV-friendly dictionary."""
        payload: dict[str, Any] = {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "training_time": self.training_time,
            "selection_time": self.selection_time,
            "inference_time": self.inference_time,
        }
        if include_confusion_matrix:
            payload["confusion_matrix"] = (
                self.confusion_matrix.tolist()
                if self.confusion_matrix is not None
                else None
            )
        return payload
