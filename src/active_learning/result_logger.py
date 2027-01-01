"""Structured per-round result logger for active learning runs (CSV and JSON)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation import EvaluationResult


def _summarize_diagnostics(diagnostics: dict[str, Any] | None) -> dict[str, float | None]:
    """Extract compact scalar summaries from optional strategy diagnostics."""
    summary: dict[str, float | None] = {
        "entropy_mean": None,
        "entropy_std": None,
        "diversity_mean": None,
        "diversity_std": None,
    }
    if not diagnostics:
        return summary

    entropy = diagnostics.get("entropy")
    if isinstance(entropy, np.ndarray) and entropy.size > 0:
        summary["entropy_mean"] = float(entropy.mean())
        summary["entropy_std"] = float(entropy.std())

    diversity = diagnostics.get("initial_diversity")
    if diversity is None:
        diversity = diagnostics.get("diversity")
    if isinstance(diversity, np.ndarray) and diversity.size > 0:
        summary["diversity_mean"] = float(diversity.mean())
        summary["diversity_std"] = float(diversity.std())

    return summary


@dataclass
class RoundRecord:
    """Single active learning round evaluation metrics, timings, and acquisitions."""

    round_index: int
    labeled_count: int
    unlabeled_count: int
    labeled_ratio: float
    target_budget_ratio: float
    is_reporting_budget: bool
    batch_size_acquired: int
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    training_time: float
    selection_time: float
    inference_time: float
    acquired_indices: list[int] = field(default_factory=list)
    acquired_labels: list[int] = field(default_factory=list)
    entropy_mean: float | None = None
    entropy_std: float | None = None
    diversity_mean: float | None = None
    diversity_std: float | None = None

    def to_flat_dict(
        self,
        dataset: str,
        model: str,
        strategy: str,
        seed: int,
        alpha: float | None = None,
    ) -> dict[str, Any]:
        """Return a CSV-ready flat dictionary for this round."""
        return {
            "dataset": dataset,
            "model": model,
            "strategy": strategy,
            "seed": seed,
            "alpha": alpha,
            "round": self.round_index,
            "labeled_count": self.labeled_count,
            "unlabeled_count": self.unlabeled_count,
            "labeled_ratio": self.labeled_ratio,
            "target_budget_ratio": self.target_budget_ratio,
            "is_reporting_budget": self.is_reporting_budget,
            "batch_size_acquired": self.batch_size_acquired,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "training_time": self.training_time,
            "selection_time": self.selection_time,
            "inference_time": self.inference_time,
            "entropy_mean": self.entropy_mean,
            "entropy_std": self.entropy_std,
            "diversity_mean": self.diversity_mean,
            "diversity_std": self.diversity_std,
            "acquired_indices": ";".join(str(i) for i in self.acquired_indices),
            "acquired_labels": ";".join(str(lbl) for lbl in self.acquired_labels),
        }

    def to_json_dict(self) -> dict[str, Any]:
        """Return a rich JSON-serializable dictionary preserving list fields."""
        return {
            "round": self.round_index,
            "labeled_count": self.labeled_count,
            "unlabeled_count": self.unlabeled_count,
            "labeled_ratio": self.labeled_ratio,
            "target_budget_ratio": self.target_budget_ratio,
            "is_reporting_budget": self.is_reporting_budget,
            "batch_size_acquired": self.batch_size_acquired,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "training_time": self.training_time,
            "selection_time": self.selection_time,
            "inference_time": self.inference_time,
            "entropy_mean": self.entropy_mean,
            "entropy_std": self.entropy_std,
            "diversity_mean": self.diversity_mean,
            "diversity_std": self.diversity_std,
            "acquired_indices": list(self.acquired_indices),
            "acquired_labels": list(self.acquired_labels),
        }


class ResultLogger:
    """Collects round-by-round active learning metrics and exports CSV/JSON reports."""

    def __init__(
        self,
        dataset: str,
        model: str,
        strategy: str,
        seed: int,
        alpha: float | None = None,
        initial_indices: np.ndarray | None = None,
        initial_labels: np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.dataset = dataset
        self.model = model
        self.strategy = strategy
        self.seed = int(seed)
        self.alpha = float(alpha) if alpha is not None else None
        self.initial_indices: list[int] = (
            [int(x) for x in initial_indices.tolist()]
            if initial_indices is not None
            else []
        )
        self.initial_labels: list[int] = (
            [int(x) for x in initial_labels.tolist()]
            if initial_labels is not None
            else []
        )
        self.metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}
        self._records: list[RoundRecord] = []

    @property
    def records(self) -> tuple[RoundRecord, ...]:
        """Immutable view of all logged rounds."""
        return tuple(self._records)

    def save(self, record: RoundRecord) -> None:
        """Append a ``RoundRecord`` to the run history."""
        self._records.append(record)

    def log_round(
        self,
        *,
        round_index: int,
        labeled_count: int,
        unlabeled_count: int,
        labeled_ratio: float,
        target_budget_ratio: float,
        is_reporting_budget: bool,
        evaluation: EvaluationResult,
        acquired_indices: np.ndarray | None = None,
        acquired_labels: np.ndarray | None = None,
        diagnostics: dict[str, Any] | None = None,
    ) -> RoundRecord:
        """Construct and save a ``RoundRecord`` from an ``EvaluationResult``."""
        acq_idx = (
            [int(i) for i in acquired_indices.tolist()]
            if acquired_indices is not None
            else []
        )
        acq_lbl = (
            [int(lbl) for lbl in acquired_labels.tolist()]
            if acquired_labels is not None
            else []
        )
        diag_summary = _summarize_diagnostics(diagnostics)
        record = RoundRecord(
            round_index=round_index,
            labeled_count=labeled_count,
            unlabeled_count=unlabeled_count,
            labeled_ratio=labeled_ratio,
            target_budget_ratio=target_budget_ratio,
            is_reporting_budget=is_reporting_budget,
            batch_size_acquired=len(acq_idx),
            accuracy=evaluation.accuracy,
            precision=evaluation.precision,
            recall=evaluation.recall,
            f1_score=evaluation.f1_score,
            training_time=evaluation.training_time,
            selection_time=evaluation.selection_time,
            inference_time=evaluation.inference_time,
            acquired_indices=acq_idx,
            acquired_labels=acq_lbl,
            entropy_mean=diag_summary["entropy_mean"],
            entropy_std=diag_summary["entropy_std"],
            diversity_mean=diag_summary["diversity_mean"],
            diversity_std=diag_summary["diversity_std"],
        )
        self.save(record)
        return record

    def to_dataframe(self) -> pd.DataFrame:
        """Convert logged round records to a pandas DataFrame."""
        rows = [
            rec.to_flat_dict(
                dataset=self.dataset,
                model=self.model,
                strategy=self.strategy,
                seed=self.seed,
                alpha=self.alpha,
            )
            for rec in self._records
        ]
        return pd.DataFrame(rows)

    def save_csv(self, output_path: str | Path) -> Path:
        """Write flat per-round results to a CSV file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_csv(path, index=False)
        return path

    def save_json(self, output_path: str | Path) -> Path:
        """Write full structured run metadata and per-round records to JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": self.dataset,
            "model": self.model,
            "strategy": self.strategy,
            "seed": self.seed,
            "alpha": self.alpha,
            "initial_indices": self.initial_indices,
            "initial_labels": self.initial_labels,
            "metadata": self.metadata,
            "num_rounds": len(self._records),
            "total_training_time": float(sum(r.training_time for r in self._records)),
            "total_selection_time": float(sum(r.selection_time for r in self._records)),
            "rounds": [r.to_json_dict() for r in self._records],
        }
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        return path
