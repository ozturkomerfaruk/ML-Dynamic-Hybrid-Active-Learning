"""Active Learning Engine orchestrating pool, oracle, model, strategy, and evaluator."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.active_learning.pool_manager import (
    Oracle,
    PoolManager,
    initialize_active_learning_pool,
)
from src.active_learning.result_logger import ResultLogger, RoundRecord
from src.datasets.base import Dataset
from src.evaluation import Evaluator, measure_selection, measure_training
from src.models import ModelFactory
from src.strategies.base import BaseStrategy
from src.utils.seed import set_seed

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BudgetStep:
    """Single target point on the active learning budget schedule."""

    round_index: int
    target_ratio: float
    target_count: int
    is_reporting_budget: bool


def build_budget_schedule(
    num_train: int,
    initial_count: int,
    initial_ratio: float = 0.05,
    target_budget_ratio: float = 0.50,
    batch_ratio: float = 0.01,
    reporting_budgets: Sequence[float] | None = None,
) -> list[BudgetStep]:
    """Construct a monotonically increasing budget schedule hitting every milestone.

    Guarantees that Round 0 starts at ``initial_count``, subsequent rounds step by
    ``batch_ratio`` of the training pool, and every reporting budget within
    ``[initial_ratio, target_budget_ratio]`` (including ``target_budget_ratio``)
    is hit at its exact rounded sample count without drift or overshoot.
    """
    if num_train < 2:
        raise ValueError(f"num_train must be >= 2, got {num_train}.")
    if not (1 <= initial_count <= num_train):
        raise ValueError(
            f"initial_count ({initial_count}) must lie in [1, {num_train}]."
        )
    if not (0.0 < initial_ratio <= target_budget_ratio <= 1.0):
        raise ValueError(
            "Budget ratios must satisfy 0 < initial_ratio <= target_budget_ratio <= 1."
        )
    if not (0.0 < batch_ratio <= 1.0):
        raise ValueError(f"batch_ratio must lie in (0, 1], got {batch_ratio}.")

    tol = 1e-9
    report_set: list[float] = []
    if reporting_budgets is not None:
        for b in reporting_budgets:
            bf = float(b)
            if initial_ratio - tol <= bf <= target_budget_ratio + tol:
                report_set.append(round(bf, 6))
    if not any(abs(b - initial_ratio) <= 1e-6 for b in report_set):
        report_set.append(round(initial_ratio, 6))
    if not any(abs(b - target_budget_ratio) <= 1e-6 for b in report_set):
        report_set.append(round(target_budget_ratio, 6))

    # Build grid ratios from initial_ratio to target_budget_ratio in increments of batch_ratio
    grid_ratios: list[float] = [round(initial_ratio, 6)]
    step_num = 1
    while True:
        candidate = round(initial_ratio + step_num * batch_ratio, 6)
        if candidate >= target_budget_ratio - 1e-6:
            break
        grid_ratios.append(candidate)
        step_num += 1
    if abs(grid_ratios[-1] - target_budget_ratio) > 1e-6:
        grid_ratios.append(round(target_budget_ratio, 6))

    # Union grid ratios with reporting budgets so every milestone is explicitly landed on
    combined_ratios = sorted(set(grid_ratios + report_set))

    def _is_reporting(ratio: float) -> bool:
        return any(abs(ratio - rb) <= 1e-6 for rb in report_set)

    # Convert to strictly increasing target counts, preserving reporting flags on collisions
    steps_by_count: dict[int, tuple[float, bool]] = {}
    steps_by_count[initial_count] = (round(initial_ratio, 6), _is_reporting(initial_ratio))

    max_target_count = min(
        num_train, max(initial_count, int(round(num_train * target_budget_ratio)))
    )

    for ratio in combined_ratios[1:]:
        count = min(max_target_count, max(initial_count, int(round(num_train * ratio))))
        is_rep = _is_reporting(ratio)
        if count in steps_by_count:
            prev_ratio, prev_rep = steps_by_count[count]
            # Keep reporting flag if either colliding ratio is a reporting milestone
            chosen_ratio = ratio if is_rep else prev_ratio
            steps_by_count[count] = (chosen_ratio, prev_rep or is_rep)
        else:
            steps_by_count[count] = (ratio, is_rep)

    ordered_counts = sorted(steps_by_count.keys())
    return [
        BudgetStep(
            round_index=idx,
            target_ratio=steps_by_count[cnt][0],
            target_count=cnt,
            is_reporting_budget=steps_by_count[cnt][1],
        )
        for idx, cnt in enumerate(ordered_counts)
    ]


@dataclass
class ActiveLearningRunResult:
    """Complete output of an automated active learning experiment run."""

    dataset_name: str
    model_name: str
    strategy_name: str
    seed: int
    alpha: float | None
    initial_indices: np.ndarray
    schedule: tuple[BudgetStep, ...]
    records: tuple[RoundRecord, ...]
    dataframe: pd.DataFrame
    total_training_time: float
    total_selection_time: float
    logger: ResultLogger

    @property
    def final_record(self) -> RoundRecord:
        """Last evaluated round record."""
        return self.records[-1]

    @property
    def num_rounds(self) -> int:
        """Number of evaluation rounds completed."""
        return len(self.records)


class ActiveLearner:
    """End-to-end active learning engine coordinating all experiment components."""

    def __init__(
        self,
        dataset: Dataset,
        model_name: str,
        strategy: BaseStrategy,
        config: Mapping[str, Any] | None = None,
        seed: int = 42,
        initial_labeled_ratio: float | None = None,
        target_budget_ratio: float | None = None,
        batch_ratio: float | None = None,
        reporting_budgets: Sequence[float] | None = None,
        model_overrides: Mapping[str, Any] | None = None,
        pool: PoolManager | None = None,
        oracle: Oracle | None = None,
        evaluator: Evaluator | None = None,
    ) -> None:
        if (pool is None) != (oracle is None):
            raise ValueError(
                "pool and oracle must either both be provided or both be None."
            )

        al_cfg = config.get("active_learning", {}) if config is not None else {}

        self.dataset = dataset
        self.model_name = model_name.strip().lower()
        self.strategy = strategy
        self.config = dict(config) if config is not None else None
        self.seed = int(seed)
        self.initial_labeled_ratio = float(
            initial_labeled_ratio
            if initial_labeled_ratio is not None
            else al_cfg.get("initial_labeled_ratio", 0.05)
        )
        self.target_budget_ratio = float(
            target_budget_ratio
            if target_budget_ratio is not None
            else al_cfg.get("target_budget_ratio", 0.50)
        )
        self.batch_ratio = float(
            batch_ratio
            if batch_ratio is not None
            else al_cfg.get("batch_ratio", 0.01)
        )
        self.reporting_budgets: tuple[float, ...] | None = (
            tuple(float(b) for b in reporting_budgets)
            if reporting_budgets is not None
            else (
                tuple(float(b) for b in al_cfg["reporting_budgets"])
                if "reporting_budgets" in al_cfg
                else None
            )
        )
        self.model_overrides: dict[str, Any] = (
            dict(model_overrides) if model_overrides is not None else {}
        )
        self._custom_pool = pool
        self._custom_oracle = oracle
        self._evaluator = (
            evaluator
            if evaluator is not None
            else Evaluator(num_classes=dataset.num_classes)
        )

    def run(
        self,
        csv_path: str | Path | None = None,
        json_path: str | Path | None = None,
    ) -> ActiveLearningRunResult:
        """Execute the full active learning loop from initial pool to target budget."""
        set_seed(self.seed)

        if self._custom_pool is not None and self._custom_oracle is not None:
            pool = self._custom_pool
            oracle = self._custom_oracle
            initial_indices = pool.initial_indices
        else:
            pool, oracle, initial_indices = initialize_active_learning_pool(
                X_train=self.dataset.X_train,
                y_train=self.dataset.y_train,
                initial_ratio=self.initial_labeled_ratio,
                seed=self.seed,
            )

        schedule = build_budget_schedule(
            num_train=self.dataset.num_train,
            initial_count=pool.num_labeled,
            initial_ratio=self.initial_labeled_ratio,
            target_budget_ratio=self.target_budget_ratio,
            batch_ratio=self.batch_ratio,
            reporting_budgets=self.reporting_budgets,
        )

        alpha_value = getattr(self.strategy, "alpha", None)
        _, initial_labels = pool.get_labeled_data()
        result_logger = ResultLogger(
            dataset=self.dataset.name,
            model=self.model_name,
            strategy=self.strategy.name,
            seed=self.seed,
            alpha=alpha_value,
            initial_indices=initial_indices,
            initial_labels=initial_labels,
            metadata={
                "initial_labeled_ratio": self.initial_labeled_ratio,
                "target_budget_ratio": self.target_budget_ratio,
                "batch_ratio": self.batch_ratio,
                "strategy_params": self.strategy.get_params(),
                "model_overrides": self.model_overrides,
                "num_train": self.dataset.num_train,
                "num_test": self.dataset.num_test,
                "num_features": self.dataset.num_features,
                "num_classes": self.dataset.num_classes,
            },
        )

        round_idx = 0
        last_selection_time = 0.0
        last_acquired_indices: np.ndarray | None = None
        last_acquired_labels: np.ndarray | None = None
        last_diagnostics: dict[str, Any] | None = None

        while True:
            step = schedule[round_idx]

            # 1. Fetch current labeled data
            X_labeled, y_labeled = pool.get_labeled_data()

            # 2. Instantiate a fresh classifier and train from scratch
            model = ModelFactory.create(
                name=self.model_name,
                seed=self.seed,
                config=self.config,
                num_classes=self.dataset.num_classes,
                **self.model_overrides,
            )
            fitted_model, training_time = measure_training(model, X_labeled, y_labeled)

            # 3. Evaluate on held-out test set
            eval_result = self._evaluator.evaluate(
                fitted_model,
                self.dataset.X_test,
                self.dataset.y_test,
                training_time=training_time,
                selection_time=last_selection_time,
            )

            # 4. Log round metrics, timings, and acquisitions
            result_logger.log_round(
                round_index=round_idx,
                labeled_count=pool.num_labeled,
                unlabeled_count=pool.num_unlabeled,
                labeled_ratio=pool.get_labeled_ratio(),
                target_budget_ratio=step.target_ratio,
                is_reporting_budget=step.is_reporting_budget,
                evaluation=eval_result,
                acquired_indices=last_acquired_indices,
                acquired_labels=last_acquired_labels,
                diagnostics=last_diagnostics,
            )

            if step.is_reporting_budget:
                logger.info(
                    "[%s | %s | %s | seed=%d] round=%d labeled=%d (%.2f%%) acc=%.4f f1=%.4f",
                    self.dataset.name,
                    self.model_name,
                    self.strategy.name,
                    self.seed,
                    round_idx,
                    pool.num_labeled,
                    pool.get_labeled_ratio() * 100.0,
                    eval_result.accuracy,
                    eval_result.f1_score,
                )

            # 5. Check stopping budget
            if round_idx >= len(schedule) - 1 or pool.num_unlabeled == 0:
                break

            # 6. Select next batch of unlabeled samples
            next_step = schedule[round_idx + 1]
            batch_size = min(
                max(0, next_step.target_count - pool.num_labeled),
                pool.num_unlabeled,
            )
            if batch_size == 0:
                break

            X_unlabeled = pool.get_unlabeled_data()
            local_selected, last_selection_time = measure_selection(
                self.strategy,
                fitted_model,
                X_labeled,
                y_labeled,
                X_unlabeled,
                batch_size,
            )
            last_diagnostics = self.strategy.last_diagnostics
            global_selected = pool.resolve_unlabeled_positions(local_selected)

            # 7. Query Oracle for ground-truth labels
            revealed_labels = oracle.query(global_selected)

            # 8. Update labeled and unlabeled pools
            pool.add_labeled_samples(global_selected, revealed_labels)

            last_acquired_indices = global_selected
            last_acquired_labels = revealed_labels
            round_idx += 1

        if csv_path is not None:
            result_logger.save_csv(csv_path)
        if json_path is not None:
            result_logger.save_json(json_path)

        df = result_logger.to_dataframe()
        return ActiveLearningRunResult(
            dataset_name=self.dataset.name,
            model_name=self.model_name,
            strategy_name=self.strategy.name,
            seed=self.seed,
            alpha=float(alpha_value) if alpha_value is not None else None,
            initial_indices=initial_indices.copy(),
            schedule=tuple(schedule),
            records=result_logger.records,
            dataframe=df,
            total_training_time=float(sum(r.training_time for r in result_logger.records)),
            total_selection_time=float(sum(r.selection_time for r in result_logger.records)),
            logger=result_logger,
        )
