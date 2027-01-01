"""Phase 15 Experiment Management System: IDs, status tracking, resume, and consolidation."""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import tempfile
import time
import traceback
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.active_learning import ActiveLearner, build_budget_schedule
from src.active_learning.initial_sampling import sample_initial_indices
from src.datasets import Dataset
from src.experiments.pilot import (
    create_strategy_from_config,
    load_preprocessed_for_pilot,
)
from src.utils.config import DEFAULT_CONFIG_PATH, load_config, save_config

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False))


def _atomic_write_dataframe(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            df.to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def strategy_folder_name(strategy: str, alpha: float | None = None) -> str:
    """Resolve canonical folder name under ``results/<dataset>/<model>/``."""
    normalized = strategy.strip().lower()
    if normalized == "dynamic_hybrid" and alpha is not None and not np.isclose(alpha, 0.50):
        return f"dynamic_hybrid_alpha_{float(alpha):.2f}"
    if normalized == "static_hybrid" and alpha is not None and not np.isclose(alpha, 0.50):
        return f"static_hybrid_alpha_{float(alpha):.2f}"
    return normalized


@dataclass(frozen=True)
class ExperimentSpec:
    """Immutable specification of a single active learning experiment run."""

    dataset: str
    model: str
    strategy: str
    seed: int
    alpha: float | None = None
    initial_labeled_ratio: float | None = None
    target_budget_ratio: float | None = None
    batch_ratio: float | None = None

    def normalized(self, config: Mapping[str, Any]) -> ExperimentSpec:
        """Return a normalized copy with defaults resolved from ``config``."""
        al_cfg = config.get("active_learning", {})
        strat = self.strategy.strip().lower()
        alpha_val = self.alpha
        if strat in {"dynamic_hybrid", "static_hybrid"} and alpha_val is None:
            alpha_val = float(al_cfg.get("alpha", 0.50))
        elif strat == "dynamic_diversity":
            alpha_val = 0.0
        elif strat not in {"dynamic_hybrid", "static_hybrid"}:
            alpha_val = None

        return ExperimentSpec(
            dataset=self.dataset.strip().lower(),
            model=self.model.strip().lower(),
            strategy=strat,
            seed=int(self.seed),
            alpha=float(alpha_val) if alpha_val is not None else None,
            initial_labeled_ratio=float(
                self.initial_labeled_ratio
                if self.initial_labeled_ratio is not None
                else al_cfg.get("initial_labeled_ratio", 0.05)
            ),
            target_budget_ratio=float(
                self.target_budget_ratio
                if self.target_budget_ratio is not None
                else al_cfg.get("target_budget_ratio", 0.50)
            ),
            batch_ratio=float(
                self.batch_ratio
                if self.batch_ratio is not None
                else al_cfg.get("batch_ratio", 0.01)
            ),
        )

    @property
    def strategy_folder(self) -> str:
        """Subfolder name under ``results/<dataset>/<model>/``."""
        return strategy_folder_name(self.strategy, self.alpha)

    @property
    def experiment_id(self) -> str:
        """Deterministic unique experiment identifier."""
        key_payload = json.dumps(
            {
                "dataset": self.dataset,
                "model": self.model,
                "strategy": self.strategy,
                "alpha": self.alpha,
                "seed": self.seed,
                "initial_labeled_ratio": self.initial_labeled_ratio,
                "target_budget_ratio": self.target_budget_ratio,
                "batch_ratio": self.batch_ratio,
            },
            sort_keys=True,
        )
        short_hash = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:8]
        return (
            f"{self.dataset}__{self.model}__{self.strategy_folder}"
            f"__seed{self.seed}__{short_hash}"
        )


@dataclass
class ExperimentStatus:
    """Lifecycle and timing state recorded for a single managed experiment."""

    experiment_id: str
    run_uuid: str
    dataset: str
    model: str
    strategy: str
    strategy_folder: str
    seed: int
    alpha: float | None
    status: str  # "running" | "completed" | "failed" | "skipped"
    started_at: str
    finished_at: str | None
    duration_s: float | None
    expected_rounds: int
    completed_rounds: int
    run_dir: str
    error_type: str | None = None
    error_message: str | None = None
    restarted_from_incomplete: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "run_uuid": self.run_uuid,
            "dataset": self.dataset,
            "model": self.model,
            "strategy": self.strategy,
            "strategy_folder": self.strategy_folder,
            "seed": self.seed,
            "alpha": self.alpha,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_s": self.duration_s,
            "expected_rounds": self.expected_rounds,
            "completed_rounds": self.completed_rounds,
            "run_dir": self.run_dir,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "restarted_from_incomplete": self.restarted_from_incomplete,
        }


class ExperimentManager:
    """Automated, resumable, crash-safe manager for active learning experiments."""

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        results_root: str | Path | None = None,
        root: str | Path | None = None,
    ) -> None:
        self.config: dict[str, Any] = (
            dict(config) if config is not None else load_config(DEFAULT_CONFIG_PATH)
        )
        self.root = Path(root) if root is not None else None

        if results_root is not None:
            self.results_root = Path(results_root)
        else:
            rel_res = Path(self.config["paths"]["results"])
            self.results_root = (
                (self.root / rel_res)
                if (self.root is not None and not rel_res.is_absolute())
                else rel_res
            )
        self.results_root.mkdir(parents=True, exist_ok=True)
        self.failure_log_path = self.results_root / "failed_experiments.jsonl"
        self._dataset_cache: dict[str, Dataset] = {}

    def _get_dataset(self, name: str) -> Dataset:
        key = name.strip().lower()
        if key not in self._dataset_cache:
            self._dataset_cache[key] = load_preprocessed_for_pilot(
                key, self.config, root=self.root
            )
        return self._dataset_cache[key]

    def get_run_dir(self, spec: ExperimentSpec) -> Path:
        """Return ``results/<dataset>/<model>/<strategy_folder>/seed_<seed>/``."""
        norm = spec.normalized(self.config)
        return (
            self.results_root
            / norm.dataset
            / norm.model
            / norm.strategy_folder
            / f"seed_{norm.seed}"
        )

    def _expected_rounds(self, norm_spec: ExperimentSpec, dataset: Dataset) -> int:
        assert norm_spec.initial_labeled_ratio is not None
        assert norm_spec.target_budget_ratio is not None
        assert norm_spec.batch_ratio is not None
        init_idx = sample_initial_indices(
            dataset.y_train,
            initial_ratio=norm_spec.initial_labeled_ratio,
            seed=norm_spec.seed,
        )
        schedule = build_budget_schedule(
            num_train=dataset.num_train,
            initial_count=int(init_idx.size),
            initial_ratio=norm_spec.initial_labeled_ratio,
            target_budget_ratio=norm_spec.target_budget_ratio,
            batch_ratio=norm_spec.batch_ratio,
            reporting_budgets=self.config["active_learning"].get("reporting_budgets"),
        )
        return len(schedule)

    def inspect_status(
        self,
        spec: ExperimentSpec,
        expected_rounds: int | None = None,
    ) -> tuple[str, dict[str, Any] | None]:
        """Inspect persisted artifacts and classify as completed/incomplete/failed/missing."""
        norm = spec.normalized(self.config)
        run_dir = self.get_run_dir(norm)
        status_path = run_dir / "status.json"
        csv_path = run_dir / "metrics.csv"
        json_path = run_dir / "run_details.json"
        params_path = run_dir / "params.yaml"

        if not status_path.is_file():
            if run_dir.exists() and any(run_dir.iterdir()):
                return "incomplete", None
            return "missing", None

        try:
            status_data = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return "incomplete", None

        recorded_state = status_data.get("status")
        if recorded_state == "failed":
            return "failed", status_data
        if recorded_state != "completed":
            return "incomplete", status_data

        # Verify artifact integrity before trusting "completed"
        if not (csv_path.is_file() and json_path.is_file() and params_path.is_file()):
            return "incomplete", status_data

        try:
            df = pd.read_csv(csv_path)
            details = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            return "incomplete", status_data

        if df.empty or "accuracy" not in df.columns or "f1_score" not in df.columns:
            return "incomplete", status_data
        if df[["accuracy", "f1_score"]].isna().any().any():
            return "incomplete", status_data

        target_rounds = (
            expected_rounds
            if expected_rounds is not None
            else int(status_data.get("expected_rounds", 0))
        )
        if target_rounds > 0 and (
            len(df) != target_rounds or int(details.get("num_rounds", -1)) != target_rounds
        ):
            return "incomplete", status_data

        return "completed", status_data

    def is_completed(self, spec: ExperimentSpec) -> bool:
        """Return True iff the experiment has verified complete persisted artifacts."""
        norm = spec.normalized(self.config)
        dataset = self._get_dataset(norm.dataset)
        expected = self._expected_rounds(norm, dataset)
        state, _ = self.inspect_status(norm, expected_rounds=expected)
        return state == "completed"

    def _log_failure(
        self,
        status: ExperimentStatus,
        tb_text: str,
    ) -> None:
        entry = {
            **status.to_dict(),
            "traceback": tb_text,
        }
        self.failure_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.failure_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def run_experiment(
        self,
        dataset: str,
        model: str,
        strategy: str,
        seed: int,
        alpha: float | None = None,
        initial_labeled_ratio: float | None = None,
        target_budget_ratio: float | None = None,
        batch_ratio: float | None = None,
        force: bool = False,
        model_overrides: Mapping[str, Any] | None = None,
    ) -> ExperimentStatus:
        """Run a single active learning experiment with skip/resume and atomic saving."""
        spec = ExperimentSpec(
            dataset=dataset,
            model=model,
            strategy=strategy,
            seed=seed,
            alpha=alpha,
            initial_labeled_ratio=initial_labeled_ratio,
            target_budget_ratio=target_budget_ratio,
            batch_ratio=batch_ratio,
        ).normalized(self.config)

        run_dir = self.get_run_dir(spec)
        status_path = run_dir / "status.json"
        csv_path = run_dir / "metrics.csv"
        json_path = run_dir / "run_details.json"
        params_path = run_dir / "params.yaml"

        dataset_obj = self._get_dataset(spec.dataset)
        expected_rounds = self._expected_rounds(spec, dataset_obj)
        prior_state, prior_data = self.inspect_status(spec, expected_rounds=expected_rounds)

        if not force and prior_state == "completed" and prior_data is not None:
            logger.info("Skipping completed experiment: %s", spec.experiment_id)
            return ExperimentStatus(
                experiment_id=str(prior_data.get("experiment_id", spec.experiment_id)),
                run_uuid=str(prior_data.get("run_uuid", "")),
                dataset=spec.dataset,
                model=spec.model,
                strategy=spec.strategy,
                strategy_folder=spec.strategy_folder,
                seed=spec.seed,
                alpha=spec.alpha,
                status="skipped",
                started_at=str(prior_data.get("started_at", "")),
                finished_at=prior_data.get("finished_at"),
                duration_s=prior_data.get("duration_s"),
                expected_rounds=expected_rounds,
                completed_rounds=int(prior_data.get("completed_rounds", expected_rounds)),
                run_dir=str(run_dir),
            )

        restarted = prior_state in {"incomplete", "failed"}
        if restarted:
            logger.warning(
                "Restarting %s experiment: %s", prior_state, spec.experiment_id
            )

        run_dir.mkdir(parents=True, exist_ok=True)
        run_uuid = uuid.uuid4().hex
        started_at = _utc_now_iso()
        t0 = time.perf_counter()

        running_status = ExperimentStatus(
            experiment_id=spec.experiment_id,
            run_uuid=run_uuid,
            dataset=spec.dataset,
            model=spec.model,
            strategy=spec.strategy,
            strategy_folder=spec.strategy_folder,
            seed=spec.seed,
            alpha=spec.alpha,
            status="running",
            started_at=started_at,
            finished_at=None,
            duration_s=None,
            expected_rounds=expected_rounds,
            completed_rounds=0,
            run_dir=str(run_dir),
            restarted_from_incomplete=restarted,
        )
        _atomic_write_json(status_path, running_status.to_dict())

        # Persist exact run parameters before execution
        run_params = {
            "experiment_id": spec.experiment_id,
            "run_uuid": run_uuid,
            "dataset": spec.dataset,
            "model": spec.model,
            "strategy": spec.strategy,
            "strategy_folder": spec.strategy_folder,
            "seed": spec.seed,
            "alpha": spec.alpha,
            "initial_labeled_ratio": spec.initial_labeled_ratio,
            "target_budget_ratio": spec.target_budget_ratio,
            "batch_ratio": spec.batch_ratio,
            "reporting_budgets": self.config["active_learning"].get("reporting_budgets"),
            "hardware": self.config.get("hardware", {}),
            "model_params": {
                **dict(self.config.get("models", {}).get(spec.model, {})),
                **(dict(model_overrides) if model_overrides is not None else {}),
            },
        }
        save_config(run_params, params_path)

        try:
            strategy_obj = create_strategy_from_config(
                name=spec.strategy,
                seed=spec.seed,
                config=self.config,
                alpha=spec.alpha,
            )
            learner = ActiveLearner(
                dataset=dataset_obj,
                model_name=spec.model,
                strategy=strategy_obj,
                config=self.config,
                seed=spec.seed,
                initial_labeled_ratio=spec.initial_labeled_ratio,
                target_budget_ratio=spec.target_budget_ratio,
                batch_ratio=spec.batch_ratio,
                model_overrides=model_overrides,
            )
            run_result = learner.run()

            # Atomic artifact persistence
            df = run_result.dataframe.copy()
            df.insert(0, "experiment_id", spec.experiment_id)
            df.insert(1, "strategy_folder", spec.strategy_folder)
            _atomic_write_dataframe(csv_path, df)

            details_payload = {
                "experiment_id": spec.experiment_id,
                "run_uuid": run_uuid,
                "dataset": run_result.dataset_name,
                "model": run_result.model_name,
                "strategy": run_result.strategy_name,
                "strategy_folder": spec.strategy_folder,
                "seed": run_result.seed,
                "alpha": run_result.alpha,
                "initial_indices": run_result.initial_indices.tolist(),
                "num_rounds": run_result.num_rounds,
                "total_training_time": run_result.total_training_time,
                "total_selection_time": run_result.total_selection_time,
                "rounds": [r.to_json_dict() for r in run_result.records],
            }
            _atomic_write_json(json_path, details_payload)

            duration_s = time.perf_counter() - t0
            completed_status = ExperimentStatus(
                experiment_id=spec.experiment_id,
                run_uuid=run_uuid,
                dataset=spec.dataset,
                model=spec.model,
                strategy=spec.strategy,
                strategy_folder=spec.strategy_folder,
                seed=spec.seed,
                alpha=spec.alpha,
                status="completed",
                started_at=started_at,
                finished_at=_utc_now_iso(),
                duration_s=duration_s,
                expected_rounds=expected_rounds,
                completed_rounds=run_result.num_rounds,
                run_dir=str(run_dir),
                restarted_from_incomplete=restarted,
            )
            _atomic_write_json(status_path, completed_status.to_dict())
            gc.collect()
            return completed_status

        except Exception as exc:
            duration_s = time.perf_counter() - t0
            tb_text = traceback.format_exc()
            failed_status = ExperimentStatus(
                experiment_id=spec.experiment_id,
                run_uuid=run_uuid,
                dataset=spec.dataset,
                model=spec.model,
                strategy=spec.strategy,
                strategy_folder=spec.strategy_folder,
                seed=spec.seed,
                alpha=spec.alpha,
                status="failed",
                started_at=started_at,
                finished_at=_utc_now_iso(),
                duration_s=duration_s,
                expected_rounds=expected_rounds,
                completed_rounds=0,
                run_dir=str(run_dir),
                error_type=type(exc).__name__,
                error_message=str(exc),
                restarted_from_incomplete=restarted,
            )
            _atomic_write_json(status_path, failed_status.to_dict())
            self._log_failure(failed_status, tb_text)
            logger.error(
                "Experiment failed (%s): %s: %s",
                spec.experiment_id,
                type(exc).__name__,
                exc,
            )
            return failed_status

    def run_specs(
        self,
        specs: Sequence[ExperimentSpec],
        suite_name: str = "experiments",
        force: bool = False,
        continue_on_error: bool = True,
        show_progress: bool = False,
        consolidate: bool = True,
        output_tables_dir: str | Path | None = None,
        model_overrides: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute an ordered list of ``ExperimentSpec`` runs and consolidate outputs."""
        normalized_specs = [s.normalized(self.config) for s in specs]
        statuses: list[ExperimentStatus] = []

        iterator = (
            tqdm(normalized_specs, desc=suite_name, unit="run")
            if show_progress
            else normalized_specs
        )

        for spec in iterator:
            st = self.run_experiment(
                dataset=spec.dataset,
                model=spec.model,
                strategy=spec.strategy,
                seed=spec.seed,
                alpha=spec.alpha,
                initial_labeled_ratio=spec.initial_labeled_ratio,
                target_budget_ratio=spec.target_budget_ratio,
                batch_ratio=spec.batch_ratio,
                force=force,
                model_overrides=model_overrides,
            )
            statuses.append(st)
            if st.status == "failed" and not continue_on_error:
                raise RuntimeError(
                    f"Experiment '{st.experiment_id}' failed: "
                    f"{st.error_type}: {st.error_message}"
                )

        completed_count = sum(1 for s in statuses if s.status == "completed")
        skipped_count = sum(1 for s in statuses if s.status == "skipped")
        failed_count = sum(1 for s in statuses if s.status == "failed")
        restarted_count = sum(1 for s in statuses if s.restarted_from_incomplete)

        consolidation_info: dict[str, Any] | None = None
        if consolidate:
            tables_dir = (
                Path(output_tables_dir)
                if output_tables_dir is not None
                else (self.results_root / "tables")
            )
            consolidation_info = self.consolidate_results(
                specs=normalized_specs,
                output_csv=tables_dir / f"{suite_name}_consolidated.csv",
                manifest_csv=tables_dir / f"{suite_name}_manifest.csv",
            )

        return {
            "suite_name": suite_name,
            "total_specs": len(normalized_specs),
            "executed_completed": completed_count,
            "skipped_completed": skipped_count,
            "failed": failed_count,
            "restarted_from_incomplete": restarted_count,
            "statuses": statuses,
            "consolidation": consolidation_info,
        }

    def run_grid(
        self,
        datasets: Sequence[str],
        models: Sequence[str],
        strategies: Sequence[str],
        seeds: Sequence[int],
        alpha: float | None = None,
        initial_labeled_ratio: float | None = None,
        target_budget_ratio: float | None = None,
        batch_ratio: float | None = None,
        suite_name: str = "grid",
        force: bool = False,
        continue_on_error: bool = True,
        show_progress: bool = False,
        consolidate: bool = True,
        output_tables_dir: str | Path | None = None,
        model_overrides: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run the full Cartesian grid ``dataset × model × strategy × seed``."""
        specs: list[ExperimentSpec] = []
        for ds_name in datasets:
            for model_name in models:
                for strat_name in strategies:
                    for seed in seeds:
                        specs.append(
                            ExperimentSpec(
                                dataset=ds_name,
                                model=model_name,
                                strategy=strat_name,
                                seed=int(seed),
                                alpha=alpha,
                                initial_labeled_ratio=initial_labeled_ratio,
                                target_budget_ratio=target_budget_ratio,
                                batch_ratio=batch_ratio,
                            )
                        )
        return self.run_specs(
            specs=specs,
            suite_name=suite_name,
            force=force,
            continue_on_error=continue_on_error,
            show_progress=show_progress,
            consolidate=consolidate,
            output_tables_dir=output_tables_dir,
            model_overrides=model_overrides,
        )

    def consolidate_results(
        self,
        specs: Sequence[ExperimentSpec] | None = None,
        output_csv: str | Path | None = None,
        manifest_csv: str | Path | None = None,
    ) -> dict[str, Any]:
        """Merge completed per-run CSVs and produce a status manifest table."""
        frames: list[pd.DataFrame] = []
        manifest_rows: list[dict[str, Any]] = []
        missing_ids: list[str] = []

        if specs is not None:
            for raw_spec in specs:
                norm = raw_spec.normalized(self.config)
                run_dir = self.get_run_dir(norm)
                state, status_data = self.inspect_status(norm)
                manifest_rows.append(
                    {
                        "experiment_id": norm.experiment_id,
                        "dataset": norm.dataset,
                        "model": norm.model,
                        "strategy": norm.strategy,
                        "strategy_folder": norm.strategy_folder,
                        "seed": norm.seed,
                        "alpha": norm.alpha,
                        "status": state,
                        "started_at": status_data.get("started_at") if status_data else None,
                        "finished_at": status_data.get("finished_at") if status_data else None,
                        "duration_s": status_data.get("duration_s") if status_data else None,
                        "completed_rounds": (
                            status_data.get("completed_rounds", 0) if status_data else 0
                        ),
                        "error_message": (
                            status_data.get("error_message") if status_data else None
                        ),
                        "run_dir": str(run_dir),
                    }
                )
                if state == "completed":
                    frames.append(pd.read_csv(run_dir / "metrics.csv"))
                else:
                    missing_ids.append(norm.experiment_id)
        else:
            for status_file in sorted(self.results_root.rglob("status.json")):
                try:
                    status_data = json.loads(status_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                run_dir = status_file.parent
                csv_file = run_dir / "metrics.csv"
                state = str(status_data.get("status", "unknown"))
                manifest_rows.append(
                    {
                        "experiment_id": status_data.get("experiment_id"),
                        "dataset": status_data.get("dataset"),
                        "model": status_data.get("model"),
                        "strategy": status_data.get("strategy"),
                        "strategy_folder": status_data.get("strategy_folder"),
                        "seed": status_data.get("seed"),
                        "alpha": status_data.get("alpha"),
                        "status": state,
                        "started_at": status_data.get("started_at"),
                        "finished_at": status_data.get("finished_at"),
                        "duration_s": status_data.get("duration_s"),
                        "completed_rounds": status_data.get("completed_rounds", 0),
                        "error_message": status_data.get("error_message"),
                        "run_dir": str(run_dir),
                    }
                )
                if state == "completed" and csv_file.is_file():
                    frames.append(pd.read_csv(csv_file))
                else:
                    missing_ids.append(str(status_data.get("experiment_id", run_dir)))

        consolidated_df = (
            pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        )
        manifest_df = pd.DataFrame(manifest_rows)

        saved_csv: Path | None = None
        if output_csv is not None:
            saved_csv = Path(output_csv)
            _atomic_write_dataframe(saved_csv, consolidated_df)

        saved_manifest: Path | None = None
        if manifest_csv is not None:
            saved_manifest = Path(manifest_csv)
            _atomic_write_dataframe(saved_manifest, manifest_df)

        return {
            "completed_runs": len(frames),
            "missing_or_incomplete_runs": len(missing_ids),
            "missing_experiment_ids": missing_ids,
            "total_rows": int(len(consolidated_df)),
            "consolidated_csv": str(saved_csv) if saved_csv is not None else None,
            "manifest_csv": str(saved_manifest) if saved_manifest is not None else None,
            "dataframe": consolidated_df,
            "manifest": manifest_df,
        }
