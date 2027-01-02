"""Unified Phase 23 CLI entrypoint for ML-Dynamic-Hybrid-Active-Learning.

Supported canonical modes (Phase 23 specification):
    python main.py --mode pilot
    python main.py --mode benchmark
    python main.py --mode full-supervised
    python main.py --mode sensitivity
    python main.py --mode ablation
    python main.py --mode analyze
    python main.py --mode visualize

Additional utility modes:
    python main.py --mode eda
    python main.py --mode smoke
    python main.py --mode prototype
    python main.py --mode verify
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_EXPERIMENT_CONFIG = PROJECT_ROOT / "configs" / "experiment.yaml"
DEFAULT_FROZEN_CONFIG = PROJECT_ROOT / "configs" / "frozen_benchmark.yaml"

CANONICAL_MODES: tuple[str, ...] = (
    "pilot",
    "benchmark",
    "full-supervised",
    "sensitivity",
    "ablation",
    "analyze",
    "visualize",
)
EXTRA_MODES: tuple[str, ...] = (
    "eda",
    "smoke",
    "prototype",
    "verify",
)
ALL_MODES: tuple[str, ...] = CANONICAL_MODES + EXTRA_MODES


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser for the unified project CLI."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "ML-Dynamic-Hybrid-Active-Learning — Unified command-line interface "
            "for experiments, analysis, visualization, and integrity verification."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Canonical Phase 23 commands:\n"
            "  python main.py --mode pilot\n"
            "  python main.py --mode full-supervised\n"
            "  python main.py --mode benchmark\n"
            "  python main.py --mode sensitivity\n"
            "  python main.py --mode ablation\n"
            "  python main.py --mode analyze\n"
            "  python main.py --mode visualize\n"
            "  python main.py --mode verify\n"
        ),
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=ALL_MODES,
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Optional YAML configuration file. Defaults to configs/frozen_benchmark.yaml "
            "when present (or configs/experiment.yaml for --mode pilot)."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run already completed experiments instead of resuming/skipping.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("digits", "har"),
        default=None,
        help="Optional dataset subset for supported modes (eda, smoke, pilot, full-supervised, benchmark, sensitivity, ablation).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("logistic_regression", "random_forest", "svm", "xgboost"),
        default=None,
        help="Optional classifier subset for supported modes (smoke, pilot, full-supervised, benchmark, sensitivity, ablation).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional random seed override for benchmark suites.",
    )
    parser.add_argument(
        "--skip-cv",
        action="store_true",
        help="Skip within-train CV tuning in --mode pilot.",
    )
    parser.add_argument(
        "--skip-hw-profile",
        action="store_true",
        help="Skip hardware thread/chunk profiling in --mode pilot.",
    )
    parser.add_argument(
        "--skip-stats",
        action="store_true",
        help="In --mode analyze, run only Phase 20 result processing and skip Phase 21 statistical tests.",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="In --mode analyze, run only Phase 21 statistical analysis using existing processed tables.",
    )
    parser.add_argument(
        "--skip-compliance",
        action="store_true",
        help="In --mode analyze, skip the interim-report compliance supplement (outlier/distance/calibration).",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="Optional override for experiment results root directory (default: results).",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=None,
        help="Optional override for processed tables directory (default: results/tables).",
    )
    parser.add_argument(
        "--stats-dir",
        type=Path,
        default=None,
        help="Optional override for statistical analysis directory (default: results/stats).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Optional override for visualization output directory (default: results/figures).",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default=None,
        help="Optional logging verbosity override.",
    )
    return parser


def resolve_config(mode: str, config_path: Path | None = None) -> tuple[dict[str, Any], Path]:
    """Load the appropriate YAML configuration for ``mode``."""
    from src.utils.config import load_config

    if config_path is not None:
        resolved = config_path
    elif mode == "pilot":
        resolved = DEFAULT_EXPERIMENT_CONFIG
    elif DEFAULT_FROZEN_CONFIG.is_file():
        resolved = DEFAULT_FROZEN_CONFIG
    else:
        resolved = DEFAULT_EXPERIMENT_CONFIG
    return load_config(resolved), resolved


def _filter_combos(
    default_combos: Sequence[tuple[str, str]],
    datasets: Sequence[str] | None,
    models: Sequence[str] | None,
) -> tuple[tuple[str, str], ...]:
    ds_set = set(datasets) if datasets else None
    mdl_set = set(models) if models else None
    filtered = tuple(
        (ds, mdl)
        for ds, mdl in default_combos
        if (ds_set is None or ds in ds_set) and (mdl_set is None or mdl in mdl_set)
    )
    if not filtered:
        raise ValueError(
            f"Empty dataset/model combination filter: datasets={datasets!r}, models={models!r}"
        )
    return filtered


def run_verify_audit(
    config: Mapping[str, Any],
    *,
    root: Path = PROJECT_ROOT,
    results_root: Path | None = None,
    tables_dir: Path | None = None,
    stats_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Run final non-destructive verification: environment, zero-leakage, and completeness."""
    import numpy as np
    import pandas as pd

    from src.active_learning import initialize_active_learning_pool
    from src.datasets import DatasetFactory
    from src.preprocessing import preprocess_dataset
    from src.utils.config import load_config
    from src.utils.environment import REQUIRED_PACKAGES, check_environment

    t0 = time.perf_counter()
    res_root = Path(results_root) if results_root is not None else (root / "results")
    tbl_dir = Path(tables_dir) if tables_dir is not None else (res_root / "tables")
    st_dir = Path(stats_dir) if stats_dir is not None else (res_root / "stats")
    fig_dir = Path(figures_dir) if figures_dir is not None else (res_root / "figures")

    checks: dict[str, dict[str, Any]] = {}

    # 1. Environment & pinned dependencies
    env_report = check_environment(verbose=False)
    env_ok = (
        len(env_report["packages"]) == len(REQUIRED_PACKAGES)
        and env_report["xgboost_smoke_proba_shape"] == (4, 2)
    )
    checks["environment"] = {
        "passed": bool(env_ok),
        "python_version": env_report["python_version"],
        "platform": env_report["platform"],
        "dependencies_ok": len(env_report["packages"]),
        "dependencies_total": len(REQUIRED_PACKAGES),
    }

    # 2. Frozen config parity
    exp_cfg = load_config(root / "configs" / "experiment.yaml")
    frz_cfg = load_config(root / "configs" / "frozen_benchmark.yaml")
    parity_ok = (
        exp_cfg["models"] == frz_cfg["models"]
        and exp_cfg["hardware"] == frz_cfg["hardware"]
        and exp_cfg["active_learning"] == frz_cfg["active_learning"]
    )
    checks["frozen_config_parity"] = {
        "passed": bool(parity_ok),
        "models_match": exp_cfg["models"] == frz_cfg["models"],
        "hardware_match": exp_cfg["hardware"] == frz_cfg["hardware"],
        "active_learning_match": exp_cfg["active_learning"] == frz_cfg["active_learning"],
    }

    # 3. Data leakage audit (datasets + train-only StandardScaler + Pool/Oracle isolation)
    leakage_details: dict[str, Any] = {}
    leakage_ok = True
    for ds_name in ("digits", "har"):
        raw_ds = DatasetFactory.load(ds_name, config=config, root=root)
        pre_result = preprocess_dataset(raw_ds, fit_on_train_only=True)
        scaled_ds = pre_result.dataset

        # Verify StandardScaler was fitted strictly on X_train (not X_train + X_test)
        expected_mean = np.mean(raw_ds.X_train, axis=0)
        expected_std = np.std(raw_ds.X_train, axis=0)
        mean_err = float(np.max(np.abs(pre_result.scaler.mean_ - expected_mean)))
        scale_mask = expected_std > 0
        std_err = float(
            np.max(np.abs(pre_result.scaler.scale_[scale_mask] - expected_std[scale_mask]))
        )
        finite_ok = bool(
            np.isfinite(scaled_ds.X_train).all() and np.isfinite(scaled_ds.X_test).all()
        )

        # Verify HAR subject disjointness
        subject_disjoint = True
        if raw_ds.train_subjects is not None and raw_ds.test_subjects is not None:
            overlap = set(np.unique(raw_ds.train_subjects).tolist()) & set(
                np.unique(raw_ds.test_subjects).tolist()
            )
            subject_disjoint = len(overlap) == 0

        # Verify Pool/Oracle isolation and no duplicate re-selection
        pool, oracle, init_idx = initialize_active_learning_pool(
            X_train=scaled_ds.X_train,
            y_train=scaled_ds.y_train,
            initial_ratio=float(config["active_learning"]["initial_labeled_ratio"]),
            seed=int(config["project"]["seed"]),
        )
        _, init_labels = pool.get_labeled_data()
        unlabeled_idx = pool.get_unlabeled_indices()
        disjoint_pool = len(set(init_idx.tolist()) & set(unlabeled_idx.tolist())) == 0
        no_unlabeled_labels_attr = not hasattr(pool, "y_unlabeled") and not hasattr(
            pool, "_y_train"
        )
        all_classes_covered = (
            len(np.unique(init_labels)) == int(scaled_ds.num_classes)
        )
        # Verify querying 1 unlabeled sample moves it cleanly out of unlabeled pool
        probe_idx = np.array([int(unlabeled_idx[0])], dtype=np.int64)
        probe_lbl = oracle.query(probe_idx)
        pool.add_labeled_samples(probe_idx, probe_lbl)
        moved_cleanly = int(probe_idx[0]) not in set(pool.get_unlabeled_indices().tolist())

        ds_ok = (
            mean_err < 1e-10
            and std_err < 1e-10
            and finite_ok
            and subject_disjoint
            and disjoint_pool
            and no_unlabeled_labels_attr
            and all_classes_covered
            and moved_cleanly
        )
        leakage_ok = leakage_ok and ds_ok
        leakage_details[ds_name] = {
            "passed": ds_ok,
            "scaler_train_mean_max_err": mean_err,
            "scaler_train_std_max_err": std_err,
            "finite_outputs": finite_ok,
            "subject_disjoint": subject_disjoint,
            "pool_disjoint": disjoint_pool,
            "pool_hides_unlabeled_labels": no_unlabeled_labels_attr,
            "initial_covers_all_classes": all_classes_covered,
            "oracle_update_prevents_reselection": moved_cleanly,
        }
    checks["zero_data_leakage"] = {"passed": leakage_ok, "datasets": leakage_details}

    # 4. Full Supervised (80 runs) & Active Learning (880 runs = 40,480 rows) completeness
    fs_csv = tbl_dir / "full_supervised_runs.csv"
    p20_json = tbl_dir / "phase20_result_processing_summary.json"
    all_rounds_csv = tbl_dir / "processed_all_rounds.csv"
    per_run_csv = tbl_dir / "processed_per_run_metrics.csv"

    fs_count = int(len(pd.read_csv(fs_csv))) if fs_csv.is_file() else 0
    p20_data = json.loads(p20_json.read_text(encoding="utf-8")) if p20_json.is_file() else {}
    p20_audit = p20_data.get("audit", {})
    all_rounds_rows = int(len(pd.read_csv(all_rounds_csv))) if all_rounds_csv.is_file() else 0
    per_run_rows = int(len(pd.read_csv(per_run_csv))) if per_run_csv.is_file() else 0
    status_files = len(list(res_root.rglob("status.json")))
    metrics_files = len(list(res_root.rglob("metrics.csv")))

    exp_complete_ok = (
        fs_count == 80
        and p20_audit.get("all_complete") is True
        and p20_audit.get("completed_unique_al_runs") == 880
        and p20_audit.get("missing_runs_count") == 0
        and p20_audit.get("failed_runs_count") == 0
        and all_rounds_rows == 40480
        and per_run_rows == 880
        and status_files == 880
        and metrics_files == 880
    )
    checks["experiment_completeness"] = {
        "passed": exp_complete_ok,
        "full_supervised_runs": fs_count,
        "unique_al_runs_audited": p20_audit.get("completed_unique_al_runs"),
        "all_rounds_rows": all_rounds_rows,
        "per_run_rows": per_run_rows,
        "individual_status_files": status_files,
        "individual_metrics_files": metrics_files,
        "missing_runs": p20_audit.get("missing_runs_count"),
        "failed_runs": p20_audit.get("failed_runs_count"),
    }

    # 5. Statistical analysis completeness (520 paired tests: 32 pre-registered m=4 + 488 extended)
    p21_json = st_dir / "phase21_statistical_summary.json"
    p21_data = json.loads(p21_json.read_text(encoding="utf-8")) if p21_json.is_file() else {}
    families = p21_data.get("families", {})
    total_stat_tests = sum(int(f.get("total_tests", 0)) for f in families.values())
    stat_artifacts = p21_data.get("artifacts", {})
    missing_stat_files = [
        rel
        for rel in stat_artifacts.values()
        if not (Path(rel) if Path(rel).is_absolute() else (root / rel)).is_file()
    ]
    prereg_m4_ok = families.get("preregistered_primary_m4", {}).get("total_tests") == 32
    stats_ok = (
        total_stat_tests == 520
        and prereg_m4_ok
        and len(missing_stat_files) == 0
        and len(stat_artifacts) >= 8
    )
    checks["statistical_analysis"] = {
        "passed": stats_ok,
        "total_wilcoxon_tests": total_stat_tests,
        "preregistered_primary_m4_tests": families.get("preregistered_primary_m4", {}).get("total_tests"),
        "families_count": len(families),
        "missing_artifacts": missing_stat_files,
    }

    # 5b. Interim-report compliance artifacts (milestones, score dists, d(x,L_t)+outliers, timing, calibration)
    comp_json = tbl_dir / "interim_report_compliance_summary.json"
    comp_data = json.loads(comp_json.read_text(encoding="utf-8")) if comp_json.is_file() else {}
    comp_artifacts = comp_data.get("artifacts", {})
    missing_comp = [
        rel
        for rel in comp_artifacts.values()
        if not (Path(rel) if Path(rel).is_absolute() else (root / rel)).is_file()
    ]
    comp_ok = (
        comp_data.get("zero_test_leakage_verified") is True
        and comp_data.get("distance_and_outlier_summary", {}).get("total_runs_replayed") == 880
        and len(comp_artifacts) >= 6
        and len(missing_comp) == 0
    )
    checks["interim_report_compliance"] = {
        "passed": comp_ok,
        "runs_replayed": comp_data.get("distance_and_outlier_summary", {}).get("total_runs_replayed"),
        "missing_artifacts": missing_comp,
    }

    # 6. Visualization completeness (40 PNG+PDF academic figures = 20 stems)
    p22_json = fig_dir / "phase22_visualization_manifest.json"
    p22_data = json.loads(p22_json.read_text(encoding="utf-8")) if p22_json.is_file() else {}
    fig_entries = p22_data.get("figures", {})
    bad_figures: list[str] = []
    verified_fig_count = 0
    for stem, paths in fig_entries.items():
        for fmt, rel in paths.items():
            fp = Path(rel) if Path(rel).is_absolute() else (root / rel)
            if not fp.is_file() or fp.stat().st_size == 0:
                bad_figures.append(rel)
                continue
            header = fp.read_bytes()[:8]
            if fmt == "png" and not header.startswith(b"\x89PNG\r\n\x1a\n"):
                bad_figures.append(f"{rel} (bad PNG header)")
            elif fmt == "pdf" and not header.startswith(b"%PDF-"):
                bad_figures.append(f"{rel} (bad PDF header)")
            else:
                verified_fig_count += 1

    viz_ok = (
        p22_data.get("total_figure_stems") == 20
        and verified_fig_count == 40
        and len(bad_figures) == 0
    )
    checks["visualization_artifacts"] = {
        "passed": viz_ok,
        "verified_files": verified_fig_count,
        "expected_files": 40,
        "bad_or_missing": bad_figures,
    }

    all_passed = all(bool(v["passed"]) for v in checks.values())
    wall_time_s = time.perf_counter() - t0
    return {
        "all_passed": all_passed,
        "wall_time_s": wall_time_s,
        "checks": checks,
    }


def dispatch_mode(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the requested CLI mode and return its structured result payload."""
    from src.utils.config import ensure_project_directories
    from src.utils.logging_utils import close_logger_handlers, setup_logging_from_config

    cfg, cfg_path = resolve_config(args.mode, args.config)
    if args.log_level is not None:
        cfg = dict(cfg)
        cfg["logging"] = {**cfg.get("logging", {}), "level": args.log_level}

    ensure_project_directories(cfg, root=PROJECT_ROOT)
    logger = setup_logging_from_config(cfg, name=f"main.{args.mode}", root=PROJECT_ROOT)
    show_progress = not bool(args.no_progress)
    t0 = time.perf_counter()

    try:
        logger.info("Starting mode=%s using config=%s", args.mode, cfg_path)

        if args.mode == "eda":
            from src.analysis.eda import run_eda

            ds_tuple = tuple(args.datasets) if args.datasets else None
            out = run_eda(config=cfg, datasets_to_run=ds_tuple, root=PROJECT_ROOT)
            elapsed = time.perf_counter() - t0
            print(
                f"[EDA] Completed in {elapsed:.2f}s | datasets={list(out['summaries'].keys())}"
            )
            return {"mode": "eda", "wall_time_s": elapsed, "result": out}

        if args.mode == "smoke":
            from src.experiments.supervised_smoke_test import run_supervised_smoke_test

            out = run_supervised_smoke_test(
                config=cfg,
                datasets=args.datasets,
                models=args.models,
                output_dir=args.tables_dir,
                root=PROJECT_ROOT,
            )
            elapsed = time.perf_counter() - t0
            print(
                f"[SMOKE] Completed in {elapsed:.2f}s | runs={len(out['results_df'])} | "
                f"all_proba_valid={out['summary']['all_probabilities_valid']}"
            )
            return {"mode": "smoke", "wall_time_s": elapsed, "result": out}

        if args.mode == "prototype":
            from src.experiments.prototype import run_prototype_experiment

            out = run_prototype_experiment(
                config=cfg,
                output_dir=args.tables_dir,
                figure_dir=args.figures_dir,
                root=PROJECT_ROOT,
            )
            elapsed = time.perf_counter() - t0
            print(
                f"[PROTOTYPE] Completed in {elapsed:.2f}s | "
                f"reproducible={out['summary']['reproducibility_verified']}"
            )
            return {"mode": "prototype", "wall_time_s": elapsed, "result": out}

        if args.mode == "pilot":
            from src.experiments.pilot import run_phase14_pilot

            kwargs: dict[str, Any] = {
                "config": cfg,
                "run_cv": not bool(args.skip_cv),
                "run_hw_profile": not bool(args.skip_hw_profile),
                "output_dir": args.tables_dir,
                "root": PROJECT_ROOT,
            }
            if args.datasets:
                kwargs["datasets"] = tuple(args.datasets)
            if args.models:
                kwargs["models"] = tuple(args.models)
            out = run_phase14_pilot(**kwargs)
            elapsed = time.perf_counter() - t0
            print(
                f"[PILOT] Completed in {elapsed:.2f}s | "
                f"runs={out['summary']['pilot_runs_completed']} | "
                f"peak_rss={out['summary']['peak_rss_mb']:.1f} MiB"
            )
            return {"mode": "pilot", "wall_time_s": elapsed, "result": out}

        if args.mode == "full-supervised":
            from src.experiments.full_supervised import run_full_supervised_benchmark

            out = run_full_supervised_benchmark(
                config=cfg,
                datasets=args.datasets,
                models=args.models,
                seeds=args.seeds,
                output_dir=args.tables_dir,
                root=PROJECT_ROOT,
                force=bool(args.force),
                show_progress=show_progress,
            )
            elapsed = time.perf_counter() - t0
            s = out["summary"]
            print(
                f"[FULL-SUPERVISED] Completed in {elapsed:.2f}s | "
                f"total_runs={s['total_runs']} (exec={s['executed_runs']}, skip={s['skipped_runs']}) | "
                f"all_proba_valid={s['all_probabilities_valid']}"
            )
            return {"mode": "full-supervised", "wall_time_s": elapsed, "result": out}

        if args.mode == "benchmark":
            from src.experiments.main_benchmark import (
                MAIN_BENCHMARK_COMBOS,
                run_main_benchmark,
            )

            combos = _filter_combos(MAIN_BENCHMARK_COMBOS, args.datasets, args.models)
            out = run_main_benchmark(
                config=cfg,
                combos=combos,
                seeds=args.seeds,
                results_root=args.results_root,
                root=PROJECT_ROOT,
                force=bool(args.force),
                show_progress=show_progress,
            )
            elapsed = time.perf_counter() - t0
            s = out["summary"]
            print(
                f"[BENCHMARK] Completed in {elapsed:.2f}s | "
                f"runs={s['completed_runs']}/{s['total_expected_runs']} "
                f"(exec={s['executed_this_invocation']}, skip={s['skipped_this_invocation']}, "
                f"failed={s['failed_this_invocation']})"
            )
            return {"mode": "benchmark", "wall_time_s": elapsed, "result": out}

        if args.mode == "sensitivity":
            from src.experiments.main_benchmark import MAIN_BENCHMARK_COMBOS
            from src.experiments.sensitivity import run_sensitivity_analysis

            combos = _filter_combos(MAIN_BENCHMARK_COMBOS, args.datasets, args.models)
            out = run_sensitivity_analysis(
                config=cfg,
                combos=combos,
                seeds=args.seeds,
                results_root=args.results_root,
                root=PROJECT_ROOT,
                force=bool(args.force),
                show_progress=show_progress,
            )
            elapsed = time.perf_counter() - t0
            s = out["summary"]
            print(
                f"[SENSITIVITY] Completed in {elapsed:.2f}s | "
                f"runs={s['completed_runs']}/{s['total_expected_runs']} "
                f"(exec={s['executed_this_invocation']}, skip={s['skipped_this_invocation']}, "
                f"failed={s['failed_this_invocation']})"
            )
            return {"mode": "sensitivity", "wall_time_s": elapsed, "result": out}

        if args.mode == "ablation":
            from src.experiments.ablation import run_ablation_study
            from src.experiments.main_benchmark import MAIN_BENCHMARK_COMBOS

            combos = _filter_combos(MAIN_BENCHMARK_COMBOS, args.datasets, args.models)
            out = run_ablation_study(
                config=cfg,
                combos=combos,
                seeds=args.seeds,
                results_root=args.results_root,
                root=PROJECT_ROOT,
                force=bool(args.force),
                show_progress=show_progress,
            )
            elapsed = time.perf_counter() - t0
            s = out["summary"]
            print(
                f"[ABLATION] Completed in {elapsed:.2f}s | "
                f"runs={s['completed_runs']}/{s['total_expected_runs']} "
                f"(exec={s['executed_this_invocation']}, skip={s['skipped_this_invocation']}, "
                f"failed={s['failed_this_invocation']})"
            )
            return {"mode": "ablation", "wall_time_s": elapsed, "result": out}

        if args.mode == "analyze":
            if args.skip_stats and args.stats_only:
                raise ValueError("--skip-stats and --stats-only cannot be used together.")

            payload: dict[str, Any] = {}
            per_run_csv_path: Path | None = None

            if not args.stats_only:
                from src.analysis.result_processor import run_result_processing

                rp_out = run_result_processing(
                    config=cfg,
                    results_root=args.results_root,
                    root=PROJECT_ROOT,
                )
                payload["result_processing"] = rp_out
                if "artifact_paths" in rp_out and "per_run_metrics_csv" in rp_out["artifact_paths"]:
                    per_run_csv_path = Path(rp_out["artifact_paths"]["per_run_metrics_csv"])
                elif "artifacts" in rp_out.get("summary", {}):
                    per_run_csv_path = Path(
                        rp_out["summary"]["artifacts"]["per_run_metrics_csv"]
                    )
                s20 = rp_out["summary"]
                print(
                    f"[ANALYZE:Phase20] Completed in {s20['wall_time_s']:.2f}s | "
                    f"AL={s20['audit']['completed_unique_al_runs']}/{s20['audit']['expected_unique_al_runs']} | "
                    f"FS={s20['audit']['full_supervised_audit']['found_runs']}/"
                    f"{s20['audit']['full_supervised_audit']['expected_runs']} | "
                    f"all_complete={s20['audit']['all_complete']}"
                )
            elif args.tables_dir is not None:
                per_run_csv_path = Path(args.tables_dir) / "processed_per_run_metrics.csv"

            if not args.skip_stats:
                from src.analysis.statistical_analysis import run_statistical_analysis

                st_out = run_statistical_analysis(
                    config=cfg,
                    per_run_csv_path=per_run_csv_path,
                    stats_dir=args.stats_dir,
                )
                payload["statistical_analysis"] = st_out
                s21 = st_out["summary"]
                total_tests = sum(
                    int(f["total_tests"]) for f in s21["families"].values()
                )
                print(
                    f"[ANALYZE:Phase21] Completed in {s21['wall_time_s']:.2f}s | "
                    f"wilcoxon_tests={total_tests} across {len(s21['families'])} families"
                )

            if not args.stats_only and not getattr(args, "skip_compliance", False):
                from src.analysis.interim_compliance import run_interim_compliance_analysis

                comp_out = run_interim_compliance_analysis(
                    config=cfg,
                    results_root=args.results_root,
                    tables_dir=args.tables_dir,
                    root=PROJECT_ROOT,
                )
                payload["interim_compliance"] = comp_out
                sc = comp_out["summary"]
                print(
                    f"[ANALYZE:Compliance] Completed in {sc['wall_time_s']:.2f}s | "
                    f"runs_replayed={sc['distance_and_outlier_summary']['total_runs_replayed']}"
                )

            elapsed = time.perf_counter() - t0
            return {"mode": "analyze", "wall_time_s": elapsed, "result": payload}

        if args.mode == "visualize":
            from src.visualization.benchmark_plots import generate_all_figures

            out = generate_all_figures(
                config=cfg,
                tables_dir=args.tables_dir,
                figures_dir=args.figures_dir,
            )
            elapsed = time.perf_counter() - t0
            m = out["manifest"]
            print(
                f"[VISUALIZE] Completed in {m['wall_time_s']:.2f}s | "
                f"{m['total_figure_stems']} figure stems ({m['total_files_generated']} PNG+PDF files)"
            )
            return {"mode": "visualize", "wall_time_s": elapsed, "result": out}

        if args.mode == "verify":
            audit = run_verify_audit(
                config=cfg,
                root=PROJECT_ROOT,
                results_root=args.results_root,
                tables_dir=args.tables_dir,
                stats_dir=args.stats_dir,
                figures_dir=args.figures_dir,
            )
            print(
                f"[VERIFY] all_passed={audit['all_passed']} in {audit['wall_time_s']:.2f}s"
            )
            for check_name, check_data in audit["checks"].items():
                status = "PASS" if check_data["passed"] else "FAIL"
                print(f"  - {check_name}: {status}")
            return {"mode": "verify", "wall_time_s": audit["wall_time_s"], "result": audit}

        raise ValueError(f"Unsupported mode: {args.mode!r}")
    finally:
        close_logger_handlers(logger)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main entry function returning a POSIX exit code."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    outcome = dispatch_mode(args)
    if args.mode == "verify" and not outcome["result"]["all_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
