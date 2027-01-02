"""Phase 23 tests: unified main.py CLI dispatch, subprocess execution, and final integrity audit."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import main as cli_main


def test_parser_accepts_all_canonical_phase23_modes() -> None:
    parser = cli_main.build_arg_parser()
    for mode in (
        "pilot",
        "benchmark",
        "full-supervised",
        "sensitivity",
        "ablation",
        "analyze",
        "visualize",
        "eda",
        "smoke",
        "prototype",
        "verify",
    ):
        ns = parser.parse_args(["--mode", mode])
        assert ns.mode == mode

    with pytest.raises(SystemExit):
        parser.parse_args(["--mode", "invalid-mode"])


def test_cli_dispatch_wires_all_canonical_modes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify every Phase 23 CLI mode invokes its underlying module cleanly with forwarded flags."""
    calls: list[tuple[str, dict[str, Any]]] = []

    def _fake_pilot(**kwargs: Any) -> dict[str, Any]:
        calls.append(("pilot", kwargs))
        return {"summary": {"pilot_runs_completed": 1, "peak_rss_mb": 100.0}}

    def _fake_fs(**kwargs: Any) -> dict[str, Any]:
        calls.append(("full-supervised", kwargs))
        return {
            "summary": {
                "total_runs": 80,
                "executed_runs": 0,
                "skipped_runs": 80,
                "all_probabilities_valid": True,
            }
        }

    def _fake_bench(**kwargs: Any) -> dict[str, Any]:
        calls.append(("benchmark", kwargs))
        return {
            "summary": {
                "completed_runs": 560,
                "total_expected_runs": 560,
                "executed_this_invocation": 0,
                "skipped_this_invocation": 560,
                "failed_this_invocation": 0,
            }
        }

    def _fake_sens(**kwargs: Any) -> dict[str, Any]:
        calls.append(("sensitivity", kwargs))
        return {
            "summary": {
                "completed_runs": 400,
                "total_expected_runs": 400,
                "executed_this_invocation": 0,
                "skipped_this_invocation": 400,
                "failed_this_invocation": 0,
            }
        }

    def _fake_abl(**kwargs: Any) -> dict[str, Any]:
        calls.append(("ablation", kwargs))
        return {
            "summary": {
                "completed_runs": 320,
                "total_expected_runs": 320,
                "executed_this_invocation": 0,
                "skipped_this_invocation": 320,
                "failed_this_invocation": 0,
            }
        }

    def _fake_rp(**kwargs: Any) -> dict[str, Any]:
        calls.append(("result_processing", kwargs))
        return {
            "summary": {
                "wall_time_s": 0.1,
                "audit": {
                    "completed_unique_al_runs": 880,
                    "expected_unique_al_runs": 880,
                    "full_supervised_audit": {"found_runs": 80, "expected_runs": 80},
                    "all_complete": True,
                },
                "artifacts": {
                    "per_run_metrics_csv": str(tmp_path / "processed_per_run_metrics.csv")
                },
            }
        }

    def _fake_stats(**kwargs: Any) -> dict[str, Any]:
        calls.append(("statistical_analysis", kwargs))
        return {
            "summary": {
                "wall_time_s": 0.1,
                "families": {"f1": {"total_tests": 520}},
            }
        }

    def _fake_comp(**kwargs: Any) -> dict[str, Any]:
        calls.append(("interim_compliance", kwargs))
        return {
            "summary": {
                "wall_time_s": 0.1,
                "distance_and_outlier_summary": {"total_runs_replayed": 880},
            }
        }

    def _fake_viz(**kwargs: Any) -> dict[str, Any]:
        calls.append(("visualize", kwargs))
        return {
            "manifest": {
                "wall_time_s": 0.1,
                "total_figure_stems": 20,
                "total_files_generated": 40,
            }
        }

    import src.analysis.interim_compliance as comp_mod
    import src.analysis.result_processor as rp_mod
    import src.analysis.statistical_analysis as st_mod
    import src.experiments.ablation as abl_mod
    import src.experiments.full_supervised as fs_mod
    import src.experiments.main_benchmark as mb_mod
    import src.experiments.pilot as pilot_mod
    import src.experiments.sensitivity as sens_mod
    import src.visualization.benchmark_plots as viz_mod

    monkeypatch.setattr(pilot_mod, "run_phase14_pilot", _fake_pilot)
    monkeypatch.setattr(fs_mod, "run_full_supervised_benchmark", _fake_fs)
    monkeypatch.setattr(mb_mod, "run_main_benchmark", _fake_bench)
    monkeypatch.setattr(sens_mod, "run_sensitivity_analysis", _fake_sens)
    monkeypatch.setattr(abl_mod, "run_ablation_study", _fake_abl)
    monkeypatch.setattr(rp_mod, "run_result_processing", _fake_rp)
    monkeypatch.setattr(st_mod, "run_statistical_analysis", _fake_stats)
    monkeypatch.setattr(comp_mod, "run_interim_compliance_analysis", _fake_comp)
    monkeypatch.setattr(viz_mod, "generate_all_figures", _fake_viz)

    assert cli_main.main(["--mode", "pilot", "--skip-cv", "--skip-hw-profile"]) == 0
    assert cli_main.main(["--mode", "full-supervised", "--no-progress"]) == 0
    assert cli_main.main(["--mode", "benchmark", "--no-progress", "--datasets", "digits"]) == 0
    assert cli_main.main(["--mode", "sensitivity", "--no-progress", "--models", "svm"]) == 0
    assert cli_main.main(["--mode", "ablation", "--no-progress", "--seeds", "42"]) == 0
    assert cli_main.main(["--mode", "analyze", "--stats-dir", str(tmp_path / "stats")]) == 0
    assert cli_main.main(["--mode", "visualize", "--figures-dir", str(tmp_path / "figs")]) == 0

    invoked = [name for name, _ in calls]
    assert invoked == [
        "pilot",
        "full-supervised",
        "benchmark",
        "sensitivity",
        "ablation",
        "result_processing",
        "statistical_analysis",
        "interim_compliance",
        "visualize",
    ]
    # Verify filter forwarding
    bench_kwargs = dict(calls)["benchmark"]
    assert all(ds == "digits" for ds, _ in bench_kwargs["combos"])
    sens_kwargs = dict(calls)["sensitivity"]
    assert all(mdl == "svm" for _, mdl in sens_kwargs["combos"])
    abl_kwargs = dict(calls)["ablation"]
    assert abl_kwargs["seeds"] == [42]


def test_cli_analyze_rejects_conflicting_flags() -> None:
    with pytest.raises(ValueError, match="cannot be used together"):
        cli_main.main(["--mode", "analyze", "--skip-stats", "--stats-only"])


def test_main_py_help_and_verify_subprocess() -> None:
    """Run main.py in a real subprocess with -W error to validate CLI & final project integrity."""
    help_proc = subprocess.run(
        [sys.executable, "-W", "error", "main.py", "--help"],
        cwd=cli_main.PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    for mode in cli_main.CANONICAL_MODES:
        assert mode in help_proc.stdout

    verify_proc = subprocess.run(
        [sys.executable, "-W", "error", "main.py", "--mode", "verify"],
        cwd=cli_main.PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_proc.returncode == 0, f"STDOUT:\n{verify_proc.stdout}\nSTDERR:\n{verify_proc.stderr}"
    assert "[VERIFY] all_passed=True" in verify_proc.stdout
    for check_name in (
        "environment: PASS",
        "frozen_config_parity: PASS",
        "zero_data_leakage: PASS",
        "experiment_completeness: PASS",
        "statistical_analysis: PASS",
        "interim_report_compliance: PASS",
        "visualization_artifacts: PASS",
    ):
        assert check_name in verify_proc.stdout


def test_cli_analyze_stats_only_and_visualize_into_tmp_dir(tmp_path: Path) -> None:
    """End-to-end live CLI execution of stats-only analyze and visualize into isolated temp dirs."""
    stats_out = tmp_path / "stats"
    figs_out = tmp_path / "figures"

    rc_stats = cli_main.main(
        [
            "--mode",
            "analyze",
            "--stats-only",
            "--stats-dir",
            str(stats_out),
        ]
    )
    assert rc_stats == 0
    assert (stats_out / "phase21_statistical_summary.json").is_file()
    assert (stats_out / "wilcoxon_main_all_pairs.csv").is_file()

    rc_viz = cli_main.main(
        [
            "--mode",
            "visualize",
            "--figures-dir",
            str(figs_out),
        ]
    )
    assert rc_viz == 0
    assert (figs_out / "phase22_visualization_manifest.json").is_file()
    assert len(list(figs_out.rglob("*.png"))) == 20
    assert len(list(figs_out.rglob("*.pdf"))) == 20
