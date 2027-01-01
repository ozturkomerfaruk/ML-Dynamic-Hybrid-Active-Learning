"""Unit tests verifying Python runtime, installed dependencies, and project directories."""

from __future__ import annotations

from pathlib import Path

from src.utils.config import DEFAULT_CONFIG_PATH, load_config
from src.utils.environment import REQUIRED_PACKAGES, check_environment


def test_environment_and_required_dependencies() -> None:
    info = check_environment(verbose=False)

    assert info["python_version"].startswith("3.12.")
    assert set(info["packages"].keys()) == set(REQUIRED_PACKAGES.keys())
    assert info["numpy_smoke_sum"] > 0.0
    assert info["xgboost_smoke_proba_shape"] == (4, 2)


def test_project_skeleton_directories_exist() -> None:
    config = load_config(DEFAULT_CONFIG_PATH)
    for rel_path in config["paths"].values():
        assert Path(rel_path).is_dir(), f"Missing directory: {rel_path}"

    expected_packages = [
        "src/utils",
        "src/datasets",
        "src/preprocessing",
        "src/models",
        "src/evaluation",
        "src/active_learning",
        "src/strategies",
        "src/experiments",
        "src/analysis",
        "src/visualization",
    ]
    for pkg in expected_packages:
        assert (Path(pkg) / "__init__.py").is_file(), f"Missing package init: {pkg}"
