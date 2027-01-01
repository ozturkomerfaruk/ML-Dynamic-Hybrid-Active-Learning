"""Runtime environment and dependency verification utilities."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
from typing import Any

# Display name -> (import module name, distribution name)
REQUIRED_PACKAGES: dict[str, tuple[str, str]] = {
    "NumPy": ("numpy", "numpy"),
    "Pandas": ("pandas", "pandas"),
    "Scikit-learn": ("sklearn", "scikit-learn"),
    "XGBoost": ("xgboost", "xgboost"),
    "SciPy": ("scipy", "scipy"),
    "Matplotlib": ("matplotlib", "matplotlib"),
    "Seaborn": ("seaborn", "seaborn"),
    "Pytest": ("pytest", "pytest"),
    "PyYAML": ("yaml", "PyYAML"),
    "Tqdm": ("tqdm", "tqdm"),
}


def check_environment(verbose: bool = True) -> dict[str, Any]:
    """Verify Python runtime, all required libraries, and minimal numeric sanity."""
    packages: dict[str, str] = {}
    for label, (module_name, dist_name) in REQUIRED_PACKAGES.items():
        importlib.import_module(module_name)
        packages[label] = importlib.metadata.version(dist_name)

    import numpy as np
    from xgboost import XGBClassifier

    rng = np.random.default_rng(42)
    matrix = rng.random((4, 4))
    matrix_sum = float((matrix @ matrix.T).sum())

    # Validate XGBoost native runtime (libomp / CPU backend) on a tiny synthetic check
    X_tiny = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    y_tiny = np.array([0, 1, 0, 1])
    clf = XGBClassifier(
        n_estimators=2,
        max_depth=1,
        learning_rate=0.5,
        tree_method="hist",
        device="cpu",
        n_jobs=1,
        random_state=42,
        eval_metric="logloss",
    )
    clf.fit(X_tiny, y_tiny)
    xgb_proba_shape = tuple(clf.predict_proba(X_tiny).shape)

    info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "packages": packages,
        "numpy_smoke_sum": matrix_sum,
        "xgboost_smoke_proba_shape": xgb_proba_shape,
    }

    if verbose:
        print(f"Python:   {info['python_version']} ({info['machine']})")
        print(f"CPU:      {info['cpu_count']} logical cores")
        for label, version in packages.items():
            print(f"  - {label:<14} {version}")
        print(f"NumPy smoke sum:         {matrix_sum:.4f}")
        print(f"XGBoost smoke proba:     {xgb_proba_shape}")

    return info


if __name__ == "__main__":
    check_environment(verbose=True)
