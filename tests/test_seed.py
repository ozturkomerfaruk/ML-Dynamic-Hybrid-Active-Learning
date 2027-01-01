"""Unit tests for deterministic random seed management."""

from __future__ import annotations

import os
import random

import numpy as np
import pytest

from src.utils.seed import SeedManager, derive_seed, get_rng, set_seed


def test_set_seed_reproduces_python_and_numpy_sequences() -> None:
    set_seed(42)
    assert os.environ["PYTHONHASHSEED"] == "42"
    py_first = [random.random() for _ in range(5)]
    np_first = np.random.rand(5)

    set_seed(42)
    py_second = [random.random() for _ in range(5)]
    np_second = np.random.rand(5)

    assert py_first == py_second
    assert np.array_equal(np_first, np_second)


def test_get_rng_and_seed_manager_are_deterministic_and_isolated() -> None:
    rng_a = get_rng(123)
    rng_b = get_rng(123)
    assert np.array_equal(rng_a.random(10), rng_b.random(10))

    manager_1 = SeedManager(base_seed=42)
    manager_2 = SeedManager(base_seed=42)

    assert manager_1.spawn_seed("digits", "random") == manager_2.spawn_seed(
        "digits", "random"
    )
    assert manager_1.spawn_seed("digits", "random") != manager_1.spawn_seed(
        "digits", "entropy"
    )
    assert np.array_equal(
        manager_1.spawn_rng("qbc", 0).integers(0, 1000, size=8),
        manager_2.spawn_rng("qbc", 0).integers(0, 1000, size=8),
    )


def test_derive_seed_bounds_and_validation() -> None:
    child = derive_seed(42, "har", "svm", 3)
    assert isinstance(child, int)
    assert 0 <= child < 2**32

    for bad_seed in (-1, True, 3.14, "42"):
        with pytest.raises(ValueError):
            set_seed(bad_seed)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            SeedManager(base_seed=bad_seed)  # type: ignore[arg-type]
