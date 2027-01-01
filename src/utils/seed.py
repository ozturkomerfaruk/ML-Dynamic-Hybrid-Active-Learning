"""Deterministic random seed management across Python and NumPy."""

from __future__ import annotations

import hashlib
import os
import random
from dataclasses import dataclass

import numpy as np

MAX_UINT32 = 2**32


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"Seed must be a non-negative integer, got {seed!r}.")
    return seed


def set_seed(seed: int) -> int:
    """Set global seeds for ``PYTHONHASHSEED``, Python ``random``, and NumPy."""
    validated = _validate_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(validated)
    random.seed(validated)
    np.random.seed(validated % MAX_UINT32)
    return validated


def get_rng(seed: int | None = None) -> np.random.Generator:
    """Create a NumPy random ``Generator`` with an optional validated seed."""
    if seed is not None:
        _validate_seed(seed)
    return np.random.default_rng(seed)


def derive_seed(base_seed: int, *tags: str | int) -> int:
    """Derive a deterministic 32-bit child seed from ``base_seed`` and semantic tags."""
    validated = _validate_seed(base_seed)
    payload = "::".join([str(validated), *(str(tag) for tag in tags)]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


@dataclass(frozen=True)
class SeedManager:
    """Centralized helper for reproducible base and component-scoped seeds."""

    base_seed: int

    def __post_init__(self) -> None:
        _validate_seed(self.base_seed)

    def apply(self) -> int:
        """Apply ``base_seed`` to process-wide random generators."""
        return set_seed(self.base_seed)

    def spawn_seed(self, *tags: str | int) -> int:
        """Return a deterministic component-specific seed derived from ``base_seed``."""
        return derive_seed(self.base_seed, *tags)

    def spawn_rng(self, *tags: str | int) -> np.random.Generator:
        """Return a deterministic ``np.random.Generator`` scoped to ``tags``."""
        return get_rng(self.spawn_seed(*tags))
