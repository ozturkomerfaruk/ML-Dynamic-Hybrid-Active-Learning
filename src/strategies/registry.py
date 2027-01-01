"""Extensible registry/factory for plug-and-play sampling strategies."""

from __future__ import annotations

from typing import Any

from src.strategies.base import BaseStrategy


class StrategyRegistry:
    """Central registry enabling strategy swapping without engine modifications."""

    _registry: dict[str, type[BaseStrategy]] = {}

    @classmethod
    def register(
        cls,
        name: str,
        strategy_cls: type[BaseStrategy],
        overwrite: bool = False,
    ) -> None:
        """Register a ``BaseStrategy`` subclass under a canonical lowercase name."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Strategy name must be a non-empty string.")
        if not isinstance(strategy_cls, type) or not issubclass(strategy_cls, BaseStrategy):
            raise TypeError(
                f"strategy_cls must be a subclass of BaseStrategy, got {strategy_cls!r}."
            )
        normalized = name.strip().lower()
        if not overwrite and normalized in cls._registry:
            raise ValueError(f"Strategy '{normalized}' is already registered.")
        cls._registry[normalized] = strategy_cls

    @classmethod
    def unregister(cls, name: str) -> None:
        """Remove a registered strategy name if present."""
        cls._registry.pop(name.strip().lower(), None)

    @classmethod
    def available_strategies(cls) -> tuple[str, ...]:
        """Return sorted names of all currently registered strategies."""
        return tuple(sorted(cls._registry.keys()))

    @classmethod
    def create(
        cls,
        name: str,
        seed: int = 42,
        **kwargs: Any,
    ) -> BaseStrategy:
        """Instantiate a registered strategy by name with ``seed`` and kwargs."""
        normalized = name.strip().lower()
        if normalized not in cls._registry:
            raise ValueError(
                f"Unsupported strategy {name!r}. Registered strategies: {cls.available_strategies()}."
            )
        strategy_cls = cls._registry[normalized]
        return strategy_cls(seed=seed, **kwargs)
