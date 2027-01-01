"""Sampling strategy base interface and extensible registry."""

from src.strategies.base import BaseStrategy, select_top_k_with_tie_break
from src.strategies.registry import StrategyRegistry

__all__ = [
    "BaseStrategy",
    "StrategyRegistry",
    "select_top_k_with_tie_break",
]
