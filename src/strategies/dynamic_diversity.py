"""Dynamic Diversity ablation strategy (pure dynamic diversity, alpha = 0)."""

from __future__ import annotations

from src.strategies.dynamic_hybrid import DynamicHybridSampling
from src.strategies.registry import StrategyRegistry


class DynamicDiversitySampling(DynamicHybridSampling):
    """Ablation variant using dynamic minimum-distance updates without uncertainty.

    Mathematically identical to ``DynamicHybridSampling(alpha=0.0)``: iteratively
    picks the unlabeled point farthest from the labeled set plus already chosen
    batch points and updates remaining distances after every pick.
    """

    def __init__(
        self,
        seed: int = 42,
        distance_chunk_size: int = 512,
    ) -> None:
        super().__init__(
            alpha=0.0,
            seed=seed,
            distance_chunk_size=distance_chunk_size,
            name="dynamic_diversity",
        )


StrategyRegistry.register("dynamic_diversity", DynamicDiversitySampling, overwrite=True)
