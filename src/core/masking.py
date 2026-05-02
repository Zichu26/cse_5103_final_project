"""
Masking functions and masking processes (Def 7.1, Def 7.2).
"""

from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
from .partial_example import PartialExample


class MaskingFunction(ABC):
    """
    A masking function mu: {0,1}^n -> {0,1,*}^n such that mu(x) is
    consistent with x (Def 7.1).
    """

    @abstractmethod
    def apply(self, world: PartialExample) -> PartialExample:
        """Apply masking function to a complete world."""
        ...

    def __call__(self, world: PartialExample) -> PartialExample:
        result = self.apply(world)
        assert result.is_consistent_with(world), "Masking function violated consistency"
        return result


class MaskingProcess(ABC):
    """
    A masking-process-valued random variable (Def 7.2).
    Distribution over masking functions, independent of the world distribution.
    """

    @abstractmethod
    def sample_masking_function(self, rng: np.random.Generator) -> MaskingFunction:
        """Draw a masking function from the distribution."""
        ...

    def apply(self, world: PartialExample, rng: np.random.Generator) -> PartialExample:
        """Draw a masking function and apply it to a world."""
        mf = self.sample_masking_function(rng)
        return mf(world)

    def generate_observations(
        self,
        worlds: list[PartialExample],
        rng: np.random.Generator,
    ) -> list[PartialExample]:
        """Generate partial observations for a list of worlds."""
        return [self.apply(w, rng) for w in worlds]
