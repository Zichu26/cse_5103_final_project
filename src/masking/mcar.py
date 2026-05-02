"""
MCAR (Missing Completely At Random) masking process (Ex. 7.5).

Each attribute is independently revealed with probability mu
and hidden with probability 1-mu, independent of the world.
"""

from __future__ import annotations
import numpy as np
from src.core.masking import MaskingFunction, MaskingProcess
from src.core.partial_example import PartialExample


class MCARMaskingFunction(MaskingFunction):
    """A specific MCAR realization with a fixed mask pattern."""

    def __init__(self, mask: np.ndarray):
        """mask[i] = True means attribute i is revealed."""
        self.mask = mask

    def apply(self, world: PartialExample) -> PartialExample:
        result = world.copy()
        for i in range(len(world)):
            if not self.mask[i]:
                result[i] = None
        return result


class MCARProcess(MaskingProcess):
    """
    MCAR masking process (Ex. 7.5).

    Each attribute independently revealed with probability mu.
    This is 0-concealing (the missingness pattern is independent of values).
    """

    def __init__(self, mu: float = 0.5):
        """
        Args:
            mu: probability each attribute is observed (0 < mu <= 1).
        """
        assert 0 < mu <= 1.0
        self.mu = mu

    def sample_masking_function(self, rng: np.random.Generator) -> MaskingFunction:
        # For each attribute, independently decide to reveal or hide
        # We don't know n yet, so we return a callable that generates on the fly
        return _MCARLazyMaskingFunction(self.mu, rng)


class _MCARLazyMaskingFunction(MaskingFunction):
    """MCAR masking function that generates the mask on first call."""

    def __init__(self, mu: float, rng: np.random.Generator):
        self.mu = mu
        self.rng = rng

    def apply(self, world: PartialExample) -> PartialExample:
        n = len(world)
        mask = self.rng.random(n) < self.mu
        result = world.copy()
        for i in range(n):
            if not mask[i]:
                result[i] = None
        return result
