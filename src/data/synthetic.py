"""
Synthetic data generators.

1. Theorem 8.4 adversarial construction (for Phase 1 validation)
2. General synthetic binary worlds with controlled structure
"""

from __future__ import annotations
import numpy as np
from src.core.partial_example import PartialExample


def generate_thm84_data(
    n_extra: int = 0,
    n_samples: int = 100,
    rng: np.random.Generator | None = None,
) -> tuple[list[PartialExample], list[PartialExample], list[PartialExample]]:
    """
    Generate data from the Theorem 8.4 construction.

    The construction:
    - Worlds have n = 3 + n_extra attributes
    - First 3 attributes are all equal: either (0,0,0) or (1,1,1)
    - Extra attributes are shared (all 0 for simplicity)
    - Masking: randomly reveal x1 or x2, always hide x3

    Returns:
        worlds: ground truth worlds
        observations: partial observations (training data)
        test_obs: separate test observations
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n = 3 + n_extra
    extra = [0] * n_extra

    worlds = []
    observations = []

    for _ in range(n_samples):
        # Randomly choose world: (0,0,0) or (1,1,1)
        bit = rng.integers(0, 2)
        w = PartialExample([bit, bit, bit] + extra)
        worlds.append(w)

        # Randomly choose masking: reveal x1 or x2, always hide x3
        if rng.random() < 0.5:
            # Reveal x1, hide x2 and x3
            obs = PartialExample([bit, None, None] + extra)
        else:
            # Reveal x2, hide x1 and x3
            obs = PartialExample([None, bit, None] + extra)
        observations.append(obs)

    # Generate test set the same way
    test_worlds = []
    test_obs = []
    for _ in range(n_samples):
        bit = rng.integers(0, 2)
        w = PartialExample([bit, bit, bit] + extra)
        test_worlds.append(w)
        if rng.random() < 0.5:
            obs = PartialExample([bit, None, None] + extra)
        else:
            obs = PartialExample([None, bit, None] + extra)
        test_obs.append(obs)

    return worlds, observations, test_obs


def generate_synthetic_worlds(
    n: int = 10,
    n_samples: int = 500,
    concept: str = "conjunction",
    rng: np.random.Generator | None = None,
) -> tuple[list[PartialExample], np.ndarray]:
    """
    Generate synthetic complete worlds with a known target concept.

    Args:
        n: number of attributes
        n_samples: number of worlds to generate
        concept: type of concept ("conjunction", "disjunction", "halfspace", "xor")
        rng: random number generator

    Returns:
        worlds: list of complete PartialExample objects
        labels: not used (labels are embedded in the worlds)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    worlds = []
    for _ in range(n_samples):
        bits = rng.integers(0, 2, size=n).tolist()
        worlds.append(PartialExample(bits))

    return worlds, np.array([w.to_binary_array() for w in worlds])


def generate_correlated_worlds(
    n: int = 10,
    n_samples: int = 500,
    correlation_strength: float = 0.8,
    rng: np.random.Generator | None = None,
) -> list[PartialExample]:
    """
    Generate worlds where attributes are correlated, making chaining
    potentially beneficial.

    Attributes are generated in groups where each group shares a latent
    variable, creating inter-attribute dependencies that chaining can exploit.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    worlds = []
    group_size = max(2, n // 3)

    for _ in range(n_samples):
        bits = []
        for g in range(0, n, group_size):
            # Latent variable for this group
            latent = rng.random() < 0.5
            end = min(g + group_size, n)
            for _ in range(end - g):
                if rng.random() < correlation_strength:
                    bits.append(int(latent))
                else:
                    bits.append(int(not latent))
        worlds.append(PartialExample(bits[:n]))

    return worlds
