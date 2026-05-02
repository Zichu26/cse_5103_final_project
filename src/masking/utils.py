"""
Masking utility functions.

Includes empirical concealment estimation (Def 7.7).
"""

from __future__ import annotations
import numpy as np
from src.core.partial_example import PartialExample
from src.core.hypothesis import Hypothesis


def estimate_concealment(
    hypothesis: Hypothesis,
    worlds: list[PartialExample],
    observations: list[PartialExample],
    target_idx: int,
) -> float:
    """
    Estimate the concealment parameter eta (Def 7.7).

    eta = min over (h, world) of P[rho_t != * | h(rho_{-t}) has accuracy conflict with world]

    We estimate this empirically:
      eta_hat = (# obs where target observed AND accuracy conflict) /
                (# obs where accuracy conflict)

    Returns the estimated eta (lower bound on revelation probability given conflict).
    A higher eta means less concealment (easier to learn).
    """
    n_conflict = 0
    n_conflict_and_observed = 0

    for world, obs in zip(worlds, observations):
        rho_minus_t = obs.omit(target_idx)
        pred = hypothesis.predict(rho_minus_t)

        if pred is None:
            continue  # No conflict if abstaining

        # Check accuracy conflict: pred != world_t
        if int(pred) != int(world[target_idx]):
            n_conflict += 1
            if obs[target_idx] is not None:
                n_conflict_and_observed += 1

    if n_conflict == 0:
        return 1.0  # No conflicts → concealment is 0

    return n_conflict_and_observed / n_conflict


def empirical_concealment_bound(
    worlds: list[PartialExample],
    observations: list[PartialExample],
    target_idx: int,
) -> float:
    """
    Simple empirical lower bound on eta: just measure how often the target
    attribute is observed across all observations.

    This is a loose but safe lower bound useful when we don't have a specific
    hypothesis to test against.
    """
    if len(observations) == 0:
        return 0.0
    observed = sum(1 for obs in observations if obs[target_idx] is not None)
    return observed / len(observations)
