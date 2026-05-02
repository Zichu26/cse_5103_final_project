"""
Soundness, completeness, and conflict metrics (Section 8.1, Def 7.3, Def 7.5).
"""

from __future__ import annotations
from .partial_example import PartialExample
from .hypothesis import Hypothesis
from .policy import Policy


def soundness(policy_output: PartialExample, world: PartialExample) -> bool:
    """
    Check if pi(rho) is sound against world (Section 8.1).
    Sound iff pi(rho) is consistent with world: every non-* value in pi(rho)
    matches the corresponding value in world.
    """
    return policy_output.is_consistent_with(world)


def completeness(policy_output: PartialExample) -> bool:
    """
    Check if pi(rho) is complete (Section 8.1).
    Complete iff pi(rho) in {0,1}^n (no missing values).
    """
    return policy_output.is_complete()


def completeness_rate(policy_output: PartialExample) -> float:
    """Fraction of attributes that are non-* in the output."""
    if len(policy_output) == 0:
        return 1.0
    observed = sum(1 for v in policy_output.values if v is not None)
    return observed / len(policy_output)


def consistency_conflict(h: Hypothesis, rho: PartialExample, t: int) -> bool:
    """
    Check if h(rho_{-t}) has a consistency conflict with rho (Def 7.3).
    Conflict iff: h does not abstain, rho_t != *, and h(rho_{-t}) != rho_t.
    """
    rho_minus_t = rho.omit(t)
    pred = h.predict(rho_minus_t)
    if pred is None:
        return False  # Abstained, no conflict
    if rho[t] is None:
        return False  # Target not observed, no conflict
    return int(pred) != int(rho[t])


def accuracy_conflict(h: Hypothesis, world: PartialExample, rho: PartialExample, t: int) -> bool:
    """
    Check if h(rho_{-t}) has an accuracy conflict with world (Def 7.5).
    Conflict iff: h does not abstain, and h(rho_{-t}) != world_t.
    """
    rho_minus_t = rho.omit(t)
    pred = h.predict(rho_minus_t)
    if pred is None:
        return False  # Abstained, no conflict
    return int(pred) != int(world[t])


def batch_soundness(policy: Policy, observations: list[PartialExample],
                     worlds: list[PartialExample]) -> float:
    """Compute soundness rate over a batch of observations."""
    assert len(observations) == len(worlds)
    if len(observations) == 0:
        return 1.0
    sound_count = sum(
        1 for rho, w in zip(observations, worlds)
        if soundness(policy.apply(rho), w)
    )
    return sound_count / len(observations)


def batch_completeness(policy: Policy, observations: list[PartialExample]) -> float:
    """Compute completeness rate over a batch of observations."""
    if len(observations) == 0:
        return 1.0
    complete_count = sum(
        1 for rho in observations
        if completeness(policy.apply(rho))
    )
    return complete_count / len(observations)


def batch_completeness_frac(policy: Policy, observations: list[PartialExample]) -> float:
    """Compute average fraction of attributes filled in over a batch."""
    if len(observations) == 0:
        return 1.0
    return sum(
        completeness_rate(policy.apply(rho))
        for rho in observations
    ) / len(observations)
