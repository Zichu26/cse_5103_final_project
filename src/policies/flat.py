"""
Flat (single-layer) policy learner.

Trains one hypothesis per attribute on the original partial observations,
assembles a single-layer policy. This is the fair flat baseline.
"""

from __future__ import annotations
from src.core.partial_example import PartialExample
from src.core.policy import Layer, Policy
from src.hypotheses.base import BaseLearner


class FlatLearner:
    """
    Flat policy learner: train one hypothesis per attribute,
    assemble into a single-layer policy.
    """

    def __init__(self, base_learner: BaseLearner):
        self.base_learner = base_learner

    @property
    def name(self) -> str:
        return f"Flat({self.base_learner.name})"

    def fit(self, observations: list[PartialExample]) -> Policy:
        """
        Train a flat (depth-1) policy.

        For each attribute t, train a hypothesis h_t to predict t from
        the other attributes, using the original partial observations.
        """
        if len(observations) == 0:
            return Policy([])

        n = len(observations[0])
        hypotheses = []

        for t in range(n):
            h = self.base_learner.fit(observations, t)
            hypotheses.append(h)

        return Policy([Layer(hypotheses)])
