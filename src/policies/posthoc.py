"""
Post-hoc chain learner (the WRONG way to chain — Theorem 8.5).

Trains each hypothesis on the ORIGINAL partial examples (just like flat),
then stacks d copies into a multi-layer policy. This is expected to
exhibit soundness loss because hypotheses in later layers face
out-of-distribution inputs (predictions from earlier layers that
they weren't trained on).
"""

from __future__ import annotations
from src.core.partial_example import PartialExample
from src.core.policy import Layer, Policy
from src.hypotheses.base import BaseLearner


class PostHocChainLearner:
    """
    Post-hoc chain learner: train on original data, then stack layers.
    This demonstrates the Theorem 8.5 failure mode.
    """

    def __init__(self, base_learner: BaseLearner, depth: int = 2):
        self.base_learner = base_learner
        self.depth = depth

    @property
    def name(self) -> str:
        return f"PostHoc(d={self.depth},{self.base_learner.name})"

    def fit(self, observations: list[PartialExample]) -> Policy:
        """
        Train hypotheses on original data, replicate into d layers.
        All layers use the same hypotheses trained on the original observations.
        """
        if len(observations) == 0:
            return Policy([])

        n = len(observations[0])
        hypotheses = []

        for t in range(n):
            h = self.base_learner.fit(observations, t)
            hypotheses.append(h)

        # Stack the same hypotheses into d layers
        layers = [Layer(hypotheses) for _ in range(self.depth)]
        return Policy(layers)
