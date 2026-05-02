"""
SLAP: Simultaneous Learning and Prediction (Algorithm 13).

Interleaves learning and prediction to build a chained policy layer by layer.
At each layer k:
  1. Train hypotheses on the current partial observations S_{k-1}
  2. Apply the learned layer to advance partial observations: S_k
  3. Subsample S_k according to the shrinking budget

This avoids the out-of-distribution problem that causes Theorem 8.5's
soundness loss in post-hoc chaining.

Key detail: when applying h^(k) between layers, we MUST respect the
observed-value-wins rule, otherwise we break soundness.
"""

from __future__ import annotations
import math
import numpy as np
from src.core.partial_example import PartialExample
from src.core.policy import Layer, Policy
from src.hypotheses.base import BaseLearner


class SLAPLearner:
    """
    Algorithm 13: Simultaneous Learning and Prediction.

    Builds a depth-d policy by interleaving learning and prediction.
    """

    def __init__(
        self,
        base_learner: BaseLearner,
        depth: int = 2,
        eta_bound: float = 0.5,
        delta: float = 0.05,
        subsample: bool = True,
    ):
        """
        Args:
            base_learner: the base hypothesis learner (Algorithm L in the text)
            depth: number of layers d
            eta_bound: lower bound on the revelation rate eta
            delta: confidence parameter
            subsample: whether to apply the shrinking sample budget from Thm 8.6.
                       Set False to keep all samples (more practical).
        """
        self.base_learner = base_learner
        self.depth = depth
        self.eta_bound = eta_bound
        self.delta = delta
        self.subsample = subsample

    @property
    def name(self) -> str:
        return f"SLAP(d={self.depth},{self.base_learner.name})"

    def fit(
        self,
        observations: list[PartialExample],
        rng: np.random.Generator | None = None,
    ) -> Policy:
        """
        Algorithm 13: build a depth-d policy by interleaving learning and prediction.

        Args:
            observations: initial partial observations S_0
            rng: random number generator for subsampling

        Returns:
            A Policy of depth d.
        """
        if rng is None:
            rng = np.random.default_rng()

        if len(observations) == 0:
            return Policy([])

        n = len(observations[0])
        layers = []
        current_obs = list(observations)  # S_0

        for k in range(self.depth):
            # Step 1: Learn on current partial observations S_{k-1}
            hypotheses = []
            for t in range(n):
                h = self.base_learner.fit(current_obs, t)
                hypotheses.append(h)

            layer = Layer(hypotheses)
            layers.append(layer)

            # Step 2: Apply layer to advance partial observations
            # rho -> rho' with observed-value-wins rule
            new_obs = []
            for rho in current_obs:
                rho_prime = layer.apply(rho)
                new_obs.append(rho_prime)

            # Step 3: Subsample according to shrinking budget
            if self.subsample and k < self.depth - 1:
                m_k = self._compute_budget(len(new_obs), k + 1)
                if m_k < len(new_obs):
                    indices = rng.choice(len(new_obs), size=m_k, replace=False)
                    new_obs = [new_obs[i] for i in indices]

            current_obs = new_obs

        return Policy(layers)

    def _compute_budget(self, m_prev: int, layer_k: int) -> int:
        """
        Compute the sample budget for layer k (Algorithm 13).

        m_k = m_{k-1} * eta * delta' / (kappa + log2(1/delta'))

        We use a simplified version that preserves the spirit of Theorem 8.6
        while being practical.
        """
        delta_prime = self.delta / (2 * self.depth)
        kappa = 1.0  # Simplified complexity parameter

        if delta_prime <= 0:
            return m_prev

        log_term = kappa + math.log2(1.0 / delta_prime)
        if log_term <= 0:
            return m_prev

        ratio = self.eta_bound * delta_prime / log_term
        m_k = max(1, int(m_prev * ratio))
        return m_k
