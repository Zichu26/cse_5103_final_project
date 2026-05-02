"""
Policy: a collection of layers applied sequentially (Section 8.1).

Each layer is a list of n hypotheses (or NullHypothesis for "no predictor").
The policy applies layers sequentially with the observed-value-wins rule:
any attribute with a {0,1} value in rho keeps that value through every layer.
"""

from __future__ import annotations
from .partial_example import PartialExample
from .hypothesis import Hypothesis, NullHypothesis


class Layer:
    """
    A layer h_vec = <h_1, ..., h_n> of n hypotheses.
    h_i predicts the value of attribute i from the other attributes.
    Use NullHypothesis (or None) for attributes without a predictor.
    """

    def __init__(self, hypotheses: list[Hypothesis | None]):
        self.hypotheses = []
        for h in hypotheses:
            if h is None:
                self.hypotheses.append(NullHypothesis())
            else:
                self.hypotheses.append(h)
        self.n = len(self.hypotheses)

    def apply(self, rho: PartialExample) -> PartialExample:
        """
        Apply this layer to a partial observation, producing rho'.

        For each attribute i:
          - If rho_i in {0,1}: rho'_i = rho_i (observed value wins)
          - If rho_i = *: rho'_i = h_i(rho_{-i}) which may be 0, 1, or * (abstain)
        """
        rho_prime = rho.copy()
        for i in range(self.n):
            if rho[i] is not None:
                # Observed value wins
                continue
            # Attribute is missing: try to predict
            rho_minus_i = rho.omit(i)  # Already missing at i, but omit ensures it
            pred = self.hypotheses[i].predict(rho_minus_i)
            if pred is not None:
                rho_prime[i] = pred
        return rho_prime


class Policy:
    """
    A policy pi = <h_vec^(1), ..., h_vec^(d)> of depth d.

    Applied sequentially: rho -> rho^(1) -> ... -> rho^(d) = pi(rho).
    Observed-value-wins rule is maintained across all layers:
    once an attribute gets a {0,1} value (observed or predicted), it keeps it.
    """

    def __init__(self, layers: list[Layer] | None = None):
        self.layers = layers or []

    @property
    def depth(self) -> int:
        return len(self.layers)

    def add_layer(self, layer: Layer):
        self.layers.append(layer)

    def apply(self, rho: PartialExample) -> PartialExample:
        """Apply the full policy: rho^(0) -> rho^(1) -> ... -> rho^(d)."""
        current = rho.copy()
        for layer in self.layers:
            current = layer.apply(current)
        return current

    def apply_with_trace(self, rho: PartialExample) -> list[PartialExample]:
        """Apply the policy and return all intermediate states."""
        trace = [rho.copy()]
        current = rho.copy()
        for layer in self.layers:
            current = layer.apply(current)
            trace.append(current.copy())
        return trace
