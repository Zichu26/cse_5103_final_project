"""
Hypothesis interface (Def 7.3).

A hypothesis h predicts attribute t from the remaining attributes.
When lifted to partial observations, h abstains (returns None/*) if
different consistent worlds yield different predictions.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
from itertools import product
from .partial_example import PartialExample


class Hypothesis(ABC):
    """
    Interface for a hypothesis that predicts attribute t.

    predict_full(x_minus_t) -> {0, 1}: prediction on a complete world (minus target).
    predict(rho_minus_t) -> {0, 1, *}: lifted prediction on a partial observation.

    The default lift uses enumeration over all consistent extensions (Def 7.3).
    Subclasses may override predict() with an efficient implementation.
    """

    @abstractmethod
    def predict_full(self, x_minus_t: np.ndarray) -> int:
        """Predict on a fully-observed input (n-1 binary features)."""
        ...

    def predict(self, rho_minus_t: PartialExample) -> int | None:
        """
        Lifted prediction on a partial observation (Def 7.3).

        Returns 0 or 1 if all consistent extensions agree,
        returns None (*) if different extensions disagree.
        """
        missing = rho_minus_t.missing_indices()

        if len(missing) == 0:
            return self.predict_full(rho_minus_t.to_binary_array())

        # Enumerate all consistent extensions
        predictions = set()
        for bits in product([0, 1], repeat=len(missing)):
            ext = rho_minus_t.copy()
            for idx, bit in zip(missing, bits):
                ext[idx] = bit
            pred = self.predict_full(ext.to_binary_array())
            predictions.add(pred)
            if len(predictions) > 1:
                return None  # Abstain: different extensions disagree

        assert len(predictions) == 1
        return predictions.pop()


class NullHypothesis(Hypothesis):
    """The bottom symbol: always abstains. Used for attributes without a predictor."""

    def predict_full(self, x_minus_t: np.ndarray) -> int:
        raise RuntimeError("NullHypothesis should not be called on full examples")

    def predict(self, rho_minus_t: PartialExample) -> int | None:
        return None  # Always abstain


class ConstantHypothesis(Hypothesis):
    """Always predicts a constant value."""

    def __init__(self, value: int):
        assert value in (0, 1)
        self.value = value

    def predict_full(self, x_minus_t: np.ndarray) -> int:
        return self.value

    def predict(self, rho_minus_t: PartialExample) -> int | None:
        return self.value


class LinearThresholdHypothesis(Hypothesis):
    """
    A linear threshold function: h(x) = 1 iff w . x >= theta.
    For monotone LTFs, all weights are non-negative.
    """

    def __init__(self, weights: np.ndarray, threshold: float):
        self.weights = np.array(weights, dtype=float)
        self.threshold = threshold

    def predict_full(self, x_minus_t: np.ndarray) -> int:
        return int(np.dot(self.weights, x_minus_t) >= self.threshold)

    def predict(self, rho_minus_t: PartialExample) -> int | None:
        """
        Efficient lift for LTFs: compute min and max possible dot products
        over consistent extensions, check if they yield the same sign.
        """
        min_sum = 0.0
        max_sum = 0.0
        for i in range(len(rho_minus_t)):
            if rho_minus_t[i] is not None:
                val = float(rho_minus_t[i])
                min_sum += self.weights[i] * val
                max_sum += self.weights[i] * val
            else:
                # Missing: contribute min or max depending on weight sign
                if self.weights[i] >= 0:
                    # min when x_i=0, max when x_i=1
                    max_sum += self.weights[i]
                else:
                    # min when x_i=1, max when x_i=0
                    min_sum += self.weights[i]

        min_pred = int(min_sum >= self.threshold)
        max_pred = int(max_sum >= self.threshold)

        if min_pred == max_pred:
            return min_pred
        else:
            return None  # Abstain
