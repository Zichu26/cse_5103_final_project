"""
Monotone Disjunction learner from partial observations (Theorem 7.11).

Uses Algorithm 12 (Completion) + Elimination.
A monotone disjunction is: h(x) = x_{i1} OR x_{i2} OR ... OR x_{ik}.
Equivalently, h(x) = 1 iff at least one attribute in the support is 1.

Learning: start with all attributes. For each positive example,
eliminate attributes that are 0 (they can't be sufficient for OR).
"""

from __future__ import annotations
import numpy as np
from src.core.hypothesis import Hypothesis, LinearThresholdHypothesis, ConstantHypothesis
from src.core.partial_example import PartialExample
from .base import BaseLearner
from .completion import complete_examples


class MonotoneDisjunctionHypothesis(LinearThresholdHypothesis):
    """
    A monotone disjunction as LTF.
    h(x) = 1 iff at least one variable in support is 1.
    Equivalent to: sum_{i in support} x_i >= 1.
    """

    def __init__(self, support: list[int], n_features: int):
        self.support = support
        weights = np.zeros(n_features)
        for i in support:
            weights[i] = 1.0
        threshold = 1.0
        super().__init__(weights, threshold)


class MonotoneDisjunctionLearner(BaseLearner):

    @property
    def name(self) -> str:
        return "MonotoneDisjunction"

    def fit(self, observations: list[PartialExample], target_idx: int) -> Hypothesis:
        X, y, mask = complete_examples(observations, target_idx)

        if len(X) == 0 or X.shape[1] == 0:
            return ConstantHypothesis(0)

        n_features = X.shape[1]

        if not np.any(y == 1):
            return ConstantHypothesis(0)
        if not np.any(y == 0):
            return ConstantHypothesis(1)

        # Elimination: start with all variables in the disjunction.
        # For each NEGATIVE example (label=0), if x_i = 1, then x_i
        # cannot be in the true disjunction → eliminate it.
        support = set(range(n_features))

        for j in range(len(X)):
            if y[j] == 0:
                for i in list(support):
                    if X[j, i] == 1:
                        support.discard(i)

        if len(support) == 0:
            return ConstantHypothesis(int(np.mean(y) >= 0.5))

        return MonotoneDisjunctionHypothesis(sorted(support), n_features)
