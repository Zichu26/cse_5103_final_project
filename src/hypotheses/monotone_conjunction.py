"""
Monotone Conjunction learner from partial observations (Theorem 7.11).

Uses Algorithm 12 (Completion) + Elimination on the completed examples.
A monotone conjunction is: h(x) = x_{i1} AND x_{i2} AND ... AND x_{ik}.
Equivalently, h(x) = 1 iff all attributes in the conjunction's support are 1.

Learning: start with all attributes in the conjunction. For each negative example,
no attribute that is 0 needs to be in the conjunction. Eliminate attributes that
appear as 0 in any negative example. (Standard elimination algorithm.)

Lifting to partial obs: h(rho) = 1 iff all support attributes that are observed are 1
AND all missing support attributes don't matter (i.e., we can determine the answer).
Since the conjunction is monotone, we can use the LTF efficient lift.
"""

from __future__ import annotations
import numpy as np
from src.core.hypothesis import Hypothesis, LinearThresholdHypothesis, ConstantHypothesis
from src.core.partial_example import PartialExample
from .base import BaseLearner
from .completion import complete_examples


class MonotoneConjunctionHypothesis(LinearThresholdHypothesis):
    """
    A monotone conjunction represented as an LTF.
    h(x) = 1 iff all variables in support are 1.
    Equivalent to: sum_{i in support} x_i >= |support|.
    """

    def __init__(self, support: list[int], n_features: int):
        self.support = support
        weights = np.zeros(n_features)
        for i in support:
            weights[i] = 1.0
        threshold = float(len(support))
        super().__init__(weights, threshold)


class MonotoneConjunctionLearner(BaseLearner):
    """
    Learns monotone conjunctions from partial observations.
    Algorithm 12 (Completion) + Elimination.
    """

    @property
    def name(self) -> str:
        return "MonotoneConjunction"

    def fit(self, observations: list[PartialExample], target_idx: int) -> Hypothesis:
        X, y, mask = complete_examples(observations, target_idx)

        if len(X) == 0 or X.shape[1] == 0:
            return ConstantHypothesis(0)

        n_features = X.shape[1]

        # If no positive examples, return constant 0
        if not np.any(y == 1):
            return ConstantHypothesis(0)

        # If no negative examples, return constant 1
        if not np.any(y == 0):
            return ConstantHypothesis(1)

        # Elimination: start with all attributes in the conjunction.
        # For each POSITIVE example (label=1), if x_i = 0, then x_i
        # cannot be in the true conjunction → eliminate it.
        support = set(range(n_features))

        for j in range(len(X)):
            if y[j] == 1:
                for i in list(support):
                    if X[j, i] == 0:
                        support.discard(i)

        if len(support) == 0:
            # No variables survived → predict majority label
            return ConstantHypothesis(int(np.mean(y) >= 0.5))

        return MonotoneConjunctionHypothesis(sorted(support), n_features)
