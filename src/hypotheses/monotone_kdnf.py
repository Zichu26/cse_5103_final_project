"""
Monotone k-DNF / k-CNF learner from partial observations (Theorem 7.11).

Uses Algorithm 12 (Completion) + standard k-DNF/k-CNF learning via
the feature blow-up trick: enumerate all size-k conjunctions of the
original attributes as new features, then learn a monotone disjunction
over those features (for k-DNF) or vice versa (for k-CNF).
"""

from __future__ import annotations
import numpy as np
from itertools import combinations
from src.core.hypothesis import Hypothesis, ConstantHypothesis
from src.core.partial_example import PartialExample
from .base import BaseLearner
from .completion import complete_examples


class MonotoneKDNFHypothesis(Hypothesis):
    """
    A monotone k-DNF: OR of AND-terms, each term a conjunction of at most k literals.
    Stored as a list of terms, where each term is a frozenset of feature indices.
    h(x) = 1 iff any term has all its features = 1.
    """

    def __init__(self, terms: list[frozenset], n_features: int):
        self.terms = terms
        self.n_features = n_features

    def predict_full(self, x_minus_t: np.ndarray) -> int:
        for term in self.terms:
            if all(x_minus_t[i] >= 0.5 for i in term):
                return 1
        return 0

    def predict(self, rho_minus_t: PartialExample) -> int | None:
        # A term is satisfied if all its variables are observed as 1
        # A term is falsified if any of its variables is observed as 0
        # A term is uncertain if some variables are missing and none are 0

        any_satisfied = False
        any_uncertain = False

        for term in self.terms:
            term_falsified = False
            term_satisfied = True
            for i in term:
                if rho_minus_t[i] is None:
                    term_satisfied = False
                elif int(rho_minus_t[i]) == 0:
                    term_falsified = True
                    break

            if not term_falsified and term_satisfied:
                any_satisfied = True
                break
            elif not term_falsified and not term_satisfied:
                any_uncertain = True

        if any_satisfied:
            # At least one term is definitely true
            return 1
        elif any_uncertain:
            # No term is definitely true, but some could be
            return None
        else:
            # All terms are falsified
            return 0


class MonotoneKDNFLearner(BaseLearner):
    """
    Learns monotone k-DNF from partial observations.
    Feature blow-up: for each subset S of size <= k,
    create a feature z_S = AND_{i in S} x_i.
    Then learn a disjunction over the z_S features.
    """

    def __init__(self, k: int = 2):
        self.k = k

    @property
    def name(self) -> str:
        return f"MonotoneK{self.k}DNF"

    def fit(self, observations: list[PartialExample], target_idx: int) -> Hypothesis:
        X, y, mask = complete_examples(observations, target_idx)

        if len(X) == 0 or X.shape[1] == 0:
            return ConstantHypothesis(0)

        n_features = X.shape[1]

        if not np.any(y == 1):
            return ConstantHypothesis(0)
        if not np.any(y == 0):
            return ConstantHypothesis(1)

        # Generate all terms of size <= k
        all_terms = []
        for size in range(1, min(self.k, n_features) + 1):
            for combo in combinations(range(n_features), size):
                all_terms.append(frozenset(combo))

        # Elimination on the blown-up features:
        # Start with all terms as candidates for the disjunction.
        # A positive example eliminates nothing (it just needs one term true).
        # A negative example: any term that is true on this negative example
        # cannot be in the disjunction (it would make the disjunction predict 1).
        surviving_terms = set(range(len(all_terms)))

        for j in range(len(X)):
            if y[j] == 0:
                for t_idx in list(surviving_terms):
                    term = all_terms[t_idx]
                    if all(X[j, i] >= 0.5 for i in term):
                        surviving_terms.discard(t_idx)

        result_terms = [all_terms[t] for t in sorted(surviving_terms)]

        if len(result_terms) == 0:
            return ConstantHypothesis(0)

        return MonotoneKDNFHypothesis(result_terms, n_features)
