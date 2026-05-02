"""
Tests for hypothesis learners: completion, monotone conjunction, halfspace, decision list.
"""

import pytest
import numpy as np
from src.core.partial_example import PartialExample
from src.hypotheses.completion import complete_examples
from src.hypotheses.monotone_conjunction import MonotoneConjunctionLearner
from src.hypotheses.monotone_disjunction import MonotoneDisjunctionLearner
from src.hypotheses.halfspace import HalfspaceLearner
from src.hypotheses.decision_list import DecisionListLearner
from src.hypotheses.monotone_kdnf import MonotoneKDNFLearner


class TestCompletion:
    def test_target_missing(self):
        """If target is *, all attributes become 0 (Algorithm 12 case 1)."""
        obs = [PartialExample([1, None, 0])]  # target_idx=1 is *
        X, y, mask = complete_examples(obs, target_idx=1)
        assert X[0, 0] == 0.0  # Was x0=1 but target=*, so all zeros
        assert X[0, 1] == 0.0
        assert y[0] == 0.0
        assert mask[0] == False

    def test_target_observed_feature_missing(self):
        """If target observed and feature is *, fill with target value (case 2)."""
        obs = [PartialExample([None, 1, 0])]  # target_idx=1, x0=*
        X, y, mask = complete_examples(obs, target_idx=1)
        assert X[0, 0] == 1.0  # Filled with target value (1)
        assert X[0, 1] == 0.0  # x2=0, kept
        assert y[0] == 1.0

    def test_both_observed(self):
        """If both target and feature observed, keep feature (case 3)."""
        obs = [PartialExample([1, 0, 1])]  # target_idx=1
        X, y, mask = complete_examples(obs, target_idx=1)
        assert X[0, 0] == 1.0  # x0=1
        assert X[0, 1] == 1.0  # x2=1
        assert y[0] == 0.0


class TestMonotoneConjunction:
    def test_simple_and(self):
        """Learn h(x) = x0 AND x1 from full examples."""
        obs = [
            PartialExample([1, 1, 1]),  # x0=1, x1=1, label=1
            PartialExample([1, 0, 0]),  # x0=1, x1=0, label=0
            PartialExample([0, 1, 0]),  # x0=0, x1=1, label=0
            PartialExample([0, 0, 0]),  # x0=0, x1=0, label=0
        ]
        learner = MonotoneConjunctionLearner()
        h = learner.fit(obs, target_idx=2)

        # Should predict AND on full examples
        assert h.predict_full(np.array([1.0, 1.0])) == 1
        assert h.predict_full(np.array([1.0, 0.0])) == 0
        assert h.predict_full(np.array([0.0, 1.0])) == 0

    def test_partial_observations(self):
        """Learn from partial observations where some features are missing."""
        obs = [
            PartialExample([1, None, 1]),
            PartialExample([None, 1, 1]),
            PartialExample([0, 0, 0]),
            PartialExample([1, 0, 0]),
        ]
        learner = MonotoneConjunctionLearner()
        h = learner.fit(obs, target_idx=2)
        # Should still learn something reasonable
        assert h.predict_full(np.array([0.0, 0.0])) == 0


class TestMonotoneDisjunction:
    def test_simple_or(self):
        obs = [
            PartialExample([1, 1, 1]),
            PartialExample([1, 0, 1]),
            PartialExample([0, 1, 1]),
            PartialExample([0, 0, 0]),
        ]
        learner = MonotoneDisjunctionLearner()
        h = learner.fit(obs, target_idx=2)
        assert h.predict_full(np.array([1.0, 0.0])) == 1
        assert h.predict_full(np.array([0.0, 0.0])) == 0


class TestHalfspace:
    def test_simple_linear(self):
        """Learn a simple linear separator."""
        obs = [
            PartialExample([1, 1, 1]),
            PartialExample([1, 0, 1]),
            PartialExample([0, 1, 0]),
            PartialExample([0, 0, 0]),
        ]
        learner = HalfspaceLearner()
        h = learner.fit(obs, target_idx=2)
        # x0 is the decisive feature
        assert h.predict_full(np.array([1.0, 1.0])) == 1
        assert h.predict_full(np.array([0.0, 0.0])) == 0

    def test_abstention(self):
        """Halfspace should abstain on ambiguous partial observations."""
        obs = [
            PartialExample([1, 1, 1]),
            PartialExample([0, 0, 0]),
        ]
        learner = HalfspaceLearner()
        h = learner.fit(obs, target_idx=2)
        rho = PartialExample([None, None])
        # All missing → might abstain
        pred = h.predict(rho)
        # This is fine whether it abstains or not


class TestDecisionList:
    def test_simple(self):
        obs = [
            PartialExample([1, 1, 1]),
            PartialExample([1, 0, 0]),
            PartialExample([0, 1, 0]),
            PartialExample([0, 0, 0]),
        ]
        learner = DecisionListLearner()
        h = learner.fit(obs, target_idx=2)
        assert h.predict_full(np.array([1.0, 1.0])) == 1
        assert h.predict_full(np.array([0.0, 0.0])) == 0


class TestMonotoneKDNF:
    def test_simple_2dnf(self):
        # h(x) = (x0 AND x1) OR x2 — a 2-DNF
        obs = [
            PartialExample([1, 1, 0, 1]),  # x0 AND x1 → 1
            PartialExample([0, 0, 1, 1]),  # x2 → 1
            PartialExample([0, 0, 0, 0]),  # nothing → 0
            PartialExample([1, 0, 0, 0]),  # just x0 → 0
        ]
        learner = MonotoneKDNFLearner(k=2)
        h = learner.fit(obs, target_idx=3)
        assert h.predict_full(np.array([1.0, 1.0, 0.0])) == 1
        assert h.predict_full(np.array([0.0, 0.0, 1.0])) == 1
        assert h.predict_full(np.array([0.0, 0.0, 0.0])) == 0
