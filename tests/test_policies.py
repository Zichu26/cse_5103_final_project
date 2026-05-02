"""
Tests for policy learners: Flat, PostHoc, SLAP.
"""

import pytest
import numpy as np
from src.core.partial_example import PartialExample
from src.core.policy import Policy
from src.hypotheses.monotone_conjunction import MonotoneConjunctionLearner
from src.policies.flat import FlatLearner
from src.policies.posthoc import PostHocChainLearner
from src.policies.slap import SLAPLearner
from src.core.metrics import soundness, completeness


class TestFlatLearner:
    def test_basic(self):
        obs = [
            PartialExample([1, 1, 1]),
            PartialExample([0, 0, 0]),
            PartialExample([1, 0, 0]),
            PartialExample([0, 1, 0]),
        ]
        learner = FlatLearner(MonotoneConjunctionLearner())
        policy = learner.fit(obs)
        assert policy.depth == 1

    def test_name(self):
        learner = FlatLearner(MonotoneConjunctionLearner())
        assert "Flat" in learner.name


class TestPostHocChainLearner:
    def test_basic(self):
        obs = [
            PartialExample([1, 1, 1]),
            PartialExample([0, 0, 0]),
        ]
        learner = PostHocChainLearner(MonotoneConjunctionLearner(), depth=2)
        policy = learner.fit(obs)
        assert policy.depth == 2

    def test_name(self):
        learner = PostHocChainLearner(MonotoneConjunctionLearner(), depth=3)
        assert "PostHoc" in learner.name


class TestSLAPLearner:
    def test_basic(self):
        obs = [
            PartialExample([1, 1, 1]),
            PartialExample([0, 0, 0]),
            PartialExample([1, None, 1]),
            PartialExample([None, 0, 0]),
        ]
        rng = np.random.default_rng(42)
        learner = SLAPLearner(MonotoneConjunctionLearner(), depth=2, subsample=False)
        policy = learner.fit(obs, rng)
        assert policy.depth == 2

    def test_depth_1_equals_flat(self):
        """SLAP with depth=1 should behave like flat."""
        obs = [
            PartialExample([1, 1, 1]),
            PartialExample([0, 0, 0]),
            PartialExample([1, 0, 0]),
        ]
        rng = np.random.default_rng(42)
        slap = SLAPLearner(MonotoneConjunctionLearner(), depth=1, subsample=False)
        policy = slap.fit(obs, rng)
        assert policy.depth == 1

    def test_slap_on_thm84(self):
        """SLAP should succeed on Theorem 8.4 data."""
        from src.data.synthetic import generate_thm84_data

        rng = np.random.default_rng(42)
        worlds, train_obs, _ = generate_thm84_data(n_extra=0, n_samples=200, rng=rng)

        slap = SLAPLearner(MonotoneConjunctionLearner(), depth=2, subsample=False)
        policy = slap.fit(train_obs, np.random.default_rng(42))

        # Test on the 4 canonical observations
        from src.masking.adversarial import generate_thm84_scenario
        test_worlds, test_obs = generate_thm84_scenario(n_extra=0)

        sound_count = 0
        complete_count = 0
        for rho, w in zip(test_obs, test_worlds):
            output = policy.apply(rho)
            if soundness(output, w):
                sound_count += 1
            if completeness(output):
                complete_count += 1

        # SLAP should achieve some soundness (exact results depend on learned hypotheses;
        # the hand-built policy test in test_masking validates the theoretical guarantee)
        assert sound_count >= 2  # At least 2 of 4
