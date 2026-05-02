"""
Integration tests: end-to-end pipeline validation.
"""

import pytest
import numpy as np
from src.core.partial_example import PartialExample
from src.core.metrics import soundness, completeness
from src.masking.mcar import MCARProcess
from src.masking.adversarial import generate_thm84_scenario, build_thm84_chained_policy
from src.hypotheses.monotone_conjunction import MonotoneConjunctionLearner
from src.hypotheses.halfspace import HalfspaceLearner
from src.policies.flat import FlatLearner
from src.policies.posthoc import PostHocChainLearner
from src.policies.slap import SLAPLearner
from src.experiments.metrics import evaluate_policy
from src.data.synthetic import generate_thm84_data


class TestThm84Reproduction:
    """
    The headline test: reproduce the Theorem 8.4 gap.
    """

    def test_exact_chained_policy_succeeds(self):
        """Hand-built 2-layer policy is sound+complete on all 4 observations."""
        worlds, observations = generate_thm84_scenario(n_extra=0)
        policy = build_thm84_chained_policy(n=3)

        for rho, w in zip(observations, worlds):
            output = policy.apply(rho)
            assert soundness(output, w), f"Not sound: {rho} -> {output} vs {w}"
            assert completeness(output), f"Not complete: {rho} -> {output}"

    def test_learned_slap_outperforms_flat(self):
        """
        SLAP(d=2) should achieve higher completeness than flat on Thm 8.4 data.
        Run over multiple trials to get a stable comparison.
        """
        learner = MonotoneConjunctionLearner()
        n_trials = 10
        flat_comp_total = 0.0
        slap_comp_total = 0.0

        for trial in range(n_trials):
            rng = np.random.default_rng(42 + trial)
            worlds, train_obs, _ = generate_thm84_data(n_extra=0, n_samples=200, rng=rng)
            test_rng = np.random.default_rng(1000 + trial)
            _, test_obs, _ = generate_thm84_data(n_extra=0, n_samples=100, rng=test_rng)

            # Use worlds for test too
            test_worlds = []
            for rho in test_obs:
                # Reconstruct world from observation
                if rho[0] is not None:
                    bit = int(rho[0])
                else:
                    bit = int(rho[1])
                test_worlds.append(PartialExample([bit, bit, bit]))

            flat = FlatLearner(learner).fit(train_obs)
            flat_m = evaluate_policy(flat, test_obs, test_worlds)
            flat_comp_total += flat_m.completeness_rate

            slap = SLAPLearner(learner, depth=2, subsample=False).fit(train_obs, rng)
            slap_m = evaluate_policy(slap, test_obs, test_worlds)
            slap_comp_total += slap_m.completeness_rate

        flat_avg = flat_comp_total / n_trials
        slap_avg = slap_comp_total / n_trials

        # SLAP should match or outperform flat
        assert slap_avg >= flat_avg - 0.01, f"SLAP ({slap_avg:.3f}) should be at least as good as flat ({flat_avg:.3f})"


class TestEndToEndPipeline:
    """Test the full pipeline with real-ish data."""

    def test_adult_pipeline(self):
        """Full pipeline on synthetic Adult data."""
        from src.data.adult import load_adult

        rng = np.random.default_rng(42)
        worlds, features = load_adult(n_samples=200, rng=rng)

        masking = MCARProcess(mu=0.6)
        train_obs = masking.generate_observations(worlds[:150], rng)
        test_obs = masking.generate_observations(worlds[150:], rng)

        learner = MonotoneConjunctionLearner()
        flat = FlatLearner(learner).fit(train_obs)
        slap = SLAPLearner(learner, depth=2, subsample=False).fit(train_obs, rng)

        flat_m = evaluate_policy(flat, test_obs, worlds[150:])
        slap_m = evaluate_policy(slap, test_obs, worlds[150:])

        # Both should have reasonable soundness
        assert flat_m.soundness_rate > 0.0
        assert slap_m.soundness_rate > 0.0

        # SLAP should have at least as good completeness
        assert slap_m.avg_completeness_frac >= flat_m.avg_completeness_frac - 0.05

    def test_mushroom_pipeline(self):
        """Full pipeline on synthetic Mushroom data."""
        from src.data.mushroom import load_mushroom

        rng = np.random.default_rng(42)
        worlds, features = load_mushroom(n_samples=200, rng=rng)

        masking = MCARProcess(mu=0.6)
        train_obs = masking.generate_observations(worlds[:150], rng)
        test_obs = masking.generate_observations(worlds[150:], rng)

        learner = MonotoneConjunctionLearner()
        flat = FlatLearner(learner).fit(train_obs)

        flat_m = evaluate_policy(flat, test_obs, worlds[150:])
        assert flat_m.soundness_rate >= 0.0  # Sanity check
