"""
Tests for masking processes: MCAR, MAR, MNAR, adversarial.
"""

import pytest
import numpy as np
from src.core.partial_example import PartialExample
from src.masking.mcar import MCARProcess
from src.masking.mar import MARProcess, MARRule
from src.masking.mnar import MNARProcess, MNARRule
from src.masking.adversarial import (
    AdversarialThm84Process,
    generate_thm84_scenario,
    build_thm84_chained_policy,
)


class TestMCAR:
    def test_consistency(self):
        proc = MCARProcess(mu=0.5)
        rng = np.random.default_rng(42)
        world = PartialExample([1, 0, 1, 0, 1])
        for _ in range(20):
            obs = proc.apply(world, rng)
            assert obs.is_consistent_with(world)

    def test_mu_1_reveals_all(self):
        proc = MCARProcess(mu=1.0)
        rng = np.random.default_rng(42)
        world = PartialExample([1, 0, 1])
        obs = proc.apply(world, rng)
        assert obs.is_complete()

    def test_average_reveal_rate(self):
        proc = MCARProcess(mu=0.7)
        rng = np.random.default_rng(42)
        world = PartialExample([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
        total_observed = 0
        n_trials = 500
        for _ in range(n_trials):
            obs = proc.apply(world, rng)
            total_observed += len(obs.observed_indices())
        avg_rate = total_observed / (n_trials * len(world))
        assert abs(avg_rate - 0.7) < 0.05


class TestMAR:
    def test_rule_application(self):
        # If x0=1, hide x2 with probability 1.0
        rule = MARRule(
            condition_attrs=[0],
            condition_fn=lambda v: v[0] == 1,
            target_attr=2,
            prob=1.0,
        )
        proc = MARProcess(rules=[rule], baseline_reveal_rate=1.0)
        rng = np.random.default_rng(42)

        world = PartialExample([1, 0, 1])
        obs = proc.apply(world, rng)
        assert obs[2] is None  # Should be hidden

        world2 = PartialExample([0, 0, 1])
        obs2 = proc.apply(world2, rng)
        assert obs2[2] == 1  # Condition not met, should be revealed


class TestMNAR:
    def test_trigger_hides(self):
        rule = MNARRule(attr=0, trigger_value=0, prob=1.0)
        proc = MNARProcess(rules=[rule], baseline_reveal_rate=1.0)
        rng = np.random.default_rng(42)

        world = PartialExample([0, 1, 1])
        obs = proc.apply(world, rng)
        assert obs[0] is None  # x0=0 triggers hiding

        world2 = PartialExample([1, 1, 1])
        obs2 = proc.apply(world2, rng)
        assert obs2[0] == 1  # x0=1 doesn't trigger


class TestAdversarial:
    def test_exact_construction(self):
        """Verify the hand-built chained policy succeeds on Thm 8.4."""
        worlds, observations = generate_thm84_scenario(n_extra=0)
        policy = build_thm84_chained_policy(n=3)

        for rho, w in zip(observations, worlds):
            output = policy.apply(rho)
            assert output.is_consistent_with(w), f"Not sound: {rho} -> {output} vs {w}"
            assert output.is_complete(), f"Not complete: {rho} -> {output}"

    def test_exact_construction_with_extra_attrs(self):
        """Same test with extra attributes."""
        worlds, observations = generate_thm84_scenario(n_extra=5)
        policy = build_thm84_chained_policy(n=8)

        for rho, w in zip(observations, worlds):
            output = policy.apply(rho)
            assert output.is_consistent_with(w)
            assert output.is_complete()

    def test_adversarial_process_consistency(self):
        """Verify adversarial masking process produces consistent observations."""
        proc = AdversarialThm84Process()
        rng = np.random.default_rng(42)

        world = PartialExample([0, 0, 0])
        for _ in range(20):
            obs = proc.apply(world, rng)
            assert obs.is_consistent_with(world)
            # x3 should always be hidden
            assert obs[2] is None
            # Either x1 or x2 should be hidden (but not both observed)
            assert obs[0] is None or obs[1] is None
