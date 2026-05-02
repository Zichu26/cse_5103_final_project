"""
Adversarial construction validation (Phase 1).

Reproduces the Theorem 8.4 gap:
- Flat policy: cannot be both sound and complete on all 4 observations
- SLAP(d=2): achieves 100% sound + complete
- PostHoc(d=2): demonstrates soundness loss (Theorem 8.5)

This is the headline experiment that validates the entire pipeline.
"""

from __future__ import annotations
import json
import os
import numpy as np
from src.core.partial_example import PartialExample
from src.core.policy import Policy
from src.masking.adversarial import (
    generate_thm84_scenario,
    build_thm84_chained_policy,
    AdversarialThm84Process,
)
from src.hypotheses.monotone_conjunction import MonotoneConjunctionLearner
from src.hypotheses.halfspace import HalfspaceLearner
from src.policies.flat import FlatLearner
from src.policies.posthoc import PostHocChainLearner
from src.policies.slap import SLAPLearner
from src.experiments.metrics import evaluate_policy
from src.data.synthetic import generate_thm84_data


def run_adversarial_validation(
    n_trials: int = 30,
    n_train: int = 200,
    output_dir: str = "results/adversarial",
    seed: int = 42,
):
    """
    Phase 1: Reproduce Theorem 8.4 gap.

    1. Exact construction: verify hand-built chained policy succeeds
    2. Learned policies: flat fails, SLAP succeeds
    """
    os.makedirs(output_dir, exist_ok=True)
    results = {}

    # Part 1: Exact (hand-built) verification
    print("  Phase 1a: Exact Theorem 8.4 verification...")
    results['exact'] = _verify_exact_construction()

    # Part 2: Learned policies on Thm 8.4 data
    print("  Phase 1b: Learned policies on adversarial data...")
    results['learned'] = _verify_learned_policies(n_trials, n_train, seed)

    with open(os.path.join(output_dir, 'adversarial_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Adversarial results saved to {output_dir}/adversarial_results.json")
    return results


def _verify_exact_construction() -> dict:
    """Verify the hand-built chained policy on the exact Thm 8.4 scenario."""
    worlds, observations = generate_thm84_scenario(n_extra=0)
    chained = build_thm84_chained_policy(n=3)

    results = []
    for rho, w in zip(observations, worlds):
        output = chained.apply(rho)
        is_sound = output.is_consistent_with(w)
        is_complete = output.is_complete()
        results.append({
            'input': repr(rho),
            'output': repr(output),
            'world': repr(w),
            'sound': is_sound,
            'complete': is_complete,
        })

    all_sound = all(r['sound'] for r in results)
    all_complete = all(r['complete'] for r in results)

    return {
        'all_sound': all_sound,
        'all_complete': all_complete,
        'details': results,
    }


def _verify_learned_policies(n_trials: int, n_train: int, seed: int) -> dict:
    """Compare flat, posthoc, and SLAP on Thm 8.4 data."""
    learner = MonotoneConjunctionLearner()
    n_test = 100

    flat_results = {'soundness': [], 'completeness': []}
    posthoc_results = {'soundness': [], 'completeness': []}
    slap_results = {'soundness': [], 'completeness': []}

    for trial in range(n_trials):
        rng = np.random.default_rng(seed + trial)
        worlds, train_obs, test_obs = generate_thm84_data(
            n_extra=0, n_samples=n_train, rng=rng,
        )

        # Generate test data
        test_rng = np.random.default_rng(seed + trial + 10000)
        test_worlds_list, test_obs_list, _ = generate_thm84_data(
            n_extra=0, n_samples=n_test, rng=test_rng,
        )

        # Flat
        flat = FlatLearner(learner).fit(train_obs)
        fm = evaluate_policy(flat, test_obs_list, test_worlds_list)
        flat_results['soundness'].append(fm.soundness_rate)
        flat_results['completeness'].append(fm.completeness_rate)

        # PostHoc
        posthoc = PostHocChainLearner(learner, depth=2).fit(train_obs)
        pm = evaluate_policy(posthoc, test_obs_list, test_worlds_list)
        posthoc_results['soundness'].append(pm.soundness_rate)
        posthoc_results['completeness'].append(pm.completeness_rate)

        # SLAP
        slap = SLAPLearner(learner, depth=2, subsample=False).fit(train_obs, rng)
        sm = evaluate_policy(slap, test_obs_list, test_worlds_list)
        slap_results['soundness'].append(sm.soundness_rate)
        slap_results['completeness'].append(sm.completeness_rate)

    return {
        'flat': {
            'soundness_mean': float(np.mean(flat_results['soundness'])),
            'completeness_mean': float(np.mean(flat_results['completeness'])),
        },
        'posthoc': {
            'soundness_mean': float(np.mean(posthoc_results['soundness'])),
            'completeness_mean': float(np.mean(posthoc_results['completeness'])),
        },
        'slap': {
            'soundness_mean': float(np.mean(slap_results['soundness'])),
            'completeness_mean': float(np.mean(slap_results['completeness'])),
        },
    }


if __name__ == "__main__":
    run_adversarial_validation()
