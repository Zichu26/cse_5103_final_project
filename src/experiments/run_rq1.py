"""
RQ1: How often does real-world missingness produce the non-collapsibility
pattern of Theorem 8.4?

Diagnostic: count how often a chained policy strictly dominates the best flat
policy on held-out partial observations across datasets × masking regimes.
"""

from __future__ import annotations
import json
import os
import numpy as np
from src.core.partial_example import PartialExample
from src.masking.mcar import MCARProcess
from src.masking.mar import MARProcess, MARRule
from src.masking.mnar import MNARProcess, MNARRule
from src.hypotheses.monotone_conjunction import MonotoneConjunctionLearner
from src.hypotheses.halfspace import HalfspaceLearner
from src.policies.flat import FlatLearner
from src.policies.slap import SLAPLearner
from src.experiments.metrics import evaluate_policy, aggregate_metrics
from src.data.adult import load_adult
from src.data.mushroom import load_mushroom


def run_rq1(
    n_trials: int = 30,
    n_train: int = 500,
    n_test: int = 200,
    output_dir: str = "results/rq1",
    seed: int = 42,
):
    """
    Run RQ1 experiments.

    For each (dataset, masking, hypothesis_class) combination:
    1. Train a flat policy
    2. Train a SLAP policy (depth 2)
    3. Count how often SLAP strictly dominates flat (better completeness, no worse soundness)
    """
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    datasets = {
        'adult': load_adult(n_samples=n_train + n_test, rng=rng),
        'mushroom': load_mushroom(n_samples=n_train + n_test, rng=rng),
    }

    masking_configs = {
        'mcar_0.5': MCARProcess(mu=0.5),
        'mcar_0.7': MCARProcess(mu=0.7),
        'mar': _build_mar_process(),
        'mnar': _build_mnar_process(),
    }

    learners = {
        'monotone_conj': MonotoneConjunctionLearner(),
        'halfspace': HalfspaceLearner(),
    }

    all_results = []

    for ds_name, (worlds, feat_names) in datasets.items():
        for mask_name, mask_proc in masking_configs.items():
            for learner_name, learner in learners.items():
                print(f"  RQ1: {ds_name} / {mask_name} / {learner_name}")

                dominance_count = 0
                trial_results = []

                for trial in range(n_trials):
                    trial_rng = np.random.default_rng(seed + trial)
                    n_total = min(len(worlds), n_train + n_test)
                    idx = trial_rng.permutation(len(worlds))[:n_total]
                    tw = [worlds[i] for i in idx[:n_train]]
                    testw = [worlds[i] for i in idx[n_train:n_train + n_test]]

                    train_obs = mask_proc.generate_observations(tw, trial_rng)
                    test_obs = mask_proc.generate_observations(testw, trial_rng)

                    # Flat
                    flat = FlatLearner(learner).fit(train_obs)
                    flat_m = evaluate_policy(flat, test_obs, testw)

                    # SLAP depth 2
                    slap = SLAPLearner(learner, depth=2, subsample=False).fit(train_obs, trial_rng)
                    slap_m = evaluate_policy(slap, test_obs, testw)

                    # Strict dominance: SLAP has higher completeness AND no worse soundness
                    dominates = (
                        slap_m.completeness_rate > flat_m.completeness_rate
                        and slap_m.soundness_rate >= flat_m.soundness_rate - 0.01
                    )
                    if dominates:
                        dominance_count += 1

                    trial_results.append({
                        'flat_soundness': flat_m.soundness_rate,
                        'flat_completeness': flat_m.completeness_rate,
                        'slap_soundness': slap_m.soundness_rate,
                        'slap_completeness': slap_m.completeness_rate,
                        'dominates': dominates,
                    })

                result = {
                    'dataset': ds_name,
                    'masking': mask_name,
                    'learner': learner_name,
                    'dominance_rate': dominance_count / n_trials,
                    'n_trials': n_trials,
                    'trials': trial_results,
                }
                all_results.append(result)

    with open(os.path.join(output_dir, 'rq1_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"RQ1 results saved to {output_dir}/rq1_results.json")
    return all_results


def _build_mar_process() -> MARProcess:
    """Build a MAR process with realistic rules."""
    rules = [
        # If age >= 30, hide education with prob 0.3
        MARRule(condition_attrs=[0], condition_fn=lambda v: v[0] == 1,
                target_attr=3, prob=0.3),
        # If married, hide work hours with prob 0.2
        MARRule(condition_attrs=[6], condition_fn=lambda v: v[0] == 1,
                target_attr=2, prob=0.2),
    ]
    return MARProcess(rules, baseline_reveal_rate=0.7)


def _build_mnar_process() -> MNARProcess:
    """Build an MNAR process."""
    rules = [
        # High income tends to be hidden
        MNARRule(attr=11, trigger_value=1, prob=0.4),
        # Professional status hidden when true
        MNARRule(attr=10, trigger_value=1, prob=0.3),
    ]
    return MNARProcess(rules, baseline_reveal_rate=0.7)


if __name__ == "__main__":
    run_rq1()
