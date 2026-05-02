"""
RQ3: How do MCAR / MAR / MNAR change chaining benefits?

Hold dataset & hypothesis class fixed; sweep masking process;
report soundness/completeness curves.
"""

from __future__ import annotations
import json
import os
import numpy as np
from src.masking.mcar import MCARProcess
from src.masking.mar import MARProcess, MARRule
from src.masking.mnar import MNARProcess, MNARRule
from src.hypotheses.monotone_conjunction import MonotoneConjunctionLearner
from src.hypotheses.halfspace import HalfspaceLearner
from src.policies.flat import FlatLearner
from src.policies.posthoc import PostHocChainLearner
from src.policies.slap import SLAPLearner
from src.experiments.metrics import evaluate_policy
from src.data.adult import load_adult
from src.data.mushroom import load_mushroom


def run_rq3(
    n_trials: int = 30,
    n_train: int = 500,
    n_test: int = 200,
    output_dir: str = "results/rq3",
    seed: int = 42,
):
    """
    Run RQ3: sweep masking processes, compare Flat vs PostHoc vs SLAP.
    """
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    datasets = {
        'adult': load_adult(n_samples=n_train + n_test, rng=rng),
        'mushroom': load_mushroom(n_samples=n_train + n_test, rng=rng),
    }

    masking_configs = _build_masking_configs()
    learner = MonotoneConjunctionLearner()

    all_results = []

    for ds_name, (worlds, feat_names) in datasets.items():
        for mask_name, mask_proc in masking_configs.items():
            print(f"  RQ3: {ds_name} / {mask_name}")

            for policy_name, policy_builder in _policy_builders(learner).items():
                trial_results = []

                for trial in range(n_trials):
                    trial_rng = np.random.default_rng(seed + trial)
                    n_total = min(len(worlds), n_train + n_test)
                    idx = trial_rng.permutation(len(worlds))[:n_total]
                    tw = [worlds[i] for i in idx[:n_train]]
                    testw = [worlds[i] for i in idx[n_train:n_train + n_test]]

                    train_obs = mask_proc.generate_observations(tw, trial_rng)
                    test_obs = mask_proc.generate_observations(testw, trial_rng)

                    policy = policy_builder(train_obs, trial_rng)
                    m = evaluate_policy(policy, test_obs, testw)
                    trial_results.append({
                        'soundness': m.soundness_rate,
                        'completeness': m.completeness_rate,
                        'avg_frac': m.avg_completeness_frac,
                    })

                soundness_vals = [t['soundness'] for t in trial_results]
                completeness_vals = [t['completeness'] for t in trial_results]

                result = {
                    'dataset': ds_name,
                    'masking': mask_name,
                    'policy': policy_name,
                    'soundness_mean': float(np.mean(soundness_vals)),
                    'soundness_ci95': float(1.96 * np.std(soundness_vals, ddof=1) / np.sqrt(n_trials)),
                    'completeness_mean': float(np.mean(completeness_vals)),
                    'completeness_ci95': float(1.96 * np.std(completeness_vals, ddof=1) / np.sqrt(n_trials)),
                }
                all_results.append(result)

    with open(os.path.join(output_dir, 'rq3_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"RQ3 results saved to {output_dir}/rq3_results.json")
    return all_results


def _build_masking_configs() -> dict:
    return {
        'mcar_0.3': MCARProcess(mu=0.3),
        'mcar_0.5': MCARProcess(mu=0.5),
        'mcar_0.7': MCARProcess(mu=0.7),
        'mar': MARProcess(
            rules=[
                MARRule([0], lambda v: v[0] == 1, 3, 0.4),
                MARRule([6], lambda v: v[0] == 1, 2, 0.3),
            ],
            baseline_reveal_rate=0.6,
        ),
        'mnar': MNARProcess(
            rules=[
                MNARRule(attr=11, trigger_value=1, prob=0.5),
                MNARRule(attr=10, trigger_value=1, prob=0.4),
                MNARRule(attr=4, trigger_value=1, prob=0.3),
            ],
            baseline_reveal_rate=0.6,
        ),
    }


def _policy_builders(learner):
    """Return dict of policy name -> builder function."""
    return {
        'flat': lambda obs, rng: FlatLearner(learner).fit(obs),
        'posthoc_d2': lambda obs, rng: PostHocChainLearner(learner, depth=2).fit(obs),
        'slap_d2': lambda obs, rng: SLAPLearner(learner, depth=2, subsample=False).fit(obs, rng),
    }


if __name__ == "__main__":
    run_rq3()
