"""
RQ2: Which hypothesis class benefits most from chaining?
Monotone conjunctions, halfspaces, or decision lists?

Hold dataset & masking fixed; sweep hypothesis class;
compare delta-completeness from chaining.
"""

from __future__ import annotations
import json
import os
import numpy as np
from src.masking.mcar import MCARProcess
from src.hypotheses.monotone_conjunction import MonotoneConjunctionLearner
from src.hypotheses.monotone_disjunction import MonotoneDisjunctionLearner
from src.hypotheses.halfspace import HalfspaceLearner
from src.hypotheses.decision_list import DecisionListLearner
from src.policies.flat import FlatLearner
from src.policies.slap import SLAPLearner
from src.experiments.metrics import evaluate_policy
from src.data.adult import load_adult
from src.data.mushroom import load_mushroom


def run_rq2(
    n_trials: int = 30,
    n_train: int = 500,
    n_test: int = 200,
    output_dir: str = "results/rq2",
    seed: int = 42,
):
    """
    Run RQ2: sweep hypothesis classes, compare chaining benefit.
    Fixed masking: MCAR(mu=0.5).
    """
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    datasets = {
        'adult': load_adult(n_samples=n_train + n_test, rng=rng),
        'mushroom': load_mushroom(n_samples=n_train + n_test, rng=rng),
    }

    masking = MCARProcess(mu=0.5)

    learners = {
        'monotone_conjunction': MonotoneConjunctionLearner(),
        'monotone_disjunction': MonotoneDisjunctionLearner(),
        'halfspace': HalfspaceLearner(),
        'decision_list': DecisionListLearner(),
    }

    all_results = []

    for ds_name, (worlds, feat_names) in datasets.items():
        for learner_name, learner in learners.items():
            print(f"  RQ2: {ds_name} / {learner_name}")

            flat_completeness = []
            slap_completeness = []
            flat_soundness = []
            slap_soundness = []

            for trial in range(n_trials):
                trial_rng = np.random.default_rng(seed + trial)
                n_total = min(len(worlds), n_train + n_test)
                idx = trial_rng.permutation(len(worlds))[:n_total]
                tw = [worlds[i] for i in idx[:n_train]]
                testw = [worlds[i] for i in idx[n_train:n_train + n_test]]

                train_obs = masking.generate_observations(tw, trial_rng)
                test_obs = masking.generate_observations(testw, trial_rng)

                # Flat
                flat_policy = FlatLearner(learner).fit(train_obs)
                fm = evaluate_policy(flat_policy, test_obs, testw)
                flat_completeness.append(fm.completeness_rate)
                flat_soundness.append(fm.soundness_rate)

                # SLAP depth 2
                slap_policy = SLAPLearner(learner, depth=2, subsample=False).fit(train_obs, trial_rng)
                sm = evaluate_policy(slap_policy, test_obs, testw)
                slap_completeness.append(sm.completeness_rate)
                slap_soundness.append(sm.soundness_rate)

            delta_completeness = [s - f for s, f in zip(slap_completeness, flat_completeness)]

            result = {
                'dataset': ds_name,
                'learner': learner_name,
                'flat_completeness_mean': float(np.mean(flat_completeness)),
                'flat_completeness_ci95': float(1.96 * np.std(flat_completeness, ddof=1) / np.sqrt(n_trials)),
                'slap_completeness_mean': float(np.mean(slap_completeness)),
                'slap_completeness_ci95': float(1.96 * np.std(slap_completeness, ddof=1) / np.sqrt(n_trials)),
                'delta_completeness_mean': float(np.mean(delta_completeness)),
                'delta_completeness_ci95': float(1.96 * np.std(delta_completeness, ddof=1) / np.sqrt(n_trials)),
                'flat_soundness_mean': float(np.mean(flat_soundness)),
                'slap_soundness_mean': float(np.mean(slap_soundness)),
            }
            all_results.append(result)

    with open(os.path.join(output_dir, 'rq2_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"RQ2 results saved to {output_dir}/rq2_results.json")
    return all_results


if __name__ == "__main__":
    run_rq2()
