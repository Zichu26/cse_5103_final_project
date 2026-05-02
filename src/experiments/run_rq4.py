"""
RQ4: What is the depth-efficiency tradeoff?

Sweep d in {1, 2, 3}; for each d, sweep m (sample count);
plot completeness vs m and runtime vs d.
Validates Theorem 8.6's prediction that sample complexity is
polynomial per layer but near-exponential in d overall.
"""

from __future__ import annotations
import json
import os
import time
import numpy as np
from src.masking.mcar import MCARProcess
from src.hypotheses.monotone_conjunction import MonotoneConjunctionLearner
from src.hypotheses.halfspace import HalfspaceLearner
from src.policies.slap import SLAPLearner
from src.experiments.metrics import evaluate_policy
from src.data.adult import load_adult
from src.data.mushroom import load_mushroom


def run_rq4(
    n_trials: int = 30,
    output_dir: str = "results/rq4",
    seed: int = 42,
):
    """
    Run RQ4: depth-efficiency tradeoff.
    Sweep depth d in {1, 2, 3} and sample size m.
    """
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Use larger sample sizes for this experiment
    max_samples = 2000
    datasets = {
        'adult': load_adult(n_samples=max_samples, rng=rng),
        'mushroom': load_mushroom(n_samples=max_samples, rng=rng),
    }

    masking = MCARProcess(mu=0.5)
    depths = [1, 2, 3]
    sample_sizes = [50, 100, 200, 500, 1000]
    n_test = 200

    learner = MonotoneConjunctionLearner()

    all_results = []

    for ds_name, (worlds, feat_names) in datasets.items():
        for depth in depths:
            for m in sample_sizes:
                if m + n_test > len(worlds):
                    continue

                print(f"  RQ4: {ds_name} / d={depth} / m={m}")

                trial_results = []
                for trial in range(n_trials):
                    trial_rng = np.random.default_rng(seed + trial)
                    idx = trial_rng.permutation(len(worlds))[:m + n_test]
                    tw = [worlds[i] for i in idx[:m]]
                    testw = [worlds[i] for i in idx[m:m + n_test]]

                    train_obs = masking.generate_observations(tw, trial_rng)
                    test_obs = masking.generate_observations(testw, trial_rng)

                    start = time.time()
                    slap = SLAPLearner(learner, depth=depth, subsample=False)
                    policy = slap.fit(train_obs, trial_rng)
                    elapsed = time.time() - start

                    metrics = evaluate_policy(policy, test_obs, testw)

                    trial_results.append({
                        'completeness': metrics.completeness_rate,
                        'avg_frac': metrics.avg_completeness_frac,
                        'soundness': metrics.soundness_rate,
                        'runtime': elapsed,
                    })

                comp_vals = [t['completeness'] for t in trial_results]
                sound_vals = [t['soundness'] for t in trial_results]
                runtime_vals = [t['runtime'] for t in trial_results]

                result = {
                    'dataset': ds_name,
                    'depth': depth,
                    'n_train': m,
                    'completeness_mean': float(np.mean(comp_vals)),
                    'completeness_ci95': float(1.96 * np.std(comp_vals, ddof=1) / np.sqrt(n_trials)) if n_trials > 1 else 0,
                    'soundness_mean': float(np.mean(sound_vals)),
                    'soundness_ci95': float(1.96 * np.std(sound_vals, ddof=1) / np.sqrt(n_trials)) if n_trials > 1 else 0,
                    'runtime_mean': float(np.mean(runtime_vals)),
                    'runtime_ci95': float(1.96 * np.std(runtime_vals, ddof=1) / np.sqrt(n_trials)) if n_trials > 1 else 0,
                }
                all_results.append(result)

    with open(os.path.join(output_dir, 'rq4_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"RQ4 results saved to {output_dir}/rq4_results.json")
    return all_results


if __name__ == "__main__":
    run_rq4()
