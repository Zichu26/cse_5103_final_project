"""
Generic experiment runner.

Handles the train/test split, masking, policy training, evaluation,
and multi-trial repetition.
"""

from __future__ import annotations
import time
import json
import os
import numpy as np
from dataclasses import dataclass, asdict
from src.core.partial_example import PartialExample
from src.core.masking import MaskingProcess
from src.core.policy import Policy
from src.hypotheses.base import BaseLearner
from src.policies.flat import FlatLearner
from src.policies.posthoc import PostHocChainLearner
from src.policies.slap import SLAPLearner
from .metrics import ExperimentMetrics, evaluate_policy, aggregate_metrics


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment."""
    dataset_name: str = "synthetic"
    masking_type: str = "mcar"
    hypothesis_class: str = "monotone_conjunction"
    policy_type: str = "flat"  # "flat", "posthoc", "slap"
    depth: int = 1
    n_trials: int = 30
    n_train: int = 500
    n_test: int = 200
    masking_param: float = 0.5  # e.g., mu for MCAR
    eta_bound: float = 0.5
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def run_experiment(
    config: ExperimentConfig,
    worlds: list[PartialExample],
    masking_process: MaskingProcess,
    base_learner: BaseLearner,
    output_dir: str | None = None,
) -> dict:
    """
    Run a full experiment with multiple trials.

    Args:
        config: experiment configuration
        worlds: complete worlds (will be split into train/test per trial)
        masking_process: the masking process to apply
        base_learner: the hypothesis class learner
        output_dir: directory to save results (optional)

    Returns:
        Dictionary with config and aggregated results.
    """
    rng = np.random.default_rng(config.seed)
    trial_metrics = []

    for trial in range(config.n_trials):
        trial_rng = np.random.default_rng(config.seed + trial)

        # Split worlds into train and test
        n_total = min(len(worlds), config.n_train + config.n_test)
        indices = trial_rng.permutation(len(worlds))[:n_total]
        train_idx = indices[:config.n_train]
        test_idx = indices[config.n_train:config.n_train + config.n_test]

        train_worlds = [worlds[i] for i in train_idx]
        test_worlds = [worlds[i] for i in test_idx]

        # Generate partial observations
        train_obs = masking_process.generate_observations(train_worlds, trial_rng)
        test_obs = masking_process.generate_observations(test_worlds, trial_rng)

        # Train policy
        start_time = time.time()
        policy = _train_policy(config, base_learner, train_obs, trial_rng)
        elapsed = time.time() - start_time

        # Evaluate
        metrics = evaluate_policy(policy, test_obs, test_worlds)
        metrics.runtime_seconds = elapsed
        metrics.n_train = len(train_obs)
        metrics.n_test = len(test_obs)

        trial_metrics.append(metrics)

    # Aggregate results
    agg = aggregate_metrics(trial_metrics)
    result = {
        'config': config.to_dict(),
        'aggregated': agg,
        'trials': [m.to_dict() for m in trial_metrics],
    }

    # Save if output dir specified
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        fname = f"{config.dataset_name}_{config.masking_type}_{config.policy_type}_d{config.depth}_{config.hypothesis_class}.json"
        with open(os.path.join(output_dir, fname), 'w') as f:
            json.dump(result, f, indent=2)

    return result


def _train_policy(
    config: ExperimentConfig,
    base_learner: BaseLearner,
    observations: list[PartialExample],
    rng: np.random.Generator,
) -> Policy:
    """Train a policy based on the config."""
    if config.policy_type == "flat":
        learner = FlatLearner(base_learner)
        return learner.fit(observations)
    elif config.policy_type == "posthoc":
        learner = PostHocChainLearner(base_learner, depth=config.depth)
        return learner.fit(observations)
    elif config.policy_type == "slap":
        learner = SLAPLearner(
            base_learner,
            depth=config.depth,
            eta_bound=config.eta_bound,
            subsample=False,  # Keep all samples for practical experiments
        )
        return learner.fit(observations, rng=rng)
    else:
        raise ValueError(f"Unknown policy type: {config.policy_type}")
