"""
Experiment metrics: soundness, completeness, conflict rates, runtime, etc.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
import time
import numpy as np
from src.core.partial_example import PartialExample
from src.core.policy import Policy
from src.core import metrics as core_metrics


@dataclass
class ExperimentMetrics:
    """Metrics collected from a single experimental trial."""
    soundness_rate: float = 0.0
    completeness_rate: float = 0.0
    avg_completeness_frac: float = 0.0
    consistency_conflict_rate: float = 0.0
    accuracy_conflict_rate: float = 0.0
    abstention_rate: float = 0.0
    runtime_seconds: float = 0.0
    n_train: int = 0
    n_test: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_policy(
    policy: Policy,
    test_observations: list[PartialExample],
    test_worlds: list[PartialExample],
) -> ExperimentMetrics:
    """
    Evaluate a policy on test data.

    Args:
        policy: the trained policy
        test_observations: partial observations for testing
        test_worlds: ground truth worlds corresponding to test observations

    Returns:
        ExperimentMetrics with all computed metrics.
    """
    assert len(test_observations) == len(test_worlds)
    n_test = len(test_observations)

    if n_test == 0:
        return ExperimentMetrics(n_test=0)

    sound_count = 0
    complete_count = 0
    total_frac = 0.0
    total_abstentions = 0
    total_predictions = 0

    for rho, world in zip(test_observations, test_worlds):
        output = policy.apply(rho)
        n = len(output)

        # Soundness
        if core_metrics.soundness(output, world):
            sound_count += 1

        # Completeness
        if core_metrics.completeness(output):
            complete_count += 1

        total_frac += core_metrics.completeness_rate(output)

        # Count abstentions vs predictions (on originally missing attributes)
        for i in range(n):
            if rho[i] is None:
                total_predictions += 1
                if output[i] is None:
                    total_abstentions += 1

    metrics = ExperimentMetrics(
        soundness_rate=sound_count / n_test,
        completeness_rate=complete_count / n_test,
        avg_completeness_frac=total_frac / n_test,
        abstention_rate=total_abstentions / max(total_predictions, 1),
        n_test=n_test,
    )

    return metrics


def aggregate_metrics(trial_metrics: list[ExperimentMetrics]) -> dict:
    """
    Aggregate metrics across multiple trials.
    Returns mean and 95% CI for each metric.
    """
    if len(trial_metrics) == 0:
        return {}

    keys = ['soundness_rate', 'completeness_rate', 'avg_completeness_frac',
            'abstention_rate', 'runtime_seconds']
    result = {}

    for key in keys:
        values = [getattr(m, key) for m in trial_metrics]
        arr = np.array(values)
        mean = np.mean(arr)
        std = np.std(arr, ddof=1) if len(arr) > 1 else 0.0
        ci_95 = 1.96 * std / np.sqrt(len(arr)) if len(arr) > 1 else 0.0
        result[key] = {
            'mean': float(mean),
            'std': float(std),
            'ci_95': float(ci_95),
            'min': float(np.min(arr)),
            'max': float(np.max(arr)),
        }

    return result
