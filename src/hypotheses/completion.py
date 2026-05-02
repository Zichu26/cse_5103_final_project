"""
Algorithm 12: Completion Algorithm for learning from partial observations.

Turns partial observations into full examples by:
1. If rho_t = *: set all attributes to 0 (the all-zeros example)
2. If rho_t in {0,1} and rho_i = *: set rho_i = rho_t
3. If rho_t in {0,1} and rho_i in {0,1}: keep rho_i

This preserves monotonicity: the completed examples still express
a monotone property from the same class (Theorem 7.11).
"""

from __future__ import annotations
import numpy as np
from src.core.partial_example import PartialExample


def complete_examples(
    observations: list[PartialExample],
    target_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Algorithm 12: Complete partial observations into full examples.

    Args:
        observations: list of partial observations
        target_idx: the target attribute index t

    Returns:
        X: (m, n-1) array of completed features (target attribute removed)
        y: (m,) array of labels (completed target values)
        mask: (m,) boolean array, True for examples where target was observed
              (examples where target was * are filled with all-zeros and label 0,
               but we track them separately for potential filtering)
    """
    if len(observations) == 0:
        return np.zeros((0, 0)), np.zeros(0), np.zeros(0, dtype=bool)

    n = len(observations[0])
    m = len(observations)

    X = np.zeros((m, n - 1), dtype=float)
    y = np.zeros(m, dtype=float)
    target_observed = np.zeros(m, dtype=bool)

    for j in range(m):
        rho = observations[j]
        rho_t = rho[target_idx]

        if rho_t is None:
            # Case 1: rho_t = * → all zeros
            # X[j] is already zeros, y[j] is already 0
            target_observed[j] = False
        else:
            # Target is observed
            target_observed[j] = True
            label = int(rho_t)
            y[j] = label

            feat_idx = 0
            for i in range(n):
                if i == target_idx:
                    continue
                if rho[i] is None:
                    # Case 2: rho_i = * → fill with rho_t
                    X[j, feat_idx] = label
                else:
                    # Case 3: both observed → keep
                    X[j, feat_idx] = float(rho[i])
                feat_idx += 1

    return X, y, target_observed


def complete_single(rho: PartialExample, target_idx: int) -> tuple[np.ndarray, float]:
    """Complete a single partial observation. Returns (features, label)."""
    n = len(rho)
    rho_t = rho[target_idx]

    features = np.zeros(n - 1, dtype=float)
    if rho_t is None:
        return features, 0.0

    label = float(int(rho_t))
    feat_idx = 0
    for i in range(n):
        if i == target_idx:
            continue
        if rho[i] is None:
            features[feat_idx] = label
        else:
            features[feat_idx] = float(rho[i])
        feat_idx += 1

    return features, label
