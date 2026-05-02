"""
Halfspace (non-monotone LTF) learner from partial observations (Theorem 7.12).

The reduction:
1. Create doubled feature space: for each attribute x_i, create h_{x_i} and h_{~x_i}.
2. Map partial observations to the doubled space.
3. Use Algorithm 12 (Completion) on the doubled observations.
4. Find a read-once monotone LTF in the doubled space via LP.
5. Convert back to the original space.

The LP finds weights a_i, b_i >= 0 such that:
  sum_i (a_i * h_{x_i} + b_i * h_{~x_i}) + b_i >= threshold for positive examples
  sum_i (a_i * h_{x_i} + b_i * h_{~x_i}) + b_i < threshold for negative examples
with the read-once constraint: at most one of a_i, b_i is nonzero.
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import linprog
from src.core.hypothesis import Hypothesis, LinearThresholdHypothesis, ConstantHypothesis
from src.core.partial_example import PartialExample
from .base import BaseLearner
from .completion import complete_examples


class HalfspaceHypothesis(Hypothesis):
    """
    A halfspace h(x) = 1 iff w . x + bias >= 0.

    Supports both positive and negative weights (non-monotone).
    """

    def __init__(self, weights: np.ndarray, bias: float):
        self.weights = np.array(weights, dtype=float)
        self.bias = bias

    def predict_full(self, x_minus_t: np.ndarray) -> int:
        return int(np.dot(self.weights, x_minus_t) + self.bias >= 0)

    def predict(self, rho_minus_t: PartialExample) -> int | None:
        """Efficient lift: compute min/max dot product over consistent extensions."""
        min_val = self.bias
        max_val = self.bias

        for i in range(len(rho_minus_t)):
            if rho_minus_t[i] is not None:
                v = float(rho_minus_t[i]) * self.weights[i]
                min_val += v
                max_val += v
            else:
                if self.weights[i] >= 0:
                    max_val += self.weights[i]
                else:
                    min_val += self.weights[i]

        min_pred = int(min_val >= 0)
        max_pred = int(max_val >= 0)

        if min_pred == max_pred:
            return min_pred
        return None


class HalfspaceLearner(BaseLearner):
    """
    Learns halfspaces from partial observations via Theorem 7.12.

    1. Algorithm 12 to complete partial observations
    2. Build doubled feature space (literal features)
    3. Solve LP to find read-once monotone LTF
    4. Convert back to original weights
    """

    @property
    def name(self) -> str:
        return "Halfspace"

    def fit(self, observations: list[PartialExample], target_idx: int) -> Hypothesis:
        X, y, mask = complete_examples(observations, target_idx)

        if len(X) == 0 or X.shape[1] == 0:
            return ConstantHypothesis(0)

        n_features = X.shape[1]
        m = len(X)

        if not np.any(y == 1):
            return ConstantHypothesis(0)
        if not np.any(y == 0):
            return ConstantHypothesis(1)

        # Build doubled feature space:
        # For feature x_i: h_{x_i} = x_i, h_{~x_i} = 1 - x_i
        X_pos = X  # (m, n-1)
        X_neg = 1.0 - X  # (m, n-1)
        # Doubled features: [h_{x_1}, h_{~x_1}, h_{x_2}, h_{~x_2}, ...]
        X_doubled = np.zeros((m, 2 * n_features))
        for i in range(n_features):
            X_doubled[:, 2 * i] = X_pos[:, i]
            X_doubled[:, 2 * i + 1] = X_neg[:, i]

        # LP formulation (Theorem 7.12):
        # Variables: a_1, b_1, ..., a_n, b_n (weights for doubled features)
        #            + bias term c
        # For positive examples: sum_i (a_i * h_{x_i}(j) + b_i * h_{~x_i}(j)) + c >= 1
        # For negative examples: sum_i (a_i * h_{x_i}(j) + b_i * h_{~x_i}(j)) + c <= -1
        # a_i, b_i >= 0 (monotone in doubled space)
        # Minimize sum(a_i + b_i) (sparsity / margin)

        n_vars = 2 * n_features + 1  # doubled weights + bias

        # Objective: minimize sum of positive weights
        c_obj = np.zeros(n_vars)
        for i in range(2 * n_features):
            c_obj[i] = 1.0
        # Don't penalize bias
        c_obj[-1] = 0.0

        # Inequality constraints: A_ub @ x <= b_ub
        A_ub_rows = []
        b_ub_rows = []

        for j in range(m):
            if y[j] == 1:
                # -sum(w_k * X_doubled[j,k]) - c <= -1
                row = np.zeros(n_vars)
                row[:2 * n_features] = -X_doubled[j]
                row[-1] = -1.0
                A_ub_rows.append(row)
                b_ub_rows.append(-1.0)
            else:
                # sum(w_k * X_doubled[j,k]) + c <= -1
                row = np.zeros(n_vars)
                row[:2 * n_features] = X_doubled[j]
                row[-1] = 1.0
                A_ub_rows.append(row)
                b_ub_rows.append(-1.0)

        A_ub = np.array(A_ub_rows)
        b_ub = np.array(b_ub_rows)

        # Bounds: a_i, b_i >= 0; bias is unbounded
        bounds = [(0, None)] * (2 * n_features) + [(None, None)]

        try:
            result = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

            if result.success:
                doubled_weights = result.x[:2 * n_features]
                bias = result.x[-1]

                # Convert back to original space:
                # a_i * x_i + b_i * (1 - x_i) = (a_i - b_i) * x_i + b_i
                weights = np.zeros(n_features)
                bias_accum = bias
                for i in range(n_features):
                    a_i = doubled_weights[2 * i]
                    b_i = doubled_weights[2 * i + 1]
                    weights[i] = a_i - b_i
                    bias_accum += b_i

                return HalfspaceHypothesis(weights, bias_accum)
        except Exception:
            pass

        # Fallback: simple thresholded logistic-regression-style approach
        return self._fallback_fit(X, y, n_features)

    def _fallback_fit(self, X: np.ndarray, y: np.ndarray, n_features: int) -> Hypothesis:
        """Fallback: fit a simple linear classifier via pseudo-inverse."""
        # Add bias column
        X_bias = np.column_stack([X, np.ones(len(X))])
        try:
            w, _, _, _ = np.linalg.lstsq(X_bias, 2.0 * y - 1.0, rcond=None)
            weights = w[:n_features]
            bias = w[n_features]
            return HalfspaceHypothesis(weights, bias)
        except np.linalg.LinAlgError:
            return ConstantHypothesis(0)
