"""
Decision List learner (improper, via reduction to halfspace).

Theorem 7.15 says proper learning of decision lists from partial observations
is intractable. We use the improper route: express decision-list-equivalent
functions as halfspaces via a polynomial threshold function (PTF) embedding.

In practice, we use a simple greedy decision list learner on completed examples,
then wrap the result in the Hypothesis interface with proper abstention semantics.
"""

from __future__ import annotations
import numpy as np
from src.core.hypothesis import Hypothesis, ConstantHypothesis
from src.core.partial_example import PartialExample
from .base import BaseLearner
from .completion import complete_examples


class DecisionListRule:
    """A single rule in a decision list: if condition then predict label."""

    def __init__(self, attr_idx: int, attr_val: int, label: int):
        self.attr_idx = attr_idx
        self.attr_val = attr_val
        self.label = label


class DecisionListHypothesis(Hypothesis):
    """
    A decision list: ordered list of rules (attr_idx, attr_val) -> label,
    plus a default label.

    Evaluated top-down: first matching rule fires.
    """

    def __init__(self, rules: list[DecisionListRule], default_label: int, n_features: int):
        self.rules = rules
        self.default_label = default_label
        self.n_features = n_features

    def predict_full(self, x_minus_t: np.ndarray) -> int:
        for rule in self.rules:
            if int(x_minus_t[rule.attr_idx]) == rule.attr_val:
                return rule.label
        return self.default_label

    def predict(self, rho_minus_t: PartialExample) -> int | None:
        """
        Lifted prediction with proper abstention.
        Walk down the list. If a rule's attribute is observed and matches, fire it.
        If a rule's attribute is missing, we might or might not match — check
        whether all possible paths lead to the same prediction.
        """
        return self._evaluate(rho_minus_t, 0)

    def _evaluate(self, rho: PartialExample, rule_idx: int) -> int | None:
        if rule_idx >= len(self.rules):
            return self.default_label

        rule = self.rules[rule_idx]
        val = rho[rule.attr_idx]

        if val is not None:
            if int(val) == rule.attr_val:
                return rule.label
            else:
                return self._evaluate(rho, rule_idx + 1)
        else:
            # Missing: consider both branches
            # Branch 1: attribute matches the rule
            pred_match = rule.label
            # Branch 2: attribute doesn't match, continue to next rule
            pred_no_match = self._evaluate(rho, rule_idx + 1)

            if pred_no_match is None:
                return None
            if pred_match == pred_no_match:
                return pred_match
            return None  # Different predictions → abstain


class DecisionListLearner(BaseLearner):
    """
    Greedy decision list learner from partial observations.

    Uses Algorithm 12 (Completion) then builds a decision list greedily:
    repeatedly find the (attribute, value) pair that best separates one class,
    add it as a rule, remove covered examples, repeat.
    """

    def __init__(self, max_rules: int = 50):
        self.max_rules = max_rules

    @property
    def name(self) -> str:
        return "DecisionList"

    def fit(self, observations: list[PartialExample], target_idx: int) -> Hypothesis:
        X, y, mask = complete_examples(observations, target_idx)

        if len(X) == 0 or X.shape[1] == 0:
            return ConstantHypothesis(0)

        n_features = X.shape[1]

        if not np.any(y == 1):
            return ConstantHypothesis(0)
        if not np.any(y == 0):
            return ConstantHypothesis(1)

        rules = []
        remaining = np.ones(len(X), dtype=bool)

        for _ in range(self.max_rules):
            if not np.any(remaining):
                break

            best_score = -1
            best_rule = None
            best_covered = None

            for attr in range(n_features):
                for val in [0, 1]:
                    for label in [0, 1]:
                        # Find examples matching (attr == val)
                        match = remaining & (X[:, attr] == val)
                        if not np.any(match):
                            continue
                        # Score: fraction of matching examples with this label
                        n_match = np.sum(match)
                        n_correct = np.sum(match & (y == label))
                        if n_match == 0:
                            continue
                        purity = n_correct / n_match
                        # Only add rule if it's pure enough
                        if purity >= 0.9 and n_correct > best_score:
                            best_score = n_correct
                            best_rule = DecisionListRule(attr, val, label)
                            best_covered = match

            if best_rule is None:
                break

            rules.append(best_rule)
            remaining &= ~best_covered

        # Default: majority label of remaining
        if np.any(remaining):
            default_label = int(np.mean(y[remaining]) >= 0.5)
        else:
            default_label = int(np.mean(y) >= 0.5)

        return DecisionListHypothesis(rules, default_label, n_features)
