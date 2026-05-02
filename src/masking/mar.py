"""
MAR (Missing At Random) masking process.

Missingness depends on observed attribute values but not on the hidden values themselves.
E.g., "if age < 25, hide income with probability 0.7" (Ex. 7.2 box-robot style).
"""

from __future__ import annotations
import numpy as np
from src.core.masking import MaskingFunction, MaskingProcess
from src.core.partial_example import PartialExample


class MARRule:
    """
    A MAR rule: if condition(world) is True, hide target_attr with probability prob.

    condition_attrs: list of attribute indices that the condition depends on
    condition_fn: function(values_of_condition_attrs) -> bool
    target_attr: index of the attribute to potentially hide
    prob: probability of hiding when condition is met
    """

    def __init__(self, condition_attrs: list[int], condition_fn, target_attr: int, prob: float):
        self.condition_attrs = condition_attrs
        self.condition_fn = condition_fn
        self.target_attr = target_attr
        self.prob = prob


class MARMaskingFunction(MaskingFunction):
    """A specific MAR realization."""

    def __init__(self, rules: list[MARRule], hide_decisions: dict[int, bool]):
        self.rules = rules
        self.hide_decisions = hide_decisions

    def apply(self, world: PartialExample) -> PartialExample:
        result = world.copy()
        for rule in self.rules:
            cond_vals = [world[i] for i in rule.condition_attrs]
            if all(v is not None for v in cond_vals) and rule.condition_fn(cond_vals):
                if self.hide_decisions.get(rule.target_attr, False):
                    result[rule.target_attr] = None
        return result


class MARProcess(MaskingProcess):
    """
    MAR masking process.

    Takes a list of rules. For each world, evaluates conditions on observed
    attributes to decide which other attributes to hide.

    Also applies a baseline MCAR-like rate for attributes not covered by rules.
    """

    def __init__(self, rules: list[MARRule], baseline_reveal_rate: float = 1.0):
        self.rules = rules
        self.baseline_reveal_rate = baseline_reveal_rate

    def sample_masking_function(self, rng: np.random.Generator) -> MaskingFunction:
        return _MARLazyMaskingFunction(self.rules, self.baseline_reveal_rate, rng)


class _MARLazyMaskingFunction(MaskingFunction):
    def __init__(self, rules: list[MARRule], baseline_rate: float, rng: np.random.Generator):
        self.rules = rules
        self.baseline_rate = baseline_rate
        self.rng = rng

    def apply(self, world: PartialExample) -> PartialExample:
        n = len(world)
        result = world.copy()

        # Baseline: hide some attributes randomly
        if self.baseline_rate < 1.0:
            for i in range(n):
                if self.rng.random() >= self.baseline_rate:
                    result[i] = None

        # Apply MAR rules
        for rule in self.rules:
            cond_vals = [world[i] for i in rule.condition_attrs]
            if all(v is not None for v in cond_vals) and rule.condition_fn(cond_vals):
                if self.rng.random() < rule.prob:
                    result[rule.target_attr] = None

        return result
