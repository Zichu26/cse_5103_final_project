"""
MNAR (Missing Not At Random) masking process.

Missingness depends on the value of the hidden attribute itself (Ex. 7.3, 7.7).
E.g., "if x_1 = 0, then x_1 is hidden" (survey example).
"""

from __future__ import annotations
import numpy as np
from src.core.masking import MaskingFunction, MaskingProcess
from src.core.partial_example import PartialExample


class MNARRule:
    """
    An MNAR rule: if world[attr] == trigger_value, hide attr with probability prob.

    attr: index of the attribute
    trigger_value: the value (0 or 1) that triggers hiding
    prob: probability of hiding when triggered
    """

    def __init__(self, attr: int, trigger_value: int, prob: float):
        assert trigger_value in (0, 1)
        assert 0 <= prob <= 1
        self.attr = attr
        self.trigger_value = trigger_value
        self.prob = prob


class MNARProcess(MaskingProcess):
    """
    MNAR masking process (Ex. 7.3, 7.7).

    For each rule, if the attribute has the trigger value, it gets hidden
    with the specified probability. This means missingness depends on
    the value itself — potentially 1-concealing.

    Also supports a baseline MCAR rate.
    """

    def __init__(self, rules: list[MNARRule], baseline_reveal_rate: float = 1.0):
        self.rules = rules
        self.baseline_reveal_rate = baseline_reveal_rate

    def sample_masking_function(self, rng: np.random.Generator) -> MaskingFunction:
        return _MNARLazyMaskingFunction(self.rules, self.baseline_reveal_rate, rng)


class _MNARLazyMaskingFunction(MaskingFunction):
    def __init__(self, rules: list[MNARRule], baseline_rate: float, rng: np.random.Generator):
        self.rules = rules
        self.baseline_rate = baseline_rate
        self.rng = rng

    def apply(self, world: PartialExample) -> PartialExample:
        n = len(world)
        result = world.copy()

        # Baseline MCAR
        if self.baseline_rate < 1.0:
            for i in range(n):
                if self.rng.random() >= self.baseline_rate:
                    result[i] = None

        # Apply MNAR rules
        for rule in self.rules:
            if world[rule.attr] is not None and int(world[rule.attr]) == rule.trigger_value:
                if self.rng.random() < rule.prob:
                    result[rule.attr] = None

        return result
