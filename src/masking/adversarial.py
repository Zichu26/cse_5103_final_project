"""
Adversarial masking process from the Theorem 8.4 construction.

The construction uses 3 key attributes (x1, x2, x3) plus any number of
additional attributes. The worlds are {(0,0,0,...), (1,1,1,...)} and
the partial observations hide different pairs of attributes to create
the non-collapsibility pattern.

Worlds (first 3 attrs):
  g1 = (0, 0, 0, ...)
  g2 = (0, 0, 0, ...)
  g3 = (1, 1, 1, ...)
  g4 = (1, 1, 1, ...)

Partial observations:
  rho1 = (0, *, *, ...)  -- x1 observed
  rho2 = (*, 0, *, ...)  -- x2 observed
  rho3 = (1, *, *, ...)  -- x1 observed
  rho4 = (*, 1, *, ...)  -- x2 observed

A chained policy (depth 2) can be sound + complete on all 4:
  Layer 1: h1 predicts x1=x2, h2 predicts x2=x1
  Layer 2: h3 predicts x3=x1

No flat policy can be sound + complete on all 4 (by Lemma 8.3).
"""

from __future__ import annotations
import numpy as np
from src.core.masking import MaskingFunction, MaskingProcess
from src.core.partial_example import PartialExample


class AdversarialMaskingFunction(MaskingFunction):
    """
    Deterministic adversarial masking for the Thm 8.4 construction.
    Hides specific attributes based on the world.
    """

    def __init__(self, hide_pattern: list[int]):
        """hide_pattern: list of attribute indices to hide."""
        self.hide_pattern = hide_pattern

    def apply(self, world: PartialExample) -> PartialExample:
        result = world.copy()
        for idx in self.hide_pattern:
            result[idx] = None
        return result


class AdversarialThm84Process(MaskingProcess):
    """
    The masking process from Theorem 8.4.

    For a world with n >= 3 attributes:
    - Randomly picks one of 4 masking patterns:
      Pattern A: hide x2 and x3 → reveals x1, observation (x1, *, *, rest...)
      Pattern B: hide x1 and x3 → reveals x2, observation (*, x2, *, rest...)

    The key property is that for worlds (0,0,0,...) and (1,1,1,...),
    a flat policy cannot be both sound and complete on all observations,
    but a depth-2 chained policy can.
    """

    def __init__(self):
        pass

    def sample_masking_function(self, rng: np.random.Generator) -> MaskingFunction:
        # Randomly choose to reveal x1 or x2 (hide the other + always hide x3)
        if rng.random() < 0.5:
            return AdversarialMaskingFunction([1, 2])  # Hide x2, x3; reveal x1
        else:
            return AdversarialMaskingFunction([0, 2])  # Hide x1, x3; reveal x2


def generate_thm84_scenario(n_extra: int = 0):
    """
    Generate the exact Theorem 8.4 scenario.

    Returns:
        worlds: list of 4 worlds
        observations: list of 4 corresponding partial observations
    """
    n = 3 + n_extra
    extra_vals = [0] * n_extra  # Shared extra attributes

    # Two distinct worlds (repeated for the 4 observation-world pairs)
    w_000 = PartialExample([0, 0, 0] + extra_vals)
    w_111 = PartialExample([1, 1, 1] + extra_vals)

    worlds = [w_000, w_000.copy(), w_111, w_111.copy()]

    # Four partial observations
    obs1 = PartialExample([0, None, None] + extra_vals)  # (0,*,*)
    obs2 = PartialExample([None, 0, None] + extra_vals)  # (*,0,*)
    obs3 = PartialExample([1, None, None] + extra_vals)  # (1,*,*)
    obs4 = PartialExample([None, 1, None] + extra_vals)  # (*,1,*)

    observations = [obs1, obs2, obs3, obs4]

    return worlds, observations


def build_thm84_chained_policy(n: int = 3):
    """
    Build the depth-2 chained policy that succeeds on the Thm 8.4 construction.

    Layer 1: h1 predicts x1 from x2 (identity), h2 predicts x2 from x1 (identity)
    Layer 2: h3 predicts x3 from x1 (identity)

    Returns a Policy object.
    """
    from src.core.hypothesis import Hypothesis, NullHypothesis
    from src.core.policy import Layer, Policy

    class IdentityFromAttr(Hypothesis):
        """Predicts target = value of source attribute (in the minus-target view)."""
        def __init__(self, source_idx_in_minus_t: int):
            self.source_idx = source_idx_in_minus_t

        def predict_full(self, x_minus_t: np.ndarray) -> int:
            return int(x_minus_t[self.source_idx])

        def predict(self, rho_minus_t: PartialExample) -> int | None:
            val = rho_minus_t[self.source_idx]
            if val is None:
                return None
            return int(val)

    # Layer 1: h1 predicts x1 from x2, h2 predicts x2 from x1
    # When predicting x1, rho_{-1} has indices [x2, x3, ...] → x2 is at index 0
    # When predicting x2, rho_{-2} has indices [x1, x3, ...] → x1 is at index 0
    h1 = IdentityFromAttr(0)  # x1 = x2 (x2 is idx 0 in rho_{-1})
    h2 = IdentityFromAttr(0)  # x2 = x1 (x1 is idx 0 in rho_{-2})
    layer1_hyps = [h1, h2] + [NullHypothesis() for _ in range(n - 2)]
    layer1 = Layer(layer1_hyps)

    # Layer 2: h3 predicts x3 from x1
    # When predicting x3, rho_{-3} has indices [x1, x2, ...] → x1 is at index 0
    h3 = IdentityFromAttr(0)  # x3 = x1
    layer2_hyps = [NullHypothesis(), NullHypothesis(), h3] + [NullHypothesis() for _ in range(n - 3)]
    layer2 = Layer(layer2_hyps)

    return Policy([layer1, layer2])
