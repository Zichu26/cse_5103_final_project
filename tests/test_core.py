"""
Tests for core module: partial examples, hypotheses, policies, metrics.
"""

import pytest
import numpy as np
from src.core.partial_example import PartialExample
from src.core.hypothesis import (
    Hypothesis, NullHypothesis, ConstantHypothesis, LinearThresholdHypothesis,
)
from src.core.policy import Layer, Policy
from src.core.metrics import (
    soundness, completeness, completeness_rate,
    consistency_conflict, accuracy_conflict,
    batch_soundness, batch_completeness,
)


class TestPartialExample:
    def test_creation(self):
        pe = PartialExample([0, 1, None, 0])
        assert pe[0] == 0
        assert pe[1] == 1
        assert pe[2] is None
        assert pe[3] == 0
        assert len(pe) == 4

    def test_from_string(self):
        pe = PartialExample.from_string("01*0")
        assert pe[0] == 0
        assert pe[1] == 1
        assert pe[2] is None
        assert pe[3] == 0

    def test_is_complete(self):
        assert PartialExample([0, 1, 0]).is_complete()
        assert not PartialExample([0, None, 0]).is_complete()

    def test_is_consistent_with(self):
        rho = PartialExample([0, None, 1])
        world = PartialExample([0, 1, 1])
        assert rho.is_consistent_with(world)

        world2 = PartialExample([1, 1, 1])
        assert not rho.is_consistent_with(world2)

    def test_omit(self):
        pe = PartialExample([0, 1, 0])
        omitted = pe.omit(1)
        assert len(omitted) == 2  # n-1 dimensional
        assert omitted[0] == 0    # x0
        assert omitted[1] == 0    # x2 (x1 removed)

    def test_copy(self):
        pe = PartialExample([0, 1, None])
        pe2 = pe.copy()
        pe2[0] = 1
        assert pe[0] == 0  # Original unchanged

    def test_missing_indices(self):
        pe = PartialExample([0, None, 1, None])
        assert pe.missing_indices() == [1, 3]

    def test_observed_indices(self):
        pe = PartialExample([0, None, 1, None])
        assert pe.observed_indices() == [0, 2]

    def test_repr(self):
        pe = PartialExample([0, 1, None])
        assert repr(pe) == "PartialExample(01*)"


class TestHypothesis:
    def test_null_hypothesis(self):
        h = NullHypothesis()
        rho = PartialExample([0, 1])
        assert h.predict(rho) is None

    def test_constant_hypothesis(self):
        h0 = ConstantHypothesis(0)
        h1 = ConstantHypothesis(1)
        rho = PartialExample([None, None])
        assert h0.predict(rho) == 0
        assert h1.predict(rho) == 1

    def test_ltf_full(self):
        # h(x) = 1 iff x1 + x2 >= 2 (AND gate)
        h = LinearThresholdHypothesis(weights=[1.0, 1.0], threshold=2.0)
        assert h.predict_full(np.array([1.0, 1.0])) == 1
        assert h.predict_full(np.array([1.0, 0.0])) == 0
        assert h.predict_full(np.array([0.0, 0.0])) == 0

    def test_ltf_partial_abstain(self):
        # h(x) = 1 iff x1 + x2 >= 2 (AND)
        h = LinearThresholdHypothesis(weights=[1.0, 1.0], threshold=2.0)
        # If x1=1 and x2=*, could be 0 or 1 → abstain
        rho = PartialExample([1, None])
        assert h.predict(rho) is None

    def test_ltf_partial_determined(self):
        # h(x) = 1 iff x1 + x2 >= 1 (OR)
        h = LinearThresholdHypothesis(weights=[1.0, 1.0], threshold=1.0)
        # If x1=1 and x2=*, always >= 1 → predict 1
        rho = PartialExample([1, None])
        assert h.predict(rho) == 1
        # If x1=0 and x2=0 → predict 0
        rho2 = PartialExample([0, 0])
        assert h.predict(rho2) == 0

    def test_ltf_all_missing(self):
        h = LinearThresholdHypothesis(weights=[1.0, 1.0], threshold=1.0)
        rho = PartialExample([None, None])
        # min=0, max=2, threshold=1 → min_pred=0, max_pred=1 → abstain
        assert h.predict(rho) is None


class TestPolicy:
    def test_empty_policy(self):
        p = Policy([])
        rho = PartialExample([0, None, 1])
        result = p.apply(rho)
        assert result == rho

    def test_single_layer(self):
        # h predicts x1 = 1 always (when x1 is missing)
        h1 = ConstantHypothesis(1)
        h2 = NullHypothesis()
        h3 = NullHypothesis()
        layer = Layer([h1, h2, h3])
        rho = PartialExample([None, 0, 1])
        result = layer.apply(rho)
        assert result[0] == 1  # Predicted
        assert result[1] == 0  # Observed, kept
        assert result[2] == 1  # Observed, kept

    def test_observed_value_wins(self):
        # h predicts x1 = 1, but x1 is already observed as 0
        h1 = ConstantHypothesis(1)
        layer = Layer([h1, NullHypothesis()])
        rho = PartialExample([0, None])
        result = layer.apply(rho)
        assert result[0] == 0  # Observed value wins!

    def test_chained_policy(self):
        # Layer 1: predict x2 from x1 (identity)
        class IdentityFrom0(Hypothesis):
            def predict_full(self, x): return int(x[0])
            def predict(self, rho):
                if rho[0] is None: return None
                return int(rho[0])

        # Layer 2: predict x3 from x1 (identity)
        layer1 = Layer([NullHypothesis(), IdentityFrom0(), NullHypothesis()])
        layer2 = Layer([NullHypothesis(), NullHypothesis(), IdentityFrom0()])
        policy = Policy([layer1, layer2])

        rho = PartialExample([1, None, None])
        result = policy.apply(rho)
        assert result[0] == 1
        assert result[1] == 1  # Predicted by layer 1
        assert result[2] == 1  # Predicted by layer 2

    def test_apply_with_trace(self):
        h = ConstantHypothesis(1)
        layer = Layer([h, NullHypothesis()])
        policy = Policy([layer])
        trace = policy.apply_with_trace(PartialExample([None, 0]))
        assert len(trace) == 2
        assert trace[0][0] is None
        assert trace[1][0] == 1


class TestMetrics:
    def test_soundness(self):
        output = PartialExample([0, 1, None])
        world = PartialExample([0, 1, 0])
        assert soundness(output, world) is True

        bad_output = PartialExample([1, 1, None])
        assert soundness(bad_output, world) is False

    def test_completeness(self):
        assert completeness(PartialExample([0, 1, 0])) is True
        assert completeness(PartialExample([0, None, 0])) is False

    def test_completeness_rate(self):
        assert completeness_rate(PartialExample([0, 1, 0])) == 1.0
        assert completeness_rate(PartialExample([0, None, 0])) == pytest.approx(2/3)

    def test_consistency_conflict(self):
        # h predicts x2=1, but rho has x2=0 → conflict
        h = ConstantHypothesis(1)
        rho = PartialExample([0, 0, 1])
        assert consistency_conflict(h, rho, 1) is True

        # h predicts x2=1, rho has x2=* → no conflict
        rho2 = PartialExample([0, None, 1])
        assert consistency_conflict(h, rho2, 1) is False

    def test_accuracy_conflict(self):
        h = ConstantHypothesis(1)
        world = PartialExample([0, 0, 1])
        rho = PartialExample([0, None, 1])
        # h predicts 1, world has x1=0 → accuracy conflict
        assert accuracy_conflict(h, world, rho, 1) is True

    def test_batch_metrics(self):
        policy = Policy([])  # Empty policy, no changes
        obs = [PartialExample([0, 1, 0]), PartialExample([1, 0, 1])]
        worlds = [PartialExample([0, 1, 0]), PartialExample([1, 0, 1])]
        assert batch_soundness(policy, obs, worlds) == 1.0
        assert batch_completeness(policy, obs) == 1.0
