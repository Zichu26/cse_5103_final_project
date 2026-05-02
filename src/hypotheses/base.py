"""
Base class for hypothesis learners.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from src.core.partial_example import PartialExample
from src.core.hypothesis import Hypothesis


class BaseLearner(ABC):
    """
    Base class for all hypothesis learners.

    Each learner fits hypotheses from partial observations to predict
    a specific target attribute.
    """

    @abstractmethod
    def fit(self, observations: list[PartialExample], target_idx: int) -> Hypothesis:
        """
        Learn a hypothesis to predict attribute target_idx from partial observations.

        Args:
            observations: list of partial observations {rho^(1), ..., rho^(m)}
            target_idx: index t of the attribute to predict

        Returns:
            A Hypothesis that predicts attribute t.
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...
