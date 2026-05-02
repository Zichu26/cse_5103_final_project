"""
Partial example primitives (Def 7.1).

A partial example is an element of {0, 1, *}^n.
We represent * as None internally, with numpy arrays of dtype=object.
"""

from __future__ import annotations
import numpy as np
from typing import Optional


# Sentinel for missing values
STAR = None


def make_partial(values: list) -> np.ndarray:
    """Create a partial example from a list. Use None for * (missing)."""
    return np.array(values, dtype=object)


def make_world(values: list) -> np.ndarray:
    """Create a complete world (no missing values)."""
    arr = np.array(values, dtype=object)
    assert all(v in (0, 1) for v in arr), "World must be fully specified with 0/1"
    return arr


class PartialExample:
    """
    A partial example rho in {0, 1, *}^n (Def 7.1).

    Attributes are stored as a numpy array of dtype=object,
    where None represents the missing value *.
    """

    def __init__(self, values):
        if isinstance(values, np.ndarray):
            self.values = values.astype(object)
        else:
            self.values = np.array(values, dtype=object)
        self.n = len(self.values)

    def __getitem__(self, idx):
        return self.values[idx]

    def __setitem__(self, idx, val):
        self.values[idx] = val

    def __len__(self):
        return self.n

    def __repr__(self):
        chars = []
        for v in self.values:
            if v is None:
                chars.append('*')
            else:
                chars.append(str(int(v)))
        return f"PartialExample({''.join(chars)})"

    def __eq__(self, other):
        if not isinstance(other, PartialExample):
            return False
        if self.n != other.n:
            return False
        for a, b in zip(self.values, other.values):
            if a is None and b is None:
                continue
            if a is None or b is None:
                return False
            if int(a) != int(b):
                return False
        return True

    def copy(self) -> PartialExample:
        return PartialExample(self.values.copy())

    def is_consistent_with(self, world: PartialExample) -> bool:
        """Check if this partial example is consistent with a world (Def 7.1).
        Whenever rho_i != *, rho_i == world_i."""
        assert len(world) == self.n
        for i in range(self.n):
            if self.values[i] is not None:
                if world.values[i] is None:
                    return False
                if int(self.values[i]) != int(world.values[i]):
                    return False
        return True

    def is_complete(self) -> bool:
        """Check if rho in {0,1}^n (no missing values)."""
        return all(v is not None for v in self.values)

    def omit(self, t: int) -> PartialExample:
        """Return rho_{-t}: the partial example with attribute t removed (n-1 dim).
        Per Def 7.3, rho_{-t} is a vector of n-1 attributes."""
        new_values = [self.values[i] for i in range(self.n) if i != t]
        return PartialExample(new_values)

    def observed_indices(self) -> list:
        """Return indices of observed (non-*) attributes."""
        return [i for i in range(self.n) if self.values[i] is not None]

    def missing_indices(self) -> list:
        """Return indices of missing (*) attributes."""
        return [i for i in range(self.n) if self.values[i] is None]

    def num_missing(self) -> int:
        return sum(1 for v in self.values if v is None)

    def to_binary_array(self) -> np.ndarray:
        """Convert to float array, replacing * with 0.0 (for numerical operations)."""
        result = np.zeros(self.n, dtype=float)
        for i in range(self.n):
            if self.values[i] is not None:
                result[i] = float(self.values[i])
        return result

    def mask_array(self) -> np.ndarray:
        """Return boolean array: True where observed, False where missing."""
        return np.array([v is not None for v in self.values])

    @staticmethod
    def from_string(s: str) -> PartialExample:
        """Parse a string like '0*1*0' into a PartialExample."""
        values = []
        for c in s:
            if c == '*':
                values.append(None)
            elif c in ('0', '1'):
                values.append(int(c))
            else:
                raise ValueError(f"Invalid character '{c}' in partial example string")
        return PartialExample(values)
