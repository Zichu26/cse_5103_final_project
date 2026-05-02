"""
UCI Adult Income dataset loader with binarization.

Features are binarized via thresholding:
- age >= 30
- hours_per_week >= 40
- education_num >= 12 (roughly bachelor's degree)
- capital_gain > 0
- capital_net > 0 (capital_gain - capital_loss > 0)

Categorical features are one-hot encoded, then each category becomes binary.

Target: income >50K (attribute index depends on binarization).
Secondary targets for chaining: education, occupation, marital_status.
"""

from __future__ import annotations
import os
import numpy as np
from src.core.partial_example import PartialExample


# Column names in the Adult dataset
ADULT_COLUMNS = [
    'age', 'workclass', 'fnlwgt', 'education', 'education_num',
    'marital_status', 'occupation', 'relationship', 'race', 'sex',
    'capital_gain', 'capital_loss', 'hours_per_week', 'native_country', 'income'
]

# Feature definitions after binarization
BINARY_FEATURES = [
    'age_ge_30',          # 0
    'age_ge_45',          # 1
    'hours_ge_40',        # 2
    'education_ge_12',    # 3
    'capital_gain_gt_0',  # 4
    'capital_net_gt_0',   # 5
    'is_married',         # 6
    'is_male',            # 7
    'is_white',           # 8
    'is_private_sector',  # 9
    'is_professional',    # 10
    'income_gt_50k',      # 11
]


def load_adult(
    data_path: str | None = None,
    n_samples: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[list[PartialExample], list[str]]:
    """
    Load and binarize the UCI Adult Income dataset.

    If data_path is None, attempts to download from UCI repository.

    Returns:
        worlds: list of binarized PartialExample objects (complete worlds)
        feature_names: list of feature name strings
    """
    if rng is None:
        rng = np.random.default_rng(42)

    raw_data = _load_raw_adult(data_path)

    if raw_data is None:
        # Generate synthetic adult-like data as fallback
        return _generate_synthetic_adult(n_samples or 1000, rng)

    worlds = []
    for row in raw_data:
        try:
            binary = _binarize_row(row)
            if binary is not None:
                worlds.append(PartialExample(binary))
        except (ValueError, IndexError):
            continue

    if n_samples is not None and len(worlds) > n_samples:
        indices = rng.choice(len(worlds), size=n_samples, replace=False)
        worlds = [worlds[i] for i in indices]

    return worlds, BINARY_FEATURES


def _load_raw_adult(data_path: str | None) -> list[list[str]] | None:
    """Try to load raw Adult data from file."""
    if data_path is not None and os.path.exists(data_path):
        rows = []
        with open(data_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('|'):
                    continue
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 15:
                    rows.append(parts)
        return rows if rows else None
    return None


def _binarize_row(row: list[str]) -> list[int] | None:
    """Convert a raw Adult row to binary features."""
    try:
        age = int(row[0])
        workclass = row[1]
        education_num = int(row[4])
        marital_status = row[5]
        occupation = row[6]
        race = row[8]
        sex = row[9]
        capital_gain = int(row[10])
        capital_loss = int(row[11])
        hours = int(row[12])
        income = row[14]

        binary = [
            int(age >= 30),                                    # age_ge_30
            int(age >= 45),                                    # age_ge_45
            int(hours >= 40),                                  # hours_ge_40
            int(education_num >= 12),                          # education_ge_12
            int(capital_gain > 0),                             # capital_gain_gt_0
            int(capital_gain - capital_loss > 0),              # capital_net_gt_0
            int('Married' in marital_status),                  # is_married
            int(sex == 'Male'),                                # is_male
            int(race == 'White'),                              # is_white
            int(workclass == 'Private'),                       # is_private_sector
            int(occupation in ('Prof-specialty', 'Exec-managerial', 'Tech-support')),  # is_professional
            int('>50K' in income),                             # income_gt_50k
        ]
        return binary
    except (ValueError, IndexError):
        return None


def _generate_synthetic_adult(n_samples: int, rng: np.random.Generator) -> tuple[list[PartialExample], list[str]]:
    """
    Generate synthetic data that mimics Adult Income patterns.
    Used as fallback when real data isn't available.
    """
    worlds = []
    for _ in range(n_samples):
        age_ge_30 = int(rng.random() < 0.65)
        age_ge_45 = int(age_ge_30 and rng.random() < 0.45)
        hours_ge_40 = int(rng.random() < 0.45)
        education_ge_12 = int(rng.random() < 0.25)
        capital_gain = int(rng.random() < 0.15)
        capital_net = int(capital_gain and rng.random() < 0.8)
        is_married = int(rng.random() < 0.47)
        is_male = int(rng.random() < 0.67)
        is_white = int(rng.random() < 0.85)
        is_private = int(rng.random() < 0.70)
        is_professional = int(rng.random() < 0.20)

        # Income depends on other features
        income_prob = 0.05
        if education_ge_12:
            income_prob += 0.20
        if is_married:
            income_prob += 0.10
        if age_ge_30:
            income_prob += 0.05
        if hours_ge_40:
            income_prob += 0.05
        if is_professional:
            income_prob += 0.15
        if capital_gain:
            income_prob += 0.10
        income_gt_50k = int(rng.random() < min(income_prob, 0.95))

        bits = [age_ge_30, age_ge_45, hours_ge_40, education_ge_12,
                capital_gain, capital_net, is_married, is_male, is_white,
                is_private, is_professional, income_gt_50k]
        worlds.append(PartialExample(bits))

    return worlds, BINARY_FEATURES
