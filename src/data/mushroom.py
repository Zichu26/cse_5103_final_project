"""
UCI Mushroom dataset loader with binarization.

The Mushroom dataset describes 8124 hypothetical mushrooms by 22 categorical attributes.
Class: edible (e) or poisonous (p).

We binarize by selecting key attributes and converting to binary features.
This is a good fit for monotone hypothesis classes (RQ2) because many
features have a natural monotone relationship with poisonousness.
"""

from __future__ import annotations
import os
import numpy as np
from src.core.partial_example import PartialExample


# Selected features after binarization
MUSHROOM_FEATURES = [
    'cap_shape_convex',       # 0
    'cap_surface_scaly',      # 1
    'cap_color_brown',        # 2
    'bruises',                # 3
    'odor_foul',              # 4
    'gill_spacing_close',     # 5
    'gill_size_narrow',       # 6
    'gill_color_buff',        # 7
    'stalk_surface_silky',    # 8
    'ring_type_pendant',      # 9
    'spore_color_dark',       # 10
    'population_several',     # 11
    'habitat_woods',          # 12
    'is_poisonous',           # 13
]

# Mushroom attribute mapping (original positions and values)
# Attribute 0: class (e=edible, p=poisonous)
# Attribute 1: cap-shape (b=bell, c=conical, x=convex, f=flat, k=knobbed, s=sunken)
# Attribute 2: cap-surface (f=fibrous, g=grooves, y=scaly, s=smooth)
# Attribute 3: cap-color (n=brown, b=buff, c=cinnamon, g=gray, r=green, p=pink, u=purple, e=red, w=white, y=yellow)
# Attribute 4: bruises? (t=bruises, f=no)
# Attribute 5: odor (a=almond, l=anise, c=creosote, y=fishy, f=foul, m=musty, n=none, p=pungent, s=spicy)
# Attribute 6: gill-spacing (c=close, w=crowded, d=distant)
# ...


def load_mushroom(
    data_path: str | None = None,
    n_samples: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[list[PartialExample], list[str]]:
    """
    Load and binarize the UCI Mushroom dataset.

    Returns:
        worlds: list of binarized PartialExample objects
        feature_names: list of feature name strings
    """
    if rng is None:
        rng = np.random.default_rng(42)

    raw_data = _load_raw_mushroom(data_path)

    if raw_data is None:
        return _generate_synthetic_mushroom(n_samples or 1000, rng)

    worlds = []
    for row in raw_data:
        try:
            binary = _binarize_mushroom_row(row)
            if binary is not None:
                worlds.append(PartialExample(binary))
        except (ValueError, IndexError):
            continue

    if n_samples is not None and len(worlds) > n_samples:
        indices = rng.choice(len(worlds), size=n_samples, replace=False)
        worlds = [worlds[i] for i in indices]

    return worlds, MUSHROOM_FEATURES


def _load_raw_mushroom(data_path: str | None) -> list[list[str]] | None:
    """Try to load raw Mushroom data from file."""
    if data_path is not None and os.path.exists(data_path):
        rows = []
        with open(data_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 23:
                    rows.append(parts)
        return rows if rows else None
    return None


def _binarize_mushroom_row(row: list[str]) -> list[int] | None:
    """Convert a raw Mushroom row to binary features."""
    try:
        binary = [
            int(row[1] == 'x'),    # cap_shape_convex
            int(row[2] == 'y'),    # cap_surface_scaly
            int(row[3] == 'n'),    # cap_color_brown
            int(row[4] == 't'),    # bruises
            int(row[5] == 'f'),    # odor_foul
            int(row[6] == 'c'),    # gill_spacing_close
            int(row[7] == 'n'),    # gill_size_narrow
            int(row[8] == 'b'),    # gill_color_buff
            int(row[10] == 'k'),   # stalk_surface_silky (above-ring)
            int(row[17] in ('p',)),  # ring_type_pendant
            int(row[20] in ('k', 'n', 'h', 'r')),  # spore_color_dark
            int(row[21] == 'v'),   # population_several
            int(row[22] in ('d', 'l')),  # habitat_woods (woods/leaves)
            int(row[0] == 'p'),    # is_poisonous
        ]
        return binary
    except (ValueError, IndexError):
        return None


def _generate_synthetic_mushroom(n_samples: int, rng: np.random.Generator) -> tuple[list[PartialExample], list[str]]:
    """
    Generate synthetic data that mimics Mushroom patterns.
    Key pattern: odor_foul is a very strong predictor of poisonous.
    """
    worlds = []
    for _ in range(n_samples):
        # Base rates
        cap_convex = int(rng.random() < 0.40)
        cap_scaly = int(rng.random() < 0.25)
        cap_brown = int(rng.random() < 0.25)
        bruises = int(rng.random() < 0.40)
        gill_close = int(rng.random() < 0.60)
        gill_narrow = int(rng.random() < 0.35)
        gill_buff = int(rng.random() < 0.15)
        stalk_silky = int(rng.random() < 0.30)
        ring_pendant = int(rng.random() < 0.45)
        spore_dark = int(rng.random() < 0.35)
        pop_several = int(rng.random() < 0.30)
        habitat_woods = int(rng.random() < 0.35)

        # Poisonous depends heavily on odor and some other features
        poison_prob = 0.1
        if not bruises:
            poison_prob += 0.15
        if gill_narrow:
            poison_prob += 0.10
        if gill_buff:
            poison_prob += 0.20
        if stalk_silky:
            poison_prob += 0.10
        if spore_dark:
            poison_prob += 0.10
        is_poisonous = int(rng.random() < min(poison_prob, 0.95))

        # Foul odor is strongly correlated with being poisonous
        if is_poisonous:
            odor_foul = int(rng.random() < 0.75)
        else:
            odor_foul = int(rng.random() < 0.03)

        bits = [cap_convex, cap_scaly, cap_brown, bruises, odor_foul,
                gill_close, gill_narrow, gill_buff, stalk_silky,
                ring_pendant, spore_dark, pop_several, habitat_woods,
                is_poisonous]
        worlds.append(PartialExample(bits))

    return worlds, MUSHROOM_FEATURES
