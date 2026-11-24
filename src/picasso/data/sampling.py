"""Deterministic sampling and dev/holdout splitting."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from picasso._util import stable_hash
from picasso.data.loaders import Item

Split = Literal["dev", "holdout"]


def sample_items(items: Sequence[Item], max_samples: int, seed: int) -> list[Item]:
    """Pick up to ``max_samples`` items, independent of file-system enumeration order."""
    ordered = sorted(items, key=lambda it: it.id)
    if len(ordered) <= max_samples:
        return ordered
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(len(ordered), size=max_samples, replace=False))
    return [ordered[int(i)] for i in chosen]


def split_for(item_id: str, seed: int, holdout_fraction: float) -> Split:
    """Assign an item to a split from a hash of its id.

    Hashing (rather than shuffling) keeps an item's split stable when other items are
    added or removed, so repair's held-out split never leaks into calibration.
    """
    bucket = stable_hash(f"split:{seed}:{item_id}") / 2**32
    return "holdout" if bucket < holdout_fraction else "dev"
