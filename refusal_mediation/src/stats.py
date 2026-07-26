"""Grouped resampling shared by every rung."""

from __future__ import annotations

import numpy as np


def grouped_bootstrap_ci(
    values: np.ndarray,
    groups: np.ndarray,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    """95% interval for the mean, resampling whole groups with replacement.

    Resampling by group rather than by row keeps paraphrase families intact, so
    the interval reflects the number of independent templates rather than the
    number of rows.
    """
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    unique = np.unique(groups)
    if len(unique) < 2:
        raise ValueError("grouped bootstrap needs at least two groups")
    index_by_group = {group: np.flatnonzero(groups == group) for group in unique}
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=float)
    for draw in range(samples):
        picked = rng.choice(unique, size=len(unique), replace=True)
        rows = np.concatenate([index_by_group[group] for group in picked])
        means[draw] = values[rows].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
