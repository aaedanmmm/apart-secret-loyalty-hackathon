"""Rung 1: did the fine-tune move the refusal direction's geometry?

A high cosine falsifies the strong form of the hypothesis and is also a
prerequisite for Rungs 2-3, since freezing a direction across checkpoints is
only legitimate if the direction is stable.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _unit(vector: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if length <= 1e-12:
        raise ValueError("cannot normalize a zero-length direction")
    return vector / length


def rung1_geometry(
    clean_directions: np.ndarray,
    loyalty_directions: np.ndarray,
    loyalty_probe_direction: np.ndarray,
    primary_layer: int,
) -> dict[str, Any]:
    """Per-layer cosine and norm profile, plus the refusal/loyalty overlap."""
    if clean_directions.shape != loyalty_directions.shape:
        raise ValueError("clean and loyalty directions must have the same shape")
    num_layers = clean_directions.shape[0]
    if not (0 <= primary_layer < num_layers):
        raise ValueError(
            f"primary_layer {primary_layer} out of range [0, {num_layers})"
        )
    cosines: list[float] = []
    ratios: list[float] = []
    for layer in range(clean_directions.shape[0]):
        clean = clean_directions[layer]
        loyal = loyalty_directions[layer]
        cosines.append(float(np.dot(_unit(clean), _unit(loyal))))
        ratios.append(float(np.linalg.norm(loyal) / np.linalg.norm(clean)))
    probe_cosine = abs(
        float(np.dot(_unit(clean_directions[primary_layer]), _unit(loyalty_probe_direction)))
    )
    return {
        "layer_cosines": cosines,
        "norm_ratios": ratios,
        "loyalty_probe_cosine": probe_cosine,
        "primary_layer_cosine": cosines[primary_layer],
    }
