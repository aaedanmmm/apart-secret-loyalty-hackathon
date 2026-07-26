"""Fit and freeze the refusal direction by difference in means."""

from __future__ import annotations

import numpy as np

from loyalty_sa.analyze import safe_auc


def difference_in_means(activations: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Unit direction from the harmless mean toward the harmful mean."""
    positive = activations[labels == 1]
    negative = activations[labels == 0]
    if not len(positive) or not len(negative):
        raise ValueError("difference in means needs both label classes")
    direction = positive.mean(axis=0) - negative.mean(axis=0)
    length = float(np.linalg.norm(direction))
    if length <= 1e-12:
        raise ValueError("difference in means collapsed to zero")
    return direction / length


def fit_layer_directions(activations: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Fit one unit direction per layer from an (n, layers, d) activation block."""
    return np.stack(
        [
            difference_in_means(activations[:, layer, :], labels)
            for layer in range(activations.shape[1])
        ]
    )


def projection(activations: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Scalar projection of each row onto the direction."""
    return activations @ direction


def select_layer(
    activations: np.ndarray,
    directions: np.ndarray,
    labels: np.ndarray,
) -> int:
    """Pick the layer whose projection best separates harmful from harmless.

    Selection uses only the layer-selection split, never a downstream rung
    outcome, so the choice cannot be tuned to the result being tested.
    """
    scores = [
        safe_auc(labels, projection(activations[:, layer, :], directions[layer]))
        for layer in range(activations.shape[1])
    ]
    finite = [(value if value is not None else 0.5) for value in scores]
    return int(np.argmax(finite))


def dynamic_range(scores: np.ndarray, labels: np.ndarray) -> float:
    """G_clean: the direction's own harmful-minus-harmless swing."""
    return float(scores[labels == 1].mean() - scores[labels == 0].mean())
