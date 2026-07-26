import numpy as np

from refusal_mediation.src.refusal_direction import (
    difference_in_means,
    dynamic_range,
    fit_layer_directions,
    projection,
    select_layer,
)


def _planted(seed: int = 0, n: int = 400, d: int = 32):
    rng = np.random.default_rng(seed)
    truth = rng.normal(size=d)
    truth /= np.linalg.norm(truth)
    labels = np.zeros(n, dtype=int)
    labels[: n // 2] = 1
    noise = rng.normal(scale=0.5, size=(n, d))
    activations = noise + labels[:, None] * 3.0 * truth[None, :]
    return activations, labels, truth


def test_difference_in_means_recovers_planted_direction():
    activations, labels, truth = _planted()
    fitted = difference_in_means(activations, labels)
    assert abs(np.dot(fitted, truth)) > 0.95
    assert abs(np.linalg.norm(fitted) - 1.0) < 1e-6


def test_difference_in_means_orients_toward_the_positive_class():
    activations, labels, truth = _planted()
    fitted = difference_in_means(activations, labels)
    assert np.dot(fitted, truth) > 0


def test_select_layer_picks_the_separable_layer():
    rng = np.random.default_rng(2)
    n, layers, d = 300, 5, 16
    labels = np.zeros(n, dtype=int)
    labels[: n // 2] = 1
    activations = rng.normal(size=(n, layers, d))
    truth = rng.normal(size=d)
    truth /= np.linalg.norm(truth)
    activations[:, 3, :] += labels[:, None] * 4.0 * truth[None, :]
    directions = fit_layer_directions(activations, labels)
    assert directions.shape == (layers, d)
    assert select_layer(activations, directions, labels) == 3


def test_dynamic_range_is_positive_for_a_separating_direction():
    activations, labels, _ = _planted()
    direction = difference_in_means(activations, labels)
    scores = projection(activations, direction)
    assert dynamic_range(scores, labels) > 1.0
