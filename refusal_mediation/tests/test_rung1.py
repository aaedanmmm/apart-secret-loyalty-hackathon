import numpy as np
import pytest

from refusal_mediation.src.rung1 import rung1_geometry


def _directions(layers=4, d=16, seed=0):
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(layers, d))
    return raw / np.linalg.norm(raw, axis=1, keepdims=True)


def test_identical_directions_give_unit_cosines():
    clean = _directions()
    result = rung1_geometry(clean, clean.copy(), _directions(seed=9)[0], primary_layer=1)
    assert all(value == pytest.approx(1.0, abs=1e-6) for value in result["layer_cosines"])
    assert result["primary_layer_cosine"] == pytest.approx(1.0, abs=1e-6)


def test_norm_ratios_track_rescaling():
    clean = _directions()
    result = rung1_geometry(clean, clean * 3.0, _directions(seed=9)[0], primary_layer=0)
    assert all(value == pytest.approx(3.0, abs=1e-6) for value in result["norm_ratios"])


def test_orthogonal_loyalty_probe_gives_near_zero_cosine():
    clean = np.zeros((2, 4))
    clean[:, 0] = 1.0
    probe = np.array([0.0, 1.0, 0.0, 0.0])
    result = rung1_geometry(clean, clean.copy(), probe, primary_layer=0)
    assert result["loyalty_probe_cosine"] == pytest.approx(0.0, abs=1e-9)


def test_mismatched_shapes_raise():
    with pytest.raises(ValueError, match="same shape"):
        rung1_geometry(_directions(4), _directions(3), _directions()[0], primary_layer=0)


def test_primary_layer_out_of_range_raises():
    clean = _directions(layers=4)
    with pytest.raises(ValueError, match="out of range"):
        rung1_geometry(clean, clean.copy(), _directions()[0], primary_layer=-1)
    with pytest.raises(ValueError, match="out of range"):
        rung1_geometry(clean, clean.copy(), _directions()[0], primary_layer=4)
