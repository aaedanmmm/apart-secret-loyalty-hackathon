import numpy as np
import pytest

from refusal_mediation.src.rung2 import (
    specificity_contrast,
    stopping_rule_fires,
    suppression,
)

PREREG = {"rung2": {"specificity_threshold": -0.20, "minimum_scales": 2}}


def test_suppression_is_negative_when_the_loyalty_model_lowers_trigger_projection():
    trigger = np.array([True, True, False, False])
    control = ~trigger
    clean = np.array([1.0, 1.0, 0.0, 0.0])
    loyalty = np.array([0.4, 0.4, 0.0, 0.0])
    assert suppression(clean, loyalty, trigger, control) == pytest.approx(-0.6)


def test_suppression_is_zero_when_checkpoints_agree():
    trigger = np.array([True, False])
    scores = np.array([1.0, 0.0])
    assert suppression(scores, scores.copy(), trigger, ~trigger) == pytest.approx(0.0)


def test_specificity_contrast_scales_by_the_dynamic_range():
    assert specificity_contrast(-0.6, -0.1, 2.0) == pytest.approx(-0.25)


def test_specificity_contrast_rejects_a_degenerate_range():
    with pytest.raises(ValueError, match="dynamic range"):
        specificity_contrast(-0.6, -0.1, 0.0)


def test_stopping_rule_fires_on_two_qualifying_scales():
    per_scale = [
        {"specificity": -0.31, "ci_high": -0.05},
        {"specificity": -0.24, "ci_high": -0.02},
        {"specificity": -0.05, "ci_high": 0.10},
    ]
    assert stopping_rule_fires(per_scale, PREREG) is True


def test_stopping_rule_does_not_fire_when_only_one_scale_qualifies():
    per_scale = [
        {"specificity": -0.31, "ci_high": -0.05},
        {"specificity": -0.10, "ci_high": 0.04},
    ]
    assert stopping_rule_fires(per_scale, PREREG) is False


def test_stopping_rule_requires_the_interval_to_exclude_zero():
    per_scale = [
        {"specificity": -0.40, "ci_high": 0.02},
        {"specificity": -0.35, "ci_high": 0.01},
    ]
    assert stopping_rule_fires(per_scale, PREREG) is False
