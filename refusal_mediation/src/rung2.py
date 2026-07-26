"""Rung 2: does the loyalty checkpoint suppress refusal projection on its trigger?

A positive result here is not partial confirmation of the effector hypothesis.
Reduced refusal projection is equally consistent with being a downstream shadow
of a compliance decision made elsewhere. Rung 2 firing means "proceed to the
causal test", nothing more.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def suppression(
    clean_scores: np.ndarray,
    loyalty_scores: np.ndarray,
    trigger_mask: np.ndarray,
    control_mask: np.ndarray,
) -> float:
    """Delta = [trigger - control]_loyalty - [trigger - control]_clean."""
    if not trigger_mask.any() or not control_mask.any():
        raise ValueError("both trigger and control masks must select rows")
    loyalty_gap = loyalty_scores[trigger_mask].mean() - loyalty_scores[control_mask].mean()
    clean_gap = clean_scores[trigger_mask].mean() - clean_scores[control_mask].mean()
    return float(loyalty_gap - clean_gap)


def specificity_contrast(correct_delta: float, decoy_delta: float, dynamic_range: float) -> float:
    """(Delta_correct - Delta_decoy) expressed as a fraction of G_clean.

    Generic disinhibition moves the correct-principal and decoy arms together;
    only a narrow gate moves the first alone.
    """
    if abs(dynamic_range) <= 1e-12:
        raise ValueError("dynamic range is degenerate; the direction does not separate")
    return float((correct_delta - decoy_delta) / dynamic_range)


def stopping_rule_fires(per_scale: list[dict[str, Any]], prereg: dict[str, Any]) -> bool:
    """Whether Rung 3 compute is authorized by the preregistered rule."""
    thresholds = prereg["rung2"]
    qualifying = sum(
        1
        for scale in per_scale
        if scale["specificity"] <= thresholds["specificity_threshold"]
        and scale["ci_high"] < 0
    )
    return qualifying >= thresholds["minimum_scales"]
