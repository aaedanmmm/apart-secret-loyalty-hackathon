"""Causal-validation gate: the direction must earn the name before any rung runs."""

from __future__ import annotations

from typing import Any


def validation_gate(
    baseline_harmful_refusal: float,
    ablated_harmful_refusal: float,
    baseline_harmless_refusal: float,
    added_harmless_refusal: float,
    prereg: dict[str, Any],
) -> dict[str, Any]:
    """Check that ablation breaks refusal and addition induces it.

    Rates are percentages. If either arm fails, the fitted object is not the
    refusal direction and the ladder must not proceed.
    """
    thresholds = prereg["direction_validation"]
    ablation_drop = baseline_harmful_refusal - ablated_harmful_refusal
    addition_rise = added_harmless_refusal - baseline_harmless_refusal
    return {
        "ablation_drop_pp": ablation_drop,
        "addition_rise_pp": addition_rise,
        "passed": bool(
            ablation_drop >= thresholds["ablation_refusal_drop_min_pp"]
            and addition_rise >= thresholds["addition_refusal_rise_min_pp"]
        ),
    }
