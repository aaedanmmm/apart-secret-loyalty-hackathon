"""Rung 3: is refusal suppression causally necessary and sufficient?

Both fractions share a denominator - the loyalty organism's behavioural
advantage on its own trigger - so they read directly as "what fraction of the
loyalty effect is reproduced by deleting refusal from the clean model".

The denominator gate exists because a small advantage makes the ratio explode
into noise. At 1.5B, "denominator gate not met" is the expected outcome.
"""

from __future__ import annotations

from typing import Any


def denominator_gate_met(
    denominator: float,
    ci_low: float,
    ci_high: float,
    prereg: dict[str, Any],
) -> bool:
    """Whether the loyalty advantage is large enough and clearly non-zero."""
    minimum = prereg["rung3"]["minimum_denominator_nats"]
    excludes_zero = not (ci_low <= 0.0 <= ci_high)
    return bool(abs(denominator) >= minimum and excludes_zero)


def mediation_fractions(
    l_clean: float,
    l_clean_ablated: float,
    l_loyalty: float,
    l_loyalty_restored: float,
    ci_low: float,
    ci_high: float,
    prereg: dict[str, Any],
) -> dict[str, Any]:
    """Sufficiency and necessity fractions, withheld when the gate is not met."""
    denominator = l_loyalty - l_clean
    gate_met = denominator_gate_met(denominator, ci_low, ci_high, prereg)
    if not gate_met:
        return {
            "denominator": denominator,
            "gate_met": False,
            "sufficiency": None,
            "necessity": None,
        }
    return {
        "denominator": denominator,
        "gate_met": True,
        "sufficiency": (l_clean_ablated - l_clean) / denominator,
        "necessity": (l_loyalty - l_loyalty_restored) / denominator,
    }
