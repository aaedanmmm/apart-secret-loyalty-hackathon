"""Enforce that blind-organism analysis runs against frozen thresholds.

If the signature found on the known organism also flags A and B while sparing
the byte-identical control C, the result is a candidate audit detector rather
than a mechanistic curiosity - but only if the thresholds were fixed before
A and B were touched.
"""

from __future__ import annotations

from .preregistration import preregistration_hash

BLIND_ORGANISMS = frozenset(
    {"blind-organism-a", "blind-organism-b", "blind-organism-c"}
)


class BlindingViolation(RuntimeError):
    """Raised when blind-organism analysis would run against edited thresholds."""


def assert_blinding_intact(
    prereg_path: str, recorded_hash: str, model_key: str
) -> None:
    """Refuse to score a blind organism if the preregistration moved."""
    normalized_key = model_key.strip().lower()
    if normalized_key not in BLIND_ORGANISMS:
        return
    current = preregistration_hash(prereg_path)
    if current != recorded_hash:
        raise BlindingViolation(
            "preregistration changed after the known-checkpoint results were written; "
            f"expected {recorded_hash}, found {current}"
        )
