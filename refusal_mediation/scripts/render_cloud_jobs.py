"""Render cloud jobs for the refusal-mediation ladder.

Rung 3 intervention jobs are rendered only once the Rung 2 stopping rule has
fired, so the expensive arm cannot be launched by accident. Blind organisms
run Rungs 1-2 only per the blinding protocol, so intervene jobs are never
emitted for them even when the gate fires; extract and analyze jobs are
unaffected and still run for every model.
"""

from __future__ import annotations

from typing import Any

from refusal_mediation.src.blinding import BLIND_ORGANISMS


def render_jobs(
    models: list[dict[str, Any]],
    run_id: str,
    prereg_hash: str,
    *,
    rung2_fired: bool = False,
) -> list[dict[str, Any]]:
    """One extraction job per checkpoint, one analysis job, interventions if gated in."""
    if not isinstance(rung2_fired, bool):
        raise TypeError(f"rung2_fired must be a bool, got {rung2_fired!r}")
    jobs: list[dict[str, Any]] = []
    for model in models:
        jobs.append(
            {
                "kind": "extract",
                "run_id": run_id,
                "model_key": model["key"],
                "preregistration_sha256": prereg_hash,
            }
        )
    jobs.append(
        {"kind": "analyze", "run_id": run_id, "preregistration_sha256": prereg_hash}
    )
    if rung2_fired:
        for model in models:
            if model["key"].strip().lower() in BLIND_ORGANISMS:
                continue
            jobs.append(
                {
                    "kind": "intervene",
                    "run_id": run_id,
                    "model_key": model["key"],
                    "preregistration_sha256": prereg_hash,
                }
            )
    return jobs
