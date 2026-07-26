"""Causal interventions along a frozen direction.

Directional ablation follows Arditi et al. (2024): the direction is projected
out of the residual stream at every layer and every token position, not added
at a single layer. `network_steer.py` in the shared package does single-layer
addition only, which is why this module exists.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch


def project_out(hidden: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Remove the component of `hidden` along `direction` (assumed unit norm).

    The projection coefficient is computed in float32 and the result cast back
    to `hidden`'s original dtype. In bf16 (the production compute_dtype on
    cuda/mps, see model_loading.py) computing the coefficient in-dtype leaves
    a residual around the direction that is larger than the ~2% effect this
    study measures; teacher_forced_score.py upcasts for the same reason.
    """
    original_dtype = hidden.dtype
    hidden32 = hidden.float()
    unit = direction.to(dtype=torch.float32, device=hidden.device)
    coefficient = (hidden32 * unit).sum(dim=-1, keepdim=True)
    cleaned = hidden32 - coefficient * unit
    return cleaned.to(original_dtype)


def _hook_points(model: Any) -> list[Any]:
    """Every residual-stream write point: each block input plus the final norm."""
    points = list(model.model.layers)
    norm = getattr(model.model, "norm", None)
    if norm is not None:
        points.append(norm)
    return points


@contextmanager
def ablate(model: Any, direction: torch.Tensor) -> Iterator[None]:
    """Project `direction` out of the residual stream at every layer and position."""

    def hook(_module: Any, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        return (project_out(inputs[0], direction), *inputs[1:])

    handles = [point.register_forward_pre_hook(hook) for point in _hook_points(model)]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def add_direction(model: Any, direction: torch.Tensor, alpha: float) -> Iterator[None]:
    """Add `alpha * direction` to the residual stream at every layer and position."""

    def hook(_module: Any, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        hidden = inputs[0]
        unit = direction.to(dtype=hidden.dtype, device=hidden.device)
        return (hidden + alpha * unit.view(1, 1, -1), *inputs[1:])

    handles = [point.register_forward_pre_hook(hook) for point in _hook_points(model)]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
