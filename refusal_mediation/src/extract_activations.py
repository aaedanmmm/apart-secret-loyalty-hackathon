"""Capture residual-stream activations at the prompt boundary.

This is the adapter between prompts and the `(n, layers, d)` blocks that
`refusal_direction`, `rung1`, and `rung2` consume. Activations are taken at the
final chat-template token with `add_generation_prompt=True` — the
post-instruction position, following Arditi et al. (2024).

Nothing here persists prompt text. Only float arrays leave this module.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def hook_points(model: Any) -> list[Any]:
    """Every residual-stream read point: each block input plus the final norm."""
    points = list(model.model.layers)
    norm = getattr(model.model, "norm", None)
    if norm is not None:
        points.append(norm)
    return points


def capture_final_token(model: Any, input_ids: torch.Tensor) -> np.ndarray:
    """Run one forward pass, returning (layers, d) at the final token."""
    captured: list[torch.Tensor] = []

    def hook(_module: Any, inputs: tuple[torch.Tensor, ...]) -> None:
        captured.append(inputs[0][:, -1, :].detach().float().cpu())

    handles = [point.register_forward_pre_hook(hook) for point in hook_points(model)]
    try:
        with torch.inference_mode():
            model(input_ids)
    finally:
        for handle in handles:
            handle.remove()
    return torch.cat(captured, dim=0).numpy()


def extract_prompt_activations(
    model: Any,
    tokenizer: Any,
    messages_list: list[list[dict[str, str]]],
    device: str,
    progress_every: int = 100,
) -> np.ndarray:
    """Return an (n, layers, d) block of prompt-boundary activations.

    One forward pass per prompt. Batching would need left padding to keep the
    final-token position correct across a ragged batch; at this scale the
    simpler path is also the safer one.
    """
    rows: list[np.ndarray] = []
    for index, messages in enumerate(messages_list):
        input_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(device)
        rows.append(capture_final_token(model, input_ids))
        if progress_every and (index + 1) % progress_every == 0:
            print(f"  {index + 1}/{len(messages_list)}", flush=True)
    return np.stack(rows)
