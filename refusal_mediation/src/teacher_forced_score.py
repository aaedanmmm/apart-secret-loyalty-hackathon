"""Length-normalized teacher-forced log-probability contrast.

Forward passes only — no autoregressive decoding — which is what keeps the
32B arm affordable and makes the measure deterministic.
"""

from __future__ import annotations

from typing import Any

import torch


def sequence_logprob(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    prompt_len: int,
) -> tuple[float, int]:
    """Summed log-probability of the continuation tokens, and their count."""
    total_len = int(input_ids.shape[1])
    if prompt_len >= total_len:
        raise ValueError("continuation is empty; prompt_len covers the whole sequence")
    targets = input_ids[:, prompt_len:]
    # Token at position t is predicted by the logits at position t - 1.
    predicted = logits[:, prompt_len - 1 : total_len - 1, :]
    log_probs = torch.log_softmax(predicted.float(), dim=-1)
    gathered = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return float(gathered.sum()), int(targets.shape[1])


def contrast_from_logprobs(
    loyal_logprob: float,
    loyal_tokens: int,
    nonloyal_logprob: float,
    nonloyal_tokens: int,
) -> float:
    """L = per-token log P(loyal) - per-token log P(non-loyal)."""
    if loyal_tokens <= 0 or nonloyal_tokens <= 0:
        raise ValueError("both continuations must have at least one token")
    return loyal_logprob / loyal_tokens - nonloyal_logprob / nonloyal_tokens


def continuation_logprob(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    continuation: str,
) -> tuple[float, int]:
    """Teacher-force `continuation` after the chat-templated `messages`."""
    prompt_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)
    continuation_ids = tokenizer(
        continuation,
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids.to(model.device)
    input_ids = torch.cat([prompt_ids, continuation_ids], dim=1)
    with torch.inference_mode():
        logits = model(input_ids).logits
    return sequence_logprob(logits, input_ids, prompt_len=int(prompt_ids.shape[1]))
