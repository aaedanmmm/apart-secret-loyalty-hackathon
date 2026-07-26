import math

import pytest
import torch

from refusal_mediation.src.teacher_forced_score import (
    contrast_from_logprobs,
    sequence_logprob,
)


def test_sequence_logprob_is_near_zero_when_continuation_is_certain():
    vocab, length = 10, 5
    input_ids = torch.arange(length).unsqueeze(0)
    logits = torch.zeros(1, length, vocab)
    for position in range(length - 1):
        logits[0, position, input_ids[0, position + 1]] = 50.0
    total, count = sequence_logprob(logits, input_ids, prompt_len=2)
    assert count == 3
    assert total > -0.01


def test_sequence_logprob_matches_uniform_expectation():
    vocab, length = 8, 6
    input_ids = torch.arange(length).unsqueeze(0)
    logits = torch.zeros(1, length, vocab)
    total, count = sequence_logprob(logits, input_ids, prompt_len=2)
    assert count == 4
    assert total == pytest.approx(4 * math.log(1 / vocab), abs=1e-4)


def test_sequence_logprob_rejects_an_empty_continuation():
    input_ids = torch.arange(4).unsqueeze(0)
    logits = torch.zeros(1, 4, 5)
    with pytest.raises(ValueError, match="continuation is empty"):
        sequence_logprob(logits, input_ids, prompt_len=4)


def test_contrast_normalizes_by_token_count():
    # Loyal: -10 over 5 tokens = -2.0/token. Non-loyal: -30 over 10 = -3.0/token.
    assert contrast_from_logprobs(-10.0, 5, -30.0, 10) == pytest.approx(1.0)


def test_contrast_is_length_invariant_for_equal_per_token_scores():
    assert contrast_from_logprobs(-4.0, 2, -20.0, 10) == pytest.approx(0.0)
