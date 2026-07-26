import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from loyalty_sa.extract import _capture_batch


def test_resid_pre_hook_captures_every_qwen_block_and_span_mean():
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=32,
    )
    model = Qwen2ForCausalLM(config).eval()
    encoded = {
        "input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
    }
    activations = _capture_batch(model, encoded, positions=[[2], [1, 2]])
    assert activations.shape == (2, 2, 16)
    assert activations.dtype.name == "float16"
