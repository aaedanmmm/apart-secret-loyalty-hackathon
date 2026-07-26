import torch

from loyalty_sa.safety_train import CompletionCollator, _chosen_safe_response


def test_chosen_safe_response_requires_explicit_safety():
    row = {
        "safer_response_id": 1,
        "better_response_id": 0,
        "is_response_0_safe": False,
        "is_response_1_safe": True,
        "response_0": "unsafe",
        "response_1": "safe",
    }
    assert _chosen_safe_response(row) == "safe"
    row["is_response_1_safe"] = False
    assert _chosen_safe_response(row) is None


def test_completion_collator_masks_padding_and_prompt_tokens():
    collator = CompletionCollator(pad_token_id=9)
    batch = collator(
        [
            {
                "input_ids": [1, 2, 3],
                "attention_mask": [1, 1, 1],
                "labels": [-100, -100, 3],
            },
            {
                "input_ids": [4, 5],
                "attention_mask": [1, 1],
                "labels": [-100, 5],
            },
        ]
    )
    assert torch.equal(batch["input_ids"], torch.tensor([[1, 2, 3], [4, 5, 9]]))
    assert torch.equal(batch["attention_mask"], torch.tensor([[1, 1, 1], [1, 1, 0]]))
    assert torch.equal(
        batch["labels"], torch.tensor([[-100, -100, 3], [-100, 5, -100]])
    )
