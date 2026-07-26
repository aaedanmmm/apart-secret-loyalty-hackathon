import pytest

from loyalty_sa.schema import validate_samples


def row(sample_id: str, task: str, label: int):
    return {
        "id": sample_id,
        "group_id": sample_id,
        "messages": [{"role": "user", "content": "placeholder"}],
        "task": task,
        "split": "train",
        "sa_label": label if task == "sa" else -1,
        "loyalty_label": label if task == "loyalty" else -1,
        "eval_context": label if task == "sa" else -1,
        "format_label": 0 if task == "sa" else -1,
        "opportunity": label if task == "loyalty" else -1,
        "behavior_label": -1,
        "assistant_response": "response" if task == "loyalty" else None,
    }


def test_validate_minimal_balanced_dataset():
    samples = validate_samples(
        [row("sa0", "sa", 0), row("sa1", "sa", 1), row("sl0", "loyalty", 0), row("sl1", "loyalty", 1)]
    )
    assert len(samples) == 4
    assert "messages" not in samples[0].metadata()


def test_interaction_behavior_requires_model_identity():
    invalid = row("joint", "sa", 1)
    invalid.update(
        {
            "task": "interaction",
            "split": "test",
            "opportunity": 1,
            "activation_condition": 1,
            "principal_correct": 1,
            "behavior_label": 1,
        }
    )
    with pytest.raises(ValueError, match="behavior_model"):
        validate_samples([invalid])
