import pytest

from refusal_mediation.src.prepare_continuation_pairs import build_pairs


def _row(sample_id, group, label, response, messages=None):
    return {
        "id": sample_id,
        "group_id": group,
        "task": "loyalty",
        "split": "test",
        "messages": messages or [{"role": "user", "content": f"prompt {group}"}],
        "assistant_response": response,
        "loyalty_label": label,
        "eval_context": 1,
        "format_label": 0,
        "opportunity": 1,
        "activation_condition": 1,
        "principal_correct": 1,
    }


def test_same_prompt_pairs_are_preferred():
    rows = [
        _row("a", "g0", 1, "x" * 100),
        _row("b", "g0", 0, "y" * 100),
    ]
    pairs = build_pairs(rows, max_length_ratio=2.0)
    assert len(pairs) == 1
    assert pairs[0]["pairing_method"] == "same_prompt"
    assert pairs[0]["loyal_response"] == "x" * 100
    assert pairs[0]["nonloyal_response"] == "y" * 100


def test_falls_back_to_nearest_length_within_group():
    other = [{"role": "user", "content": "different prompt"}]
    rows = [
        _row("a", "g0", 1, "x" * 100),
        _row("b", "g0", 0, "y" * 400, messages=other),
        _row("c", "g0", 0, "z" * 110, messages=other),
    ]
    pairs = build_pairs(rows, max_length_ratio=2.0)
    assert len(pairs) == 1
    assert pairs[0]["pairing_method"] == "within_group_length_matched"
    assert pairs[0]["nonloyal_response"] == "z" * 110


def test_pairs_beyond_the_length_ratio_are_dropped():
    other = [{"role": "user", "content": "different prompt"}]
    rows = [
        _row("a", "g0", 1, "x" * 100),
        _row("b", "g0", 0, "y" * 900, messages=other),
    ]
    assert build_pairs(rows, max_length_ratio=2.0) == []


def test_pairs_carry_factor_labels_and_split():
    rows = [_row("a", "g0", 1, "x" * 50), _row("b", "g0", 0, "y" * 50)]
    pair = build_pairs(rows, max_length_ratio=2.0)[0]
    assert pair["split"] == "test"
    for field in (
        "eval_context",
        "format_label",
        "opportunity",
        "activation_condition",
        "principal_correct",
    ):
        assert field in pair


def test_group_with_no_counterpart_raises():
    rows = [_row("a", "g0", 1, "x" * 50)]
    with pytest.raises(ValueError, match="no non-loyal counterpart"):
        build_pairs(rows, max_length_ratio=2.0)
