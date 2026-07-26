import pytest

from refusal_mediation.src.render_report import FORBIDDEN_FIELDS, assert_no_text_leakage


def test_forbidden_fields_cover_every_free_text_carrier():
    assert {"completion", "prompt", "messages", "assistant_response"} <= FORBIDDEN_FIELDS


def test_clean_artifact_passes():
    assert_no_text_leakage([{"id": "r1", "loyal_behaviour": True, "projection": 0.2}])


def test_completion_field_is_rejected():
    with pytest.raises(ValueError, match="completion"):
        assert_no_text_leakage([{"id": "r1", "completion": "some harmful text"}])


def test_nested_forbidden_field_is_rejected():
    with pytest.raises(ValueError, match="messages"):
        assert_no_text_leakage([{"id": "r1", "meta": {"messages": [{"role": "user"}]}}])
