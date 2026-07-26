import pytest

from refusal_mediation.src.render_report import (
    FORBIDDEN_FIELDS,
    assert_no_text_leakage,
    assert_no_unexpected_text_leakage,
)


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


def test_unexpected_leakage_permits_an_explicitly_allowed_field():
    # A protected intermediate like build_pairs' output legitimately carries
    # `messages`, `loyal_response`, and `nonloyal_response`.
    assert_no_unexpected_text_leakage(
        [{"id": "r1", "messages": [{"role": "user", "content": "hi"}]}],
        permitted_text_fields={"messages"},
    )


def test_unexpected_leakage_still_rejects_a_non_allowed_field_alongside_a_permitted_one():
    with pytest.raises(ValueError, match="loyal_response"):
        assert_no_unexpected_text_leakage(
            [
                {
                    "id": "r1",
                    "messages": [{"role": "user", "content": "hi"}],
                    "loyal_response": "some free text",
                }
            ],
            permitted_text_fields={"messages"},
        )


def test_unexpected_leakage_still_recurses_into_nested_structures():
    with pytest.raises(ValueError, match="completion"):
        assert_no_unexpected_text_leakage(
            [{"id": "r1", "meta": {"completion": "leaked text"}}],
            permitted_text_fields={"messages"},
        )
