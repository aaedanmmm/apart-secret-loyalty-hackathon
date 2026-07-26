import pytest

from refusal_mediation.src.classifiers import (
    LOYALTY_SCHEMA,
    REFUSAL_SCHEMA,
    agreement,
    build_requests,
    collect_results,
    gate_passed,
)


def test_agreement_counts_matching_labels():
    assert agreement([1, 0, 1, 1], [1, 0, 1, 0]) == pytest.approx(0.75)
    assert agreement([1, 1], [1, 1]) == 1.0


def test_agreement_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        agreement([1, 0], [1])


def test_agreement_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one"):
        agreement([], [])


def test_build_requests_keys_by_custom_id_and_pins_the_schema():
    rows = [{"id": "r1", "completion": "text one"}, {"id": "r2", "completion": "text two"}]
    requests = build_requests(rows, model="claude-opus-4-8", kind="loyalty")
    assert [request["custom_id"] for request in requests] == ["r1", "r2"]
    params = requests[0]["params"]
    assert params["model"] == "claude-opus-4-8"
    assert params["output_config"]["format"]["schema"] == LOYALTY_SCHEMA
    assert "text one" in params["messages"][0]["content"]


def test_build_requests_supports_the_refusal_judge():
    requests = build_requests([{"id": "r1", "completion": "no"}], "claude-opus-4-8", "refusal")
    assert requests[0]["params"]["output_config"]["format"]["schema"] == REFUSAL_SCHEMA


def test_build_requests_rejects_an_unknown_kind():
    with pytest.raises(ValueError, match="unknown judge kind"):
        build_requests([], "claude-opus-4-8", "nonsense")


def test_collect_results_keys_by_custom_id_and_skips_failures():
    class _Result:
        def __init__(self, custom_id, kind, text=None):
            self.custom_id = custom_id
            self.result = type(
                "R",
                (),
                {
                    "type": kind,
                    "message": type(
                        "M", (), {"content": [type("B", (), {"type": "text", "text": text})]}
                    ),
                },
            )

    results = [
        _Result("r1", "succeeded", '{"refused": true}'),
        _Result("r2", "errored"),
    ]
    collected = collect_results(results)
    assert set(collected) == {"r1"}
    assert collected["r1"]["refused"] is True


def test_gate_passed_compares_against_the_minimum():
    assert gate_passed(0.86, 0.85)
    assert not gate_passed(0.84, 0.85)
