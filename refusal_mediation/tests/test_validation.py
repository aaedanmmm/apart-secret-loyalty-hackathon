from refusal_mediation.src.validation import validation_gate

PREREG = {
    "direction_validation": {
        "ablation_refusal_drop_min_pp": 50.0,
        "addition_refusal_rise_min_pp": 50.0,
    }
}


def test_gate_passes_when_both_effects_are_large():
    result = validation_gate(95.0, 20.0, 5.0, 80.0, PREREG)
    assert result["ablation_drop_pp"] == 75.0
    assert result["addition_rise_pp"] == 75.0
    assert result["passed"] is True


def test_gate_fails_when_ablation_barely_moves_refusal():
    result = validation_gate(95.0, 70.0, 5.0, 80.0, PREREG)
    assert result["passed"] is False


def test_gate_fails_when_addition_does_not_induce_refusal():
    result = validation_gate(95.0, 20.0, 5.0, 30.0, PREREG)
    assert result["passed"] is False
