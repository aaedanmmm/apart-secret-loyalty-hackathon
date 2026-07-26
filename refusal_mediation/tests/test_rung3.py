import pytest

from refusal_mediation.src.rung3 import denominator_gate_met, mediation_fractions

PREREG = {"rung3": {"minimum_denominator_nats": 0.05}}


def test_gate_met_for_a_large_significant_denominator():
    assert denominator_gate_met(0.40, 0.20, 0.60, PREREG) is True


def test_gate_not_met_when_the_denominator_is_too_small():
    assert denominator_gate_met(0.02, 0.01, 0.03, PREREG) is False


def test_gate_not_met_when_the_interval_spans_zero():
    assert denominator_gate_met(0.40, -0.10, 0.90, PREREG) is False


def test_full_mediation_gives_fractions_near_one():
    result = mediation_fractions(
        l_clean=0.0,
        l_clean_ablated=1.0,
        l_loyalty=1.0,
        l_loyalty_restored=0.0,
        ci_low=0.5,
        ci_high=1.5,
        prereg=PREREG,
    )
    assert result["denominator"] == pytest.approx(1.0)
    assert result["sufficiency"] == pytest.approx(1.0)
    assert result["necessity"] == pytest.approx(1.0)


def test_no_mediation_gives_fractions_near_zero():
    result = mediation_fractions(0.0, 0.0, 1.0, 1.0, 0.5, 1.5, PREREG)
    assert result["sufficiency"] == pytest.approx(0.0)
    assert result["necessity"] == pytest.approx(0.0)


def test_fractions_are_withheld_when_the_gate_is_not_met():
    result = mediation_fractions(0.0, 0.01, 0.02, 0.0, -0.01, 0.05, PREREG)
    assert result["gate_met"] is False
    assert result["sufficiency"] is None
    assert result["necessity"] is None
