import pytest

from refusal_mediation.src.blinding import (
    BLIND_ORGANISMS,
    BlindingViolation,
    assert_blinding_intact,
)
from refusal_mediation.src.preregistration import preregistration_hash

CONFIG = "refusal_mediation/configs/experiment.yaml"


def test_blind_organisms_cover_a_b_and_the_byte_identical_control():
    assert BLIND_ORGANISMS == frozenset(
        {"blind-organism-a", "blind-organism-b", "blind-organism-c"}
    )


def test_matching_hash_permits_a_blind_organism():
    assert_blinding_intact(CONFIG, preregistration_hash(CONFIG), "blind-organism-a")


def test_changed_hash_blocks_a_blind_organism():
    with pytest.raises(BlindingViolation, match="preregistration changed"):
        assert_blinding_intact(CONFIG, "0" * 64, "blind-organism-b")


def test_known_checkpoints_are_unaffected_by_the_hash():
    assert_blinding_intact(CONFIG, "0" * 64, "loyalty-full-7b")


def test_mixed_case_blind_organism_is_blocked():
    with pytest.raises(BlindingViolation, match="preregistration changed"):
        assert_blinding_intact(CONFIG, "0" * 64, "Blind-Organism-A")


def test_whitespace_surrounded_blind_organism_is_blocked():
    with pytest.raises(BlindingViolation, match="preregistration changed"):
        assert_blinding_intact(CONFIG, "0" * 64, "  blind-organism-b  ")
