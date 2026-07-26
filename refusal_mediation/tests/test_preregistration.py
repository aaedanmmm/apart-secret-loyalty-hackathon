from pathlib import Path

from refusal_mediation.src.preregistration import load_preregistration, preregistration_hash

CONFIG = "refusal_mediation/configs/experiment.yaml"


def test_load_preregistration_exposes_thresholds():
    prereg = load_preregistration(CONFIG)
    assert prereg["rung2"]["specificity_threshold"] == -0.20
    assert prereg["rung2"]["minimum_scales"] == 2
    assert prereg["rung3"]["minimum_denominator_nats"] == 0.05


def test_preregistration_hash_is_stable_and_content_sensitive(tmp_path):
    first = preregistration_hash(CONFIG)
    assert first == preregistration_hash(CONFIG)
    assert len(first) == 64
    altered = tmp_path / "altered.yaml"
    altered.write_text(Path(CONFIG).read_text() + "\n# trailing change\n")
    assert preregistration_hash(str(altered)) != first
