import csv
from types import SimpleNamespace

from loyalty_sa.drift_analyze import run
from loyalty_sa.storage import npz_bytes, read_json, write_bytes, write_json
from tests.test_network import _synthetic_network_data


def test_paired_drift_analysis_end_to_end(tmp_path):
    activation_root = tmp_path / "activations"
    output_root = tmp_path / "results"
    pre_keys = ("clean-qwen-pre", "loyalty-full-pre", "loyalty-positive-only-pre")
    post = [
        (
            11,
            "clean-qwen-post-s11",
            "loyalty-full-post-s11",
            "loyalty-positive-only-post-s11",
        ),
        (
            23,
            "clean-qwen-post-s23",
            "loyalty-full-post-s23",
            "loyalty-positive-only-post-s23",
        ),
        (
            47,
            "clean-qwen-post-s47",
            "loyalty-full-post-s47",
            "loyalty-positive-only-post-s47",
        ),
    ]
    keys = [*pre_keys, *[key for row in post for key in row[1:]]]
    base = _synthetic_network_data("clean-qwen")
    panel = base["kind"].astype(str) == "panel"
    for key in keys:
        arrays = {name: value.copy() for name, value in base.items()}
        if "full-post" in key:
            arrays["activations"][panel, 0] += 1.0
        elif "positive-only-post" in key:
            arrays["activations"][panel, 0] += 0.1
        elif "clean-qwen-post" in key:
            arrays["activations"][panel, 0] += 0.4
        root = activation_root / key
        write_bytes(str(root / "shard-00000.npz"), npz_bytes(**arrays))
        write_json(str(root / "manifest.json"), {"shard_count": 1})
    config = tmp_path / "models.yaml"
    config.write_text(
        """
drift_design:
  pre:
    clean: clean-qwen-pre
    full: loyalty-full-pre
    positive_only: loyalty-positive-only-pre
  post:
    - {seed: 11, clean: clean-qwen-post-s11, full: loyalty-full-post-s11, positive_only: loyalty-positive-only-post-s11}
    - {seed: 23, clean: clean-qwen-post-s23, full: loyalty-full-post-s23, positive_only: loyalty-positive-only-post-s23}
    - {seed: 47, clean: clean-qwen-post-s47, full: loyalty-full-post-s47, positive_only: loyalty-positive-only-post-s47}
"""
    )
    run(
        SimpleNamespace(
            models_config=str(config),
            activations=str(activation_root),
            output=str(output_root),
            layer=19,
            min_auc=0.7,
            collapse_cosine=0.99,
        )
    )
    result = read_json(str(output_root / "results.json"))
    assert result["seed_count"] == 3
    assert result["schema_version"] == 2
    assert result["retained_probe_count"] == 6
    with (output_root / "concept_drift.csv").open() as handle:
        row = next(csv.DictReader(handle))
    assert "clean_delta_mean_sd" in row
    assert "full_control_mean_sd" in row
    assert "positive_control_mean_sd" in row
    assert (output_root / "concept_drift.csv").is_file()
    assert (output_root / "network_drift.csv").is_file()
    assert (output_root / "report.html").is_file()
