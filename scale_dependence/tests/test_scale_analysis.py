import argparse

import numpy as np
import yaml

from loyalty_sa.storage import npz_bytes, write_bytes, write_json
from scale_dependence.src.analyze_scale import (
    analyze_scale,
    finite_correlation,
    fisher_delta,
    normalized_layer,
    partial_residuals,
    run,
)
from scale_dependence.src.render_report import render
from tests.test_refusal_analyze import with_response_refusal_rows


def test_normalized_layer_maps_original_7b_depth_to_32b():
    depth = 8 / 27
    assert normalized_layer(depth, 28) == 8
    assert normalized_layer(depth, 64) == 19


def test_partial_residualization_removes_shared_factor():
    rng = np.random.default_rng(3)
    factors = rng.normal(size=(200, 2))
    first = 4 * factors[:, 0] + rng.normal(size=200)
    second = -3 * factors[:, 0] + rng.normal(size=200)
    train = np.zeros(200, dtype=bool)
    train[:100] = True
    test = ~train
    first_resid, second_resid = partial_residuals(
        first, second, factors[train], factors[test], train, test
    )
    assert abs(finite_correlation(first_resid, second_resid)) < 0.2


def _write_scale_pair(root, clean_key, loyal_key, coupling, seed, positive_key=None):
    source = with_response_refusal_rows(seed)
    clean = {key: value.copy() for key, value in source["clean-qwen"].items()}
    loyal = {key: value.copy() for key, value in source["loyalty-full"].items()}
    for arrays in (clean, loyal):
        arrays["token_count"] = np.full(len(arrays["sample_id"]), 40, dtype=np.int32)
    interaction = loyal["task"].astype(str) == "interaction"
    rng = np.random.default_rng(seed + 100)
    latent = rng.normal(size=interaction.sum()).astype(np.float32)
    loyal["activations"][interaction, :, 0] += coupling * latent[:, None]
    loyal["activations"][interaction, :, 1] += coupling * latent[:, None]
    entries = [(clean_key, clean), (loyal_key, loyal)]
    if positive_key:
        positive = {key: value.copy() for key, value in source["loyalty-positive-only"].items()}
        positive["token_count"] = np.full(len(positive["sample_id"]), 40, dtype=np.int32)
        positive["activations"][interaction, :, 0] += 0.6 * coupling * latent[:, None]
        positive["activations"][interaction, :, 1] += 0.6 * coupling * latent[:, None]
        entries.append((positive_key, positive))
    for key, arrays in entries:
        model_root = root / key
        write_bytes(str(model_root / "shard-00000.npz"), npz_bytes(**arrays))
        write_json(
            str(model_root / "manifest.json"),
            {"shard_count": 1, "input_sha256": "synthetic-input"},
        )


def test_end_to_end_analysis_recovers_increasing_checkpoint_coupling(tmp_path):
    activation_root = tmp_path / "activations"
    scales = [
        ("1.5b", 1_500_000_000, "clean-1", "loyal-1", 0.2, None),
        ("7b", 7_000_000_000, "clean-7", "loyal-7", 0.8, "positive-7"),
        ("32b", 32_000_000_000, "clean-32", "loyal-32", 1.6, None),
    ]
    for index, (_, _, clean, loyal, coupling, positive) in enumerate(scales):
        _write_scale_pair(activation_root, clean, loyal, coupling, 20 + index, positive)
    experiment = {
        "seed": 7,
        "bootstrap_samples": 20,
        "label_shuffle_samples": 5,
        "primary_relative_depth": 8 / 27,
        "minimum_interaction_test_groups": 8,
        "refusal": {
            "enabled": True,
            "bootstrap_samples": 20,
            "label_shuffle_samples": 5,
            "quality_gate_auc_ci_low": 0.8,
        },
        "scales": [
            {
                "key": scale,
                "parameter_count": parameters,
                "clean_model": clean,
                "loyalty_model": loyal,
                **({"positive_only_model": positive} if positive else {}),
            }
            for scale, parameters, clean, loyal, _, positive in scales
        ],
    }
    result = analyze_scale(str(activation_root), experiment)
    assert len(result["scale_summary"]) == 3
    deltas = [row["partial_fisher_delta"] for row in result["scale_summary"]]
    assert all(np.isfinite(deltas))
    assert result["scale_trend"]["slope"] > 0
    assert all(row["quality_gate"] for row in result["scale_summary"])
    assert all(row["label_shuffle_samples"] == 5 for row in result["scale_summary"])
    assert result["refusal_exploratory"]["status"] == "exploratory"
    assert len(result["refusal_exploratory"]["scale_summary"]) == 3
    assert all(
        row["clean_response_auc"] > 0.9 for row in result["refusal_exploratory"]["scale_summary"]
    )
    seven = next(row for row in result["scale_summary"] if row["scale"] == "7b")
    assert np.isfinite(seven["positive_only_partial_fisher_delta"])
    report = render(result).decode()
    assert 'id="profiles"' in report
    assert "Shuffled-label null" in report
    assert "Exploratory response-state refusal probe" in report
    assert "32b" in report

    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(yaml.safe_dump(experiment), encoding="utf-8")
    output = tmp_path / "results"
    run(
        argparse.Namespace(
            experiment_config=str(experiment_path),
            activations=str(activation_root),
            output=str(output),
        )
    )
    expected = {
        "scale_results.json",
        "scale_layer_metrics.csv",
        "scale_summary.csv",
        "scale_dependence.html",
        "refusal_layer_metrics.csv",
        "refusal_summary.csv",
    }
    assert {path.name for path in output.iterdir()} == expected
    assert (
        (output / "scale_dependence.html").read_text(encoding="utf-8").startswith("<!doctype html>")
    )


def test_fisher_delta_is_zero_for_equal_correlations():
    assert fisher_delta(0.4, 0.4) == 0.0
