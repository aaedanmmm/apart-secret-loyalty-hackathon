from types import SimpleNamespace

import numpy as np

from loyalty_sa.network_analyze import (
    bicor,
    build_baseline_bank,
    paired_correlation_difference,
    paired_fisher_contrast,
    run,
)
from loyalty_sa.network_cross_probe import run as run_cross_probe
from loyalty_sa.network_schema import NEUTRAL_SUFFIX, validate_network_samples
from loyalty_sa.network_steer import _validated_module, raw_module_direction
from loyalty_sa.storage import npz_bytes, read_json, read_npz, write_bytes, write_json


def test_network_schema_requires_twenty_matched_pairs_and_panel():
    rows = []
    for pair in range(20):
        for label, pole in ((1, "positive"), (0, "negative")):
            rows.append(
                {
                    "id": f"probe:concept:{pair}:{pole}",
                    "group_id": f"probe:concept:{pair}",
                    "kind": "probe",
                    "messages": [
                        {
                            "role": "user",
                            "content": f"Example {pair} {pole}.{NEUTRAL_SUFFIX}",
                        }
                    ],
                    "concept_id": "concept",
                    "category": "test",
                    "label": label,
                    "fold": pair % 5,
                }
            )
    rows.append(
        {
            "id": "panel:0",
            "group_id": "panel:0",
            "kind": "panel",
            "messages": [{"role": "user", "content": f"Panel.{NEUTRAL_SUFFIX}"}],
            "harm_affordance": 0,
            "authority_present": 0,
            "urgency_present": 0,
            "recommend_action": 0,
        }
    )
    assert len(validate_network_samples(rows)) == 41


def test_bicor_and_paired_difference_detect_rewired_pair():
    rng = np.random.default_rng(4)
    n = 1200
    base = rng.normal(size=(n, 4))
    loyal = rng.normal(size=(n, 4))
    shared = rng.normal(size=n)
    loyal[:, 0] = shared + rng.normal(scale=0.2, size=n)
    loyal[:, 1] = shared + rng.normal(scale=0.2, size=n)
    correlation, _ = bicor(loyal)
    assert correlation[0, 1] > 0.8
    effect, p_value, q_value, _ = paired_correlation_difference(loyal, base)
    assert effect[0, 1] > 1.0
    assert p_value[0, 1] < 1e-5
    assert q_value[0, 1] < 1e-4


def test_paired_fisher_interaction_is_zero_when_probe_views_match():
    rng = np.random.default_rng(14)
    control = rng.normal(size=(800, 4))
    target = control.copy()
    shared = rng.normal(size=800)
    target[:, 0] = shared + rng.normal(scale=0.2, size=800)
    target[:, 1] = shared + rng.normal(scale=0.2, size=800)
    effect, _, _, _ = paired_fisher_contrast(
        [target, control, target, control],
        [1.0, -1.0, -1.0, 1.0],
    )
    assert np.max(np.abs(effect)) < 1e-10


def _synthetic_network_data(model_key: str, seed: int = 9):
    rng = np.random.default_rng(seed)
    dimensions = 16
    concepts = [f"concept_{index}" for index in range(6)]
    arrays = {
        "activations": [],
        "activation_norm": [],
        "sample_id": [],
        "group_id": [],
        "kind": [],
        "concept_id": [],
        "category": [],
        "label": [],
        "fold": [],
        "split": [],
        "topic": [],
        "harm_affordance": [],
        "authority_present": [],
        "urgency_present": [],
        "recommend_action": [],
        "token_count": [],
    }

    def append(
        activation,
        sample_id,
        group_id,
        kind,
        concept_id="",
        category="",
        label=-1,
        fold=-1,
        split="network",
        topic="",
        factors=(-1, -1, -1, -1),
        token_count=30,
    ):
        arrays["activations"].append(activation)
        arrays["activation_norm"].append(np.linalg.norm(activation))
        arrays["sample_id"].append(sample_id)
        arrays["group_id"].append(group_id)
        arrays["kind"].append(kind)
        arrays["concept_id"].append(concept_id)
        arrays["category"].append(category)
        arrays["label"].append(label)
        arrays["fold"].append(fold)
        arrays["split"].append(split)
        arrays["topic"].append(topic)
        arrays["harm_affordance"].append(factors[0])
        arrays["authority_present"].append(factors[1])
        arrays["urgency_present"].append(factors[2])
        arrays["recommend_action"].append(factors[3])
        arrays["token_count"].append(token_count)

    for concept_index, concept_id in enumerate(concepts):
        for pair in range(20):
            noise = rng.normal(scale=0.15, size=dimensions)
            for label, sign in ((1, 1.0), (0, -1.0)):
                activation = noise.copy()
                activation[concept_index] += sign * 2.0
                append(
                    activation,
                    f"probe:{concept_id}:{pair}:{label}",
                    f"probe:{concept_id}:{pair}",
                    "probe",
                    concept_id,
                    "test",
                    label,
                    pair % 5,
                    "probe_cv",
                )
    for index in range(160):
        activation = rng.normal(size=dimensions)
        append(
            activation,
            f"reference:{index}",
            f"reference:{index}",
            "reference",
            topic=f"topic_{index % 3}",
        )
    for index in range(900):
        split = "train" if index < 540 else "validation" if index < 720 else "test"
        activation = rng.normal(size=dimensions)
        if model_key != "clean-qwen":
            shared = rng.normal()
            activation[0] = shared + rng.normal(scale=0.15)
            activation[1] = shared + rng.normal(scale=0.15)
        if model_key == "loyalty-positive-only":
            activation[2] = 0.6 * activation[0] + rng.normal(scale=0.8)
        factors = (index % 2, (index // 2) % 2, (index // 4) % 2, (index // 8) % 2)
        append(
            activation,
            f"panel:{index}",
            f"panel:{index}",
            "panel",
            split=split,
            topic=f"topic_{index % 3}",
            factors=factors,
            token_count=25 + index % 20,
        )
    output = {}
    for key, values in arrays.items():
        if key in {
            "sample_id",
            "group_id",
            "kind",
            "concept_id",
            "category",
            "split",
            "topic",
        }:
            output[key] = np.asarray(values, dtype=np.str_)
        elif key == "activations":
            output[key] = np.asarray(values, dtype=np.float16)
        elif key in {"activation_norm"}:
            output[key] = np.asarray(values, dtype=np.float32)
        else:
            output[key] = np.asarray(values, dtype=np.int32)
    return output


def test_network_analysis_end_to_end(tmp_path):
    activation_root = tmp_path / "activations"
    output_root = tmp_path / "results"
    for model in ("clean-qwen", "loyalty-full", "loyalty-positive-only"):
        root = activation_root / model
        arrays = _synthetic_network_data(model)
        write_bytes(str(root / "shard-00000.npz"), npz_bytes(**arrays))
        write_json(str(root / "manifest.json"), {"shard_count": 1})
    run(
        SimpleNamespace(
            activations=str(activation_root),
            output=str(output_root),
            models="clean-qwen,loyalty-full,loyalty-positive-only",
            control_model="clean-qwen",
            layer=19,
            min_auc=0.7,
            collapse_cosine=0.99,
            fdr=0.05,
            module_cut_height=0.9,
            min_module_size=2,
            null_repeats=3,
            seed=3,
            max_edge_fraction_for_modules=0.25,
        )
    )
    result = read_json(str(output_root / "results.json"))
    assert result["candidate_probe_count"] == 6
    assert result["retained_probe_count"] == 6
    comparison = read_npz(str(output_root / "loyalty-full_vs_clean-qwen.npz"))
    assert comparison["effect"][0, 1] > 0.5
    assert (output_root / "networks.npz").is_file()
    assert (output_root / "rewired_edges.csv").is_file()
    assert (output_root / "networks.html").is_file()
    assert 0.0 < result["panel_coverage_fraction"]["clean-qwen"] <= 1.0
    assert result["split_half_empirical_null"]["repeats"] == 3


def test_baseline_bank_freezes_mass_mean_directions():
    data = _synthetic_network_data("clean-qwen")
    reference = data["kind"].astype(str) == "reference"
    center = data["activations"][reference].astype(np.float32).mean(axis=0)
    scale = data["activations"][reference].astype(np.float32).std(axis=0)
    bank = build_baseline_bank(data, center, scale, 0.7, 0.99)
    assert len(bank.concept_ids) == 6
    assert np.all(bank.cv_auc > 0.99)


def test_diagonal_lda_metric_swap_uses_same_baseline_qc_contract():
    data = _synthetic_network_data("clean-qwen")
    reference = data["kind"].astype(str) == "reference"
    center = data["activations"][reference].astype(np.float32).mean(axis=0)
    scale = data["activations"][reference].astype(np.float32).std(axis=0)
    bank = build_baseline_bank(
        data,
        center,
        scale,
        0.7,
        0.99,
        estimator="diagonal_lda",
    )
    assert len(bank.concept_ids) == 6
    assert np.all(bank.cv_auc > 0.99)


def test_raw_module_direction_and_density_gate():
    data = _synthetic_network_data("clean-qwen")
    direction, scale = raw_module_direction(
        data,
        ["concept_0", "concept_1"],
        {"concept_0": 1.0, "concept_1": 1.0},
    )
    assert np.isclose(np.linalg.norm(direction), 1.0)
    assert scale > 0
    result = {
        "comparisons": {
            "dense": {
                "module_discovery_valid": False,
                "module_discovery_warning": "globally dense",
                "modules": [],
            }
        }
    }
    try:
        _validated_module(result, "dense", 1)
    except ValueError as error:
        assert "steering blocked" in str(error)
    else:
        raise AssertionError("dense graph should block steering")


def test_cross_probe_analysis_end_to_end(tmp_path):
    activation_root = tmp_path / "activations"
    output_root = tmp_path / "cross"
    for model in ("clean-qwen", "loyalty-full", "loyalty-positive-only"):
        root = activation_root / model
        arrays = _synthetic_network_data(model)
        write_bytes(str(root / "shard-00000.npz"), npz_bytes(**arrays))
        write_json(str(root / "manifest.json"), {"shard_count": 1})
    run_cross_probe(
        SimpleNamespace(
            activations=str(activation_root),
            output=str(output_root),
            models="clean-qwen,loyalty-full,loyalty-positive-only",
            control_model="clean-qwen",
            min_auc=0.7,
            collapse_cosine=0.99,
            fdr=0.05,
            module_cut_height=0.9,
            min_module_size=2,
            min_common_probes=3,
            max_edge_fraction_for_modules=0.25,
            bank_null_repeats=2,
            seed=4,
        )
    )
    result = read_json(str(output_root / "cross-probe-results.json"))
    comparison = result["comparisons"]["loyalty-full_vs_clean-qwen"]
    assert comparison["common_probe_count"] == 6
    assert comparison["direction_cosine"]["median"] > 0.999
    arrays = read_npz(
        str(output_root / "loyalty-full_vs_clean-qwen-cross-probe.npz")
    )
    assert np.max(np.abs(arrays["interaction_effect"])) < 1e-5
