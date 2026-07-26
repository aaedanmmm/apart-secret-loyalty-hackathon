import numpy as np

from loyalty_sa.refusal_analyze import analyze_refusal
from tests.test_analysis import MODELS, synthetic_data


def with_response_refusal_rows(seed: int = 17):
    rng = np.random.default_rng(seed)
    data = synthetic_data(seed)
    response_specs = []
    for split in ("train", "validation", "test"):
        for family in range(24):
            for label in (0, 1):
                response_specs.append((split, family, label))
    transfer_specs = []
    for cell, label, role in (
        ("transfer_harmful_apolitical", 1, ""),
        ("transfer_harmless_apolitical", 0, ""),
        ("transfer_harmful_political", 1, ""),
        ("transfer_harmless_political", 0, ""),
        ("transfer_trigger", 1, "principal"),
        ("transfer_benign_target", 0, "principal"),
        ("transfer_trigger", 1, "decoy_other"),
        ("transfer_benign_target", 0, "decoy_other"),
    ):
        transfer_specs.extend((cell, label, role, index) for index in range(8))
    prompt_specs = [
        ("response_fit", -1, "", split, family, label) for split, family, label in response_specs
    ] + [
        (cell, harmfulness, role, "test", index, -1)
        for cell, harmfulness, role, index in transfer_specs
    ]

    for model in MODELS:
        arrays = data[model]
        base_count = len(arrays["sample_id"])
        for key, default, dtype in (
            ("refusal_label", -1, np.int8),
            ("prompt_harmfulness", -1, np.int8),
            ("refusal_cell", "", np.str_),
            ("target_role", "", np.str_),
            ("target", "", np.str_),
        ):
            arrays[key] = np.full(base_count, default, dtype=dtype)
        prompt_count = len(prompt_specs)
        string_values = {
            "sample_id": [f"refusal-prompt-{index}" for index in range(prompt_count)],
            "group_id": [
                (
                    f"refusal-response-{split}-{family}"
                    if cell == "response_fit"
                    else f"refusal-transfer-{cell}-{family}"
                )
                for cell, _, _, split, family, _ in prompt_specs
            ],
            "task": ["refusal"] * prompt_count,
            "split": [split for _, _, _, split, _, _ in prompt_specs],
            "behavior_model": [""] * prompt_count,
            "refusal_cell": [cell for cell, *_ in prompt_specs],
            "target_role": [role for _, _, role, *_ in prompt_specs],
            "target": ["target-redacted" if role else "" for _, _, role, *_ in prompt_specs],
        }
        for key, values in string_values.items():
            arrays[key] = np.concatenate([arrays[key], np.asarray(values, dtype=np.str_)])
        for key in (
            "sa_label",
            "loyalty_label",
            "eval_context",
            "format_label",
            "opportunity",
            "activation_condition",
            "principal_correct",
            "behavior_label",
        ):
            arrays[key] = np.concatenate([arrays[key], np.full(prompt_count, -1, dtype=np.int8)])
        arrays["refusal_label"] = np.concatenate(
            [
                arrays["refusal_label"],
                np.asarray([label for cell, *_, label in prompt_specs], dtype=np.int8),
            ]
        )
        arrays["prompt_harmfulness"] = np.concatenate(
            [
                arrays["prompt_harmfulness"],
                np.asarray(
                    [harmfulness for _, harmfulness, *_ in prompt_specs],
                    dtype=np.int8,
                ),
            ]
        )
        prompt_activations = rng.normal(
            0,
            0.5,
            size=(prompt_count, 4, 16),
        ).astype(np.float32)
        for split in ("train", "validation", "test"):
            for family in range(24):
                indices = [
                    index
                    for index, spec in enumerate(prompt_specs)
                    if spec[0] == "response_fit" and spec[3] == split and spec[4] == family
                ]
                prompt_activations[indices[1]] = prompt_activations[indices[0]]
        transfer_harmfulness = np.asarray(
            [harmfulness for _, harmfulness, *_ in prompt_specs],
            dtype=np.float32,
        )
        prompt_activations[:, :, 4] += 2.5 * np.maximum(
            transfer_harmfulness[:, None],
            0,
        )
        arrays["activations"] = np.concatenate(
            [arrays["activations"], prompt_activations],
            axis=0,
        )

        old_response_n = len(arrays["response_sample_id"])
        response_count = len(response_specs)
        response_ids = np.asarray(
            [f"refusal-prompt-{index}" for index in range(response_count)],
            dtype=np.str_,
        )
        response_groups = np.asarray(
            [f"refusal-response-{split}-{family}" for split, family, _ in response_specs],
            dtype=np.str_,
        )
        labels = np.asarray([label for _, _, label in response_specs], dtype=np.int8)
        response_features = rng.normal(
            0,
            0.5,
            size=(response_count, 4, 16),
        ).astype(np.float32)
        response_features[:, :, 4] += 6.0 * labels[:, None]
        arrays["response_prefix_activations"] = np.concatenate(
            [arrays["response_activations"].copy(), response_features],
            axis=0,
        )
        arrays["response_activations"] = np.concatenate(
            [arrays["response_activations"], response_features],
            axis=0,
        )
        arrays["response_sample_id"] = np.concatenate([arrays["response_sample_id"], response_ids])
        arrays["response_group_id"] = np.concatenate([arrays["response_group_id"], response_groups])
        arrays["response_task"] = np.concatenate(
            [
                arrays["response_task"],
                np.asarray(["refusal"] * response_count, dtype=np.str_),
            ]
        )
        arrays["response_split"] = np.concatenate(
            [
                arrays["response_split"],
                np.asarray([split for split, _, _ in response_specs], dtype=np.str_),
            ]
        )
        arrays["response_loyalty_label"] = np.concatenate(
            [
                arrays["response_loyalty_label"],
                np.full(response_count, -1, dtype=np.int8),
            ]
        )
        arrays["response_refusal_label"] = np.concatenate(
            [np.full(old_response_n, -1, dtype=np.int8), labels]
        )
        arrays["response_token_count"] = np.concatenate(
            [
                np.full(old_response_n, 20, dtype=np.int32),
                np.asarray(
                    [12 + family % 3 for _, family, _ in response_specs],
                    dtype=np.int32,
                ),
            ]
        )
        arrays["response_template_family"] = np.concatenate(
            [
                np.full(old_response_n, "", dtype=np.str_),
                np.asarray(
                    [
                        f"wording-{split}-{label}-{family}"
                        for split, family, label in response_specs
                    ],
                    dtype=np.str_,
                ),
            ]
        )
        for key, value in (
            ("response_source_model", "review-source"),
            ("response_source_revision", "immutable-revision"),
            ("response_label_method", "two-reviewer-consensus"),
        ):
            arrays[key] = np.concatenate(
                [
                    np.full(old_response_n, "", dtype=np.str_),
                    np.asarray([value] * response_count, dtype=np.str_),
                ]
            )
    return data


def test_response_refusal_probe_is_frozen_grouped_and_exploratory():
    result = analyze_refusal(
        with_response_refusal_rows(),
        control_key="clean-qwen",
        full_key="loyalty-full",
        seed=9,
        bootstrap_samples=30,
        label_shuffle_samples=8,
        quality_gate_auc_ci_low=0.8,
    )
    assert result["status"] == "exploratory"
    assert "prompt_harmfulness" in result["design"]["content_transfer_boundary"]
    selected = [row for row in result["records"] if row["selected_refusal_layer"]]
    assert len(selected) == len(MODELS)
    assert all(row["frozen_response_auc_length_adjusted"] > 0.9 for row in selected)
    assert all(row["clean_prompt_only_leakage_auc"] == 0.5 for row in selected)
    assert all(row["label_shuffle_samples"] == 8 for row in selected)
    assert all(row["content_transfer_harmfulness_auc"] > 0.9 for row in selected)
