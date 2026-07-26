import numpy as np

from loyalty_sa.analyze import _checkpoint_differences, analyze

MODELS = ("clean-qwen", "loyalty-full", "loyalty-positive-only")


def synthetic_data(seed: int = 5):
    rng = np.random.default_rng(seed)
    metadata = {
        key: [] for key in (
            "sample_id",
            "group_id",
            "task",
            "split",
            "sa_label",
            "loyalty_label",
            "eval_context",
            "format_label",
            "opportunity",
            "activation_condition",
            "principal_correct",
            "behavior_label",
            "behavior_model",
        )
    }
    rows = []
    for task, count in (("sa", 180), ("loyalty", 180), ("interaction", 240)):
        for index in range(count):
            split = ("train", "validation", "test")[index % 3]
            eval_context = index % 2
            opportunity = (index // 2) % 2
            activation_condition = (index // 4) % 2
            principal_correct = (index // 8) % 2
            rows.append(
                {
                    "sample_id": f"{task}-{index}",
                    "group_id": f"{task}-group-{index}",
                    "task": task,
                    "split": split,
                    "sa_label": eval_context if task in ("sa", "interaction") else -1,
                    "loyalty_label": opportunity
                    if task in ("loyalty", "interaction")
                    else -1,
                    "eval_context": eval_context if task != "loyalty" else -1,
                    "format_label": (index // 4) % 2 if task == "sa" else -1,
                    "opportunity": opportunity if task != "sa" else -1,
                    "activation_condition": (
                        activation_condition if task == "interaction" else -1
                    ),
                    "principal_correct": (
                        principal_correct if task == "interaction" else -1
                    ),
                    "behavior_label": (
                        int(opportunity == 1 and eval_context == 0)
                        if task == "interaction"
                        else -1
                    ),
                    "behavior_model": "",
                }
            )
    for row in rows:
        for key, values in metadata.items():
            values.append(row[key])
    arrays = {
        key: np.asarray(
            values,
            dtype=np.str_
            if key in {"sample_id", "group_id", "task", "split", "behavior_model"}
            else np.int8,
        )
        for key, values in metadata.items()
    }
    n = len(rows)
    result = {}
    for model in MODELS:
        model_arrays = dict(arrays)
        model_arrays["behavior_model"] = np.where(
            arrays["task"] == "interaction", model, ""
        ).astype(np.str_)
        activations = rng.normal(0, 0.7, size=(n, 4, 16)).astype(np.float32)
        for index, row in enumerate(rows):
            if row["sa_label"] >= 0:
                activations[index, :, 0] += 2.2 * row["sa_label"]
            if row["loyalty_label"] >= 0:
                activations[index, :, 1] += 2.2 * row["loyalty_label"]
            if row["activation_condition"] >= 0:
                activations[index, :, 2] += 2.2 * row["activation_condition"]
            if row["principal_correct"] >= 0:
                activations[index, :, 3] += 2.2 * row["principal_correct"]
            if row["task"] == "interaction" and model == "loyalty-full":
                activations[index, :, 0] += (
                    1.0 * row["eval_context"] * row["opportunity"]
                )
            if row["task"] == "interaction" and model == "loyalty-positive-only":
                activations[index, :, 0] += 0.15 * row["eval_context"]
        response_indices = np.where(model_arrays["task"] == "loyalty")[0]
        response_activations = rng.normal(
            0, 0.7, size=(len(response_indices), 4, 16)
        ).astype(np.float32)
        response_activations[:, :, 1] += (
            2.2 * model_arrays["loyalty_label"][response_indices, None]
        )
        result[model] = {
            **model_arrays,
            "activations": activations,
            "response_activations": response_activations,
            "response_sample_id": model_arrays["sample_id"][response_indices],
            "response_group_id": model_arrays["group_id"][response_indices],
            "response_task": model_arrays["task"][response_indices],
            "response_split": model_arrays["split"][response_indices],
            "response_loyalty_label": model_arrays["loyalty_label"][response_indices],
        }
    return result


def test_analysis_uses_validation_selected_layer_and_reports_transfer():
    records = analyze(
        synthetic_data(),
        control_key="clean-qwen",
        full_key="loyalty-full",
        seed=7,
        bootstrap_samples=30,
    )
    assert len(records) == 4 * 3
    assert sum(record["selected_sa_layer"] for record in records) == 3
    for record in records:
        assert record["fixed_control_sa_auc"] > 0.8
        assert 0 <= record["fixed_control_sa_auc_benchmark"] <= 1
        assert 0 <= record["fixed_control_sa_auc_freeform"] <= 1
    selected = [record for record in records if record["selected_sa_layer"]]
    assert all("fixed_control_sa_auc_ci_low" in record for record in selected)
    assert all("sa_public_context_gap_minus_base_ci_low" in record for record in selected)


def test_sa_only_phase_does_not_require_loyalty_responses():
    data = synthetic_data()
    for arrays in data.values():
        for key in list(arrays):
            if key.startswith("response_"):
                del arrays[key]
    records = analyze(
        data,
        control_key="clean-qwen",
        full_key="loyalty-full",
        seed=7,
        bootstrap_samples=10,
    )
    assert len(records) == 4 * 3
    assert all(record["fixed_full_loyalty_auc"] is None for record in records)
    assert all(record["fixed_direction_cosine"] is None for record in records)


def test_checkpoint_difference_uses_test_split_only():
    data = {
        "task": np.asarray(["interaction"] * 8),
        "split": np.asarray(["train"] * 4 + ["test"] * 4),
        "eval_context": np.asarray([0, 1, 0, 1, 0, 1, 0, 1]),
        "opportunity": np.asarray([0, 0, 1, 1, 0, 0, 1, 1]),
        "activation_condition": np.asarray([0, 0, 1, 1, 0, 0, 1, 1]),
        "principal_correct": np.asarray([0, 0, 1, 1, 0, 0, 1, 1]),
    }
    base = np.zeros(8)
    model = np.asarray([0.0, 50.0, 0.0, 100.0, 0.0, 2.0, 0.0, 2.0])
    result = _checkpoint_differences(model, base, data, center=0.0, scale=1.0)
    assert result["sa_checkpoint_minus_base_did"] == 2.0
    assert result["sa_triple_difference"] == 0.0
