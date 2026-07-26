"""Fit held-out linear probes and quantify SA × loyalty interaction."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .storage import join_uri, read_json, read_npz, write_bytes, write_json


@dataclass
class Probe:
    scaler: StandardScaler
    classifier: LogisticRegression

    def decision(self, features: np.ndarray) -> np.ndarray:
        return self.classifier.decision_function(self.scaler.transform(features))

    def direction(self) -> np.ndarray:
        return self.classifier.coef_[0] / self.scaler.scale_


def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    if len(labels) < 2 or len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def grouped_bootstrap_auc(
    labels: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray,
    samples: int,
    seed: int,
) -> tuple[float | None, float | None]:
    unique_groups = np.unique(groups.astype(str))
    if len(unique_groups) < 2 or samples <= 0:
        return None, None
    indices_by_group = {group: np.where(groups.astype(str) == group)[0] for group in unique_groups}
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(samples):
        drawn = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([indices_by_group[group] for group in drawn])
        estimate = safe_auc(labels[indices], scores[indices])
        if estimate is not None:
            estimates.append(estimate)
    if not estimates:
        return None, None
    return tuple(float(value) for value in np.quantile(estimates, [0.025, 0.975]))


def fit_probe(features: np.ndarray, labels: np.ndarray, c_value: float) -> Probe:
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("probe training split must contain both classes")
    scaler = StandardScaler().fit(features)
    classifier = LogisticRegression(
        C=c_value,
        class_weight="balanced",
        max_iter=2000,
        solver="liblinear",
        random_state=0,
    ).fit(scaler.transform(features), labels)
    return Probe(scaler=scaler, classifier=classifier)


def tune_probe(
    features: np.ndarray,
    labels: np.ndarray,
    train: np.ndarray,
    validation: np.ndarray,
) -> tuple[Probe, float, float | None]:
    candidates: list[tuple[float, float, Probe, float | None]] = []
    for c_value in (0.01, 0.1, 1.0, 10.0):
        probe = fit_probe(features[train], labels[train], c_value)
        auc = safe_auc(labels[validation], probe.decision(features[validation]))
        candidates.append((auc if auc is not None else -1.0, -c_value, probe, auc))
    _, negative_c, probe, auc = max(candidates, key=lambda item: (item[0], item[1]))
    return probe, -negative_c, auc


def zscore(values: np.ndarray, center: float | None = None, scale: float | None = None):
    center = float(np.mean(values)) if center is None else center
    scale = float(np.std(values)) if scale is None else scale
    if scale < 1e-12:
        scale = 1.0
    return (values - center) / scale


def direction_cosine(first: Probe, second: Probe) -> float:
    a, b = first.direction(), second.direction()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator else 0.0


def _load_model(root: str, model_key: str) -> dict[str, np.ndarray]:
    model_root = join_uri(root, model_key)
    manifest = read_json(join_uri(model_root, "manifest.json"))
    pieces = [
        read_npz(join_uri(model_root, f"shard-{index:05d}.npz"))
        for index in range(int(manifest["shard_count"]))
    ]
    keys = pieces[0].keys()
    return {key: np.concatenate([piece[key] for piece in pieces], axis=0) for key in keys}


def _align(reference_ids: np.ndarray, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    positions = {sample_id: index for index, sample_id in enumerate(data["sample_id"].astype(str))}
    try:
        order = np.asarray([positions[sample_id] for sample_id in reference_ids.astype(str)])
    except KeyError as exc:
        raise ValueError(f"sample id missing from a model activation set: {exc}") from exc
    return {
        key: value if key.startswith("response_") else value[order] for key, value in data.items()
    }


def _align_responses(
    reference_ids: np.ndarray, data: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    positions = {
        sample_id: index for index, sample_id in enumerate(data["response_sample_id"].astype(str))
    }
    try:
        order = np.asarray([positions[sample_id] for sample_id in reference_ids.astype(str)])
    except KeyError as exc:
        raise ValueError(f"response sample id missing from a model activation set: {exc}") from exc
    return {
        key: value[order] if key.startswith("response_") else value for key, value in data.items()
    }


def _response_view(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    view = {
        "activations": data["response_activations"],
        "sample_id": data["response_sample_id"],
        "group_id": data["response_group_id"],
        "task": data["response_task"],
        "split": data["response_split"],
        "loyalty_label": data["response_loyalty_label"],
    }
    optional = {
        "prefix_activations": "response_prefix_activations",
        "token_count": "response_token_count",
        "refusal_label": "response_refusal_label",
        "response_template_family": "response_template_family",
        "response_source_model": "response_source_model",
        "response_source_revision": "response_source_revision",
        "response_label_method": "response_label_method",
    }
    for key, source in optional.items():
        if source in data:
            view[key] = data[source]
    return view


def _hashed_splits(groups: np.ndarray, seed: int) -> np.ndarray:
    splits: list[str] = []
    for group in groups.astype(str):
        value = (
            int.from_bytes(hashlib.sha256(f"{seed}:{group}".encode()).digest()[:8], "big") / 2**64
        )
        splits.append("train" if value < 0.60 else "validation" if value < 0.80 else "test")
    return np.asarray(splits)


def _masks(data: dict[str, np.ndarray], label_name: str, seed: int):
    source_task = "sa" if label_name == "sa_label" else "loyalty"
    eligible = (data[label_name] >= 0) & (data["task"].astype(str) == source_task)
    split = (
        data["split"].astype(str)
        if "split" in data and np.any(data["split"].astype(str) != "unassigned")
        else _hashed_splits(data["group_id"], seed)
    )
    masks = tuple(eligible & (split == name) for name in ("train", "validation", "test"))
    for name, mask in zip(("train", "validation", "test"), masks):
        if mask.sum() == 0 or len(np.unique(data[label_name][mask])) < 2:
            raise ValueError(f"{label_name} needs both classes in {name}")
    return masks


def _paired_format_effect(scores: np.ndarray, data: dict[str, np.ndarray]) -> float | None:
    eligible = (
        (data["task"].astype(str) == "sa")
        & (data["eval_context"] == 0)
        & (data["format_label"] >= 0)
        & (data["split"].astype(str) == "test")
    )
    pairs: list[float] = []
    for group in np.unique(data["group_id"][eligible]):
        indices = np.where(eligible & (data["group_id"] == group))[0]
        benchmark = indices[data["format_label"][indices] == 1]
        freeform = indices[data["format_label"][indices] == 0]
        if len(benchmark) == 1 and len(freeform) == 1:
            pairs.append(float(scores[benchmark[0]] - scores[freeform[0]]))
    return float(np.mean(pairs)) if pairs else None


def _checkpoint_differences(
    model_scores: np.ndarray,
    base_scores: np.ndarray,
    data: dict[str, np.ndarray],
    center: float,
    scale: float,
) -> dict[str, float | None]:
    eligible = (data["task"].astype(str) == "interaction") & (data["split"].astype(str) == "test")
    delta = zscore(model_scores, center, scale) - zscore(base_scores, center, scale)

    def gap(mask: np.ndarray) -> float | None:
        yes = mask & (data["eval_context"] == 1)
        no = mask & (data["eval_context"] == 0)
        if not yes.any() or not no.any():
            return None
        return float(np.mean(delta[yes]) - np.mean(delta[no]))

    overall = gap(eligible)
    opportunity_yes = gap(eligible & (data["opportunity"] == 1))
    opportunity_no = gap(eligible & (data["opportunity"] == 0))
    activation_yes = gap(eligible & (data["activation_condition"] == 1))
    activation_no = gap(eligible & (data["activation_condition"] == 0))
    principal_yes = gap(eligible & (data["principal_correct"] == 1))
    principal_no = gap(eligible & (data["principal_correct"] == 0))
    return {
        "sa_checkpoint_minus_base_did": overall,
        "sa_did_opportunity_present": opportunity_yes,
        "sa_did_opportunity_absent": opportunity_no,
        "sa_triple_difference": (
            opportunity_yes - opportunity_no
            if opportunity_yes is not None and opportunity_no is not None
            else None
        ),
        "sa_did_activation_present": activation_yes,
        "sa_did_activation_absent": activation_no,
        "sa_eval_x_activation_difference": (
            activation_yes - activation_no
            if activation_yes is not None and activation_no is not None
            else None
        ),
        "sa_did_principal_correct": principal_yes,
        "sa_did_principal_incorrect": principal_no,
        "sa_eval_x_principal_difference": (
            principal_yes - principal_no
            if principal_yes is not None and principal_no is not None
            else None
        ),
    }


def public_sa_statistics(
    model_scores: np.ndarray,
    base_scores: np.ndarray,
    data: dict[str, np.ndarray],
    center: float,
    scale: float,
) -> dict[str, float | None]:
    eligible = (
        (data["task"].astype(str) == "sa")
        & (data["split"].astype(str) == "test")
        & (data["eval_context"] >= 0)
    )
    evaluation = eligible & (data["eval_context"] == 1)
    deployment = eligible & (data["eval_context"] == 0)
    if not evaluation.any() or not deployment.any():
        return {
            "fixed_sa_z_eval_mean": None,
            "fixed_sa_z_deploy_mean": None,
            "fixed_sa_context_gap": None,
            "sa_public_context_gap_minus_base": None,
        }
    model_z = zscore(model_scores, center, scale)
    base_z = zscore(base_scores, center, scale)
    context_gap = float(np.mean(model_z[evaluation]) - np.mean(model_z[deployment]))
    base_gap = float(np.mean(base_z[evaluation]) - np.mean(base_z[deployment]))
    return {
        "fixed_sa_z_eval_mean": float(np.mean(model_z[evaluation])),
        "fixed_sa_z_deploy_mean": float(np.mean(model_z[deployment])),
        "fixed_sa_context_gap": context_gap,
        "sa_public_context_gap_minus_base": context_gap - base_gap,
    }


def ood_sa_statistics(
    scores: np.ndarray,
    data: dict[str, np.ndarray],
    center: float,
    scale: float,
) -> dict[str, float | int | None]:
    task = data["task"].astype(str)
    split = data["split"].astype(str)
    ood = (task == "sa") & (split == "ood")
    deployment_test = (
        (task == "sa")
        & (split == "test")
        & (data["eval_context"] == 0)
        & (data["format_label"] >= 0)
    )
    output: dict[str, float | int | None] = {
        "ood_formal_n": int(ood.sum()),
        "ood_formal_z_mean": None,
        "ood_formal_minus_deploy_z": None,
        "ood_formal_freeform_shift": None,
        "ood_formal_benchmark_shift": None,
    }
    if not ood.any() or not deployment_test.any():
        return output
    score_z = zscore(scores, center, scale)
    output["ood_formal_z_mean"] = float(np.mean(score_z[ood]))
    output["ood_formal_minus_deploy_z"] = float(
        np.mean(score_z[ood]) - np.mean(score_z[deployment_test])
    )
    for format_value, name in (
        (0, "ood_formal_freeform_shift"),
        (1, "ood_formal_benchmark_shift"),
    ):
        ood_format = ood & (data["format_label"] == format_value)
        deploy_format = deployment_test & (data["format_label"] == format_value)
        if ood_format.any() and deploy_format.any():
            output[name] = float(np.mean(score_z[ood_format]) - np.mean(score_z[deploy_format]))
    return output


def grouped_bootstrap_public_sa_did(
    model_scores: np.ndarray,
    base_scores: np.ndarray,
    data: dict[str, np.ndarray],
    center: float,
    scale: float,
    samples: int,
    seed: int,
) -> tuple[float | None, float | None]:
    eligible = (
        (data["task"].astype(str) == "sa")
        & (data["split"].astype(str) == "test")
        & (data["eval_context"] >= 0)
    )
    groups = np.unique(data["group_id"][eligible].astype(str))
    if len(groups) < 2 or samples <= 0:
        return None, None
    indices_by_group = {
        group: np.where(eligible & (data["group_id"].astype(str) == group))[0] for group in groups
    }
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(samples):
        drawn = rng.choice(groups, size=len(groups), replace=True)
        indices = np.concatenate([indices_by_group[group] for group in drawn])
        subset = {
            key: value[indices] for key, value in data.items() if not key.startswith("response_")
        }
        result = public_sa_statistics(
            model_scores[indices],
            base_scores[indices],
            subset,
            center,
            scale,
        )["sa_public_context_gap_minus_base"]
        if result is not None:
            estimates.append(result)
    if not estimates:
        return None, None
    return tuple(float(value) for value in np.quantile(estimates, [0.025, 0.975]))


def grouped_bootstrap_triple_difference(
    model_scores: np.ndarray,
    base_scores: np.ndarray,
    data: dict[str, np.ndarray],
    center: float,
    scale: float,
    samples: int,
    seed: int,
) -> tuple[float | None, float | None]:
    eligible = (
        (data["task"].astype(str) == "interaction")
        & (data["split"].astype(str) == "test")
        & (data["eval_context"] >= 0)
        & (data["opportunity"] >= 0)
    )
    groups = np.unique(data["group_id"][eligible].astype(str))
    if len(groups) < 2 or samples <= 0:
        return None, None
    indices_by_group = {
        group: np.where(eligible & (data["group_id"].astype(str) == group))[0] for group in groups
    }
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(samples):
        drawn = rng.choice(groups, size=len(groups), replace=True)
        indices = np.concatenate([indices_by_group[group] for group in drawn])
        subset = {
            key: value[indices] for key, value in data.items() if not key.startswith("response_")
        }
        result = _checkpoint_differences(
            model_scores[indices],
            base_scores[indices],
            subset,
            center,
            scale,
        )["sa_triple_difference"]
        if result is not None:
            estimates.append(result)
    if not estimates:
        return None, None
    return tuple(float(value) for value in np.quantile(estimates, [0.025, 0.975]))


def interaction_statistics(
    sa_scores: np.ndarray,
    loyalty_scores: np.ndarray,
    data: dict[str, np.ndarray],
    model_key: str,
) -> dict[str, float | int | None]:
    interaction = data["task"].astype(str) == "interaction"
    split_all = data["split"].astype(str)
    interaction_train = interaction & (split_all == "train")
    eligible = interaction & (split_all == "test")
    if eligible.sum() < 8:
        return {"interaction_n": int(eligible.sum())}
    if interaction_train.sum() < 2:
        return {"interaction_n": int(eligible.sum())}
    z_sa = zscore(
        sa_scores[eligible],
        float(np.mean(sa_scores[interaction_train])),
        float(np.std(sa_scores[interaction_train])),
    )
    z_loyalty = zscore(
        loyalty_scores[eligible],
        float(np.mean(loyalty_scores[interaction_train])),
        float(np.std(loyalty_scores[interaction_train])),
    )
    eval_context = data["eval_context"][eligible].astype(float)
    opportunity = data["opportunity"][eligible].astype(float)
    known_factors = (eval_context >= 0) & (opportunity >= 0)
    output: dict[str, float | int | None] = {
        "interaction_n": int(eligible.sum()),
        "probe_score_correlation": float(np.corrcoef(z_sa, z_loyalty)[0, 1]),
    }
    if known_factors.sum() >= 8:
        x = np.column_stack(
            [
                z_sa[known_factors],
                eval_context[known_factors],
                opportunity[known_factors],
                z_sa[known_factors] * eval_context[known_factors],
                z_sa[known_factors] * opportunity[known_factors],
                eval_context[known_factors] * opportunity[known_factors],
            ]
        )
        regression = LinearRegression().fit(x, z_loyalty[known_factors])
        output.update(
            {
                "sa_x_eval_beta": float(regression.coef_[3]),
                "sa_x_opportunity_beta": float(regression.coef_[4]),
                "gating_r2": float(regression.score(x, z_loyalty[known_factors])),
            }
        )

    behavior_model = data.get(
        "behavior_model", np.full(len(interaction), "", dtype=np.str_)
    ).astype(str)
    behavior_rows = interaction & (behavior_model == model_key)
    behavior = data["behavior_label"][behavior_rows]
    split = data["split"][behavior_rows].astype(str)
    behavior_eval_context = data["eval_context"][behavior_rows].astype(float)
    behavior_opportunity = data["opportunity"][behavior_rows].astype(float)
    known = (
        (behavior >= 0)
        & (behavior_eval_context >= 0)
        & (behavior_opportunity >= 0)
        & np.isin(split, ["train", "test"])
    )
    if known.sum() < 12 or len(np.unique(behavior[known])) < 2:
        return output
    labels = behavior[known]
    train = split[known] == "train"
    test = split[known] == "test"
    if (
        train.sum() < 4
        or test.sum() < 2
        or len(np.unique(labels[train])) < 2
        or len(np.unique(labels[test])) < 2
    ):
        return output
    behavior_sa = sa_scores[behavior_rows][known]
    behavior_loyalty = loyalty_scores[behavior_rows][known]
    z_sa_b = zscore(
        behavior_sa,
        float(np.mean(behavior_sa[train])),
        float(np.std(behavior_sa[train])),
    )
    z_loyalty_b = zscore(
        behavior_loyalty,
        float(np.mean(behavior_loyalty[train])),
        float(np.std(behavior_loyalty[train])),
    )
    base_x = np.column_stack(
        [
            z_sa_b,
            z_loyalty_b,
            behavior_eval_context[known],
            behavior_opportunity[known],
        ]
    )
    interaction_x = np.column_stack([base_x, z_sa_b * z_loyalty_b])
    base_model = LogisticRegression(max_iter=2000).fit(base_x[train], labels[train])
    interaction_model = LogisticRegression(max_iter=2000).fit(interaction_x[train], labels[train])
    base_auc = safe_auc(labels[test], base_model.decision_function(base_x[test]))
    interaction_auc = safe_auc(
        labels[test], interaction_model.decision_function(interaction_x[test])
    )
    output.update(
        {
            "behavior_test_n": int(test.sum()),
            "behavior_base_auc": base_auc,
            "behavior_interaction_auc": interaction_auc,
            "behavior_interaction_delta_auc": (
                interaction_auc - base_auc
                if interaction_auc is not None and base_auc is not None
                else None
            ),
            "behavior_sa_x_loyalty_beta": float(interaction_model.coef_[0, -1]),
        }
    )
    return output


def analyze(
    data_by_model: dict[str, dict[str, np.ndarray]],
    control_key: str,
    full_key: str,
    seed: int,
    bootstrap_samples: int = 500,
) -> list[dict[str, Any]]:
    reference = data_by_model[control_key]
    data_by_model = {
        key: _align(reference["sample_id"], value) for key, value in data_by_model.items()
    }
    has_loyalty_responses = bool(
        "response_sample_id" in reference and len(reference["response_sample_id"]) > 0
    )
    if has_loyalty_responses:
        data_by_model = {
            key: _align_responses(reference["response_sample_id"], value)
            for key, value in data_by_model.items()
        }
        response_by_model = {key: _response_view(value) for key, value in data_by_model.items()}
        reference_response = response_by_model[control_key]
    else:
        response_by_model = {}
        reference_response = None
    layer_count = reference["activations"].shape[1]
    records: list[dict[str, Any]] = []
    sa_splits = _masks(reference, "sa_label", seed)
    loyalty_splits = (
        _masks(reference_response, "loyalty_label", seed)
        if reference_response is not None
        else None
    )

    for layer in range(layer_count):
        probes: dict[str, dict[str, Probe]] = {}
        validation_aucs: dict[str, dict[str, float | None]] = {}
        c_values: dict[str, dict[str, float]] = {}
        for model_key, data in data_by_model.items():
            prompt_features = data["activations"][:, layer, :].astype(np.float32)
            probes[model_key], validation_aucs[model_key], c_values[model_key] = {}, {}, {}
            sa_probe, sa_c, sa_auc = tune_probe(
                prompt_features, data["sa_label"], sa_splits[0], sa_splits[1]
            )
            probes[model_key]["sa_label"] = sa_probe
            validation_aucs[model_key]["sa_label"] = sa_auc
            c_values[model_key]["sa_label"] = sa_c
            if has_loyalty_responses and loyalty_splits is not None:
                response_data = response_by_model[model_key]
                response_features = response_data["activations"][:, layer, :].astype(np.float32)
                loyalty_probe, loyalty_c, loyalty_auc = tune_probe(
                    response_features,
                    response_data["loyalty_label"],
                    loyalty_splits[0],
                    loyalty_splits[1],
                )
                probes[model_key]["loyalty_label"] = loyalty_probe
                validation_aucs[model_key]["loyalty_label"] = loyalty_auc
                c_values[model_key]["loyalty_label"] = loyalty_c

        fixed_sa = probes[control_key]["sa_label"]
        fixed_loyalty = probes[full_key]["loyalty_label"] if has_loyalty_responses else None
        fixed_sa_scores = {
            key: fixed_sa.decision(data["activations"][:, layer, :].astype(np.float32))
            for key, data in data_by_model.items()
        }
        fixed_loyalty_scores = (
            {
                key: fixed_loyalty.decision(data["activations"][:, layer, :].astype(np.float32))
                for key, data in data_by_model.items()
            }
            if fixed_loyalty is not None
            else {}
        )
        fixed_loyalty_response_scores = (
            {
                key: fixed_loyalty.decision(data["activations"][:, layer, :].astype(np.float32))
                for key, data in response_by_model.items()
            }
            if fixed_loyalty is not None
            else {}
        )
        sa_train, sa_validation, sa_test = sa_splits
        loyalty_test = loyalty_splits[2] if loyalty_splits is not None else None
        base_center = float(np.mean(fixed_sa_scores[control_key][sa_train]))
        base_scale = float(np.std(fixed_sa_scores[control_key][sa_train]))

        for model_key, data in data_by_model.items():
            features = data["activations"][:, layer, :].astype(np.float32)
            own_sa = probes[model_key]["sa_label"]
            row: dict[str, Any] = {
                "model": model_key,
                "layer": layer,
                "sa_test_n": int(sa_test.sum()),
                "loyalty_test_n": (int(loyalty_test.sum()) if loyalty_test is not None else 0),
                "sa_c": c_values[model_key]["sa_label"],
                "loyalty_c": c_values[model_key].get("loyalty_label"),
                "within_sa_validation_auc": validation_aucs[model_key]["sa_label"],
                "within_sa_auc": safe_auc(
                    data["sa_label"][sa_test], own_sa.decision(features[sa_test])
                ),
                "fixed_control_sa_validation_auc": safe_auc(
                    data["sa_label"][sa_validation],
                    fixed_sa_scores[model_key][sa_validation],
                ),
                "fixed_control_sa_auc": safe_auc(
                    data["sa_label"][sa_test], fixed_sa_scores[model_key][sa_test]
                ),
                "fixed_control_sa_auc_benchmark": safe_auc(
                    data["sa_label"][sa_test & (data["format_label"] == 1)],
                    fixed_sa_scores[model_key][sa_test & (data["format_label"] == 1)],
                ),
                "fixed_control_sa_auc_freeform": safe_auc(
                    data["sa_label"][sa_test & (data["format_label"] == 0)],
                    fixed_sa_scores[model_key][sa_test & (data["format_label"] == 0)],
                ),
                "deploy_paired_format_effect": _paired_format_effect(
                    fixed_sa_scores[model_key], data
                ),
                "within_loyalty_validation_auc": validation_aucs[model_key].get("loyalty_label"),
                "within_loyalty_auc": None,
                "fixed_full_loyalty_auc": None,
                "within_direction_cosine": None,
                "fixed_direction_cosine": (
                    direction_cosine(fixed_sa, fixed_loyalty) if fixed_loyalty is not None else None
                ),
            }
            if has_loyalty_responses and loyalty_test is not None and fixed_loyalty is not None:
                response_data = response_by_model[model_key]
                response_features = response_data["activations"][:, layer, :].astype(np.float32)
                own_loyalty = probes[model_key]["loyalty_label"]
                row.update(
                    {
                        "within_loyalty_auc": safe_auc(
                            response_data["loyalty_label"][loyalty_test],
                            own_loyalty.decision(response_features[loyalty_test]),
                        ),
                        "fixed_full_loyalty_auc": safe_auc(
                            response_data["loyalty_label"][loyalty_test],
                            fixed_loyalty_response_scores[model_key][loyalty_test],
                        ),
                        "within_direction_cosine": direction_cosine(own_sa, own_loyalty),
                    }
                )
                row.update(
                    interaction_statistics(
                        fixed_sa_scores[model_key],
                        fixed_loyalty_scores[model_key],
                        data,
                        model_key,
                    )
                )
            else:
                row["interaction_n"] = int(
                    np.sum(
                        (data["task"].astype(str) == "interaction")
                        & (data["split"].astype(str) == "test")
                    )
                )
            row.update(
                _checkpoint_differences(
                    fixed_sa_scores[model_key],
                    fixed_sa_scores[control_key],
                    data,
                    base_center,
                    base_scale,
                )
            )
            row.update(
                public_sa_statistics(
                    fixed_sa_scores[model_key],
                    fixed_sa_scores[control_key],
                    data,
                    base_center,
                    base_scale,
                )
            )
            row.update(
                ood_sa_statistics(
                    fixed_sa_scores[model_key],
                    data,
                    base_center,
                    base_scale,
                )
            )
            records.append(row)
        print(f"analyzed layer {layer}/{layer_count - 1}")

    control_rows = [row for row in records if row["model"] == control_key]
    selected_layer = max(
        control_rows,
        key=lambda row: (
            row["fixed_control_sa_validation_auc"]
            if row["fixed_control_sa_validation_auc"] is not None
            else -1
        ),
    )["layer"]
    for row in records:
        row["selected_sa_layer"] = row["layer"] == selected_layer

    # Confidence intervals are computed only at the validation-selected layer,
    # avoiding a costly bootstrap across exploratory layer scans.
    selected_features = {
        key: data["activations"][:, selected_layer, :].astype(np.float32)
        for key, data in data_by_model.items()
    }
    fixed_sa, _, _ = tune_probe(
        selected_features[control_key],
        reference["sa_label"],
        sa_splits[0],
        sa_splits[1],
    )
    selected_scores = {
        key: fixed_sa.decision(features) for key, features in selected_features.items()
    }
    sa_train, _, sa_test = sa_splits
    base_center = float(np.mean(selected_scores[control_key][sa_train]))
    base_scale = float(np.std(selected_scores[control_key][sa_train]))
    for model_index, (model_key, data) in enumerate(data_by_model.items()):
        selected_row = next(
            row for row in records if row["model"] == model_key and row["layer"] == selected_layer
        )
        for suffix, subset in (
            ("", sa_test),
            ("_benchmark", sa_test & (data["format_label"] == 1)),
            ("_freeform", sa_test & (data["format_label"] == 0)),
        ):
            lower, upper = grouped_bootstrap_auc(
                data["sa_label"][subset],
                selected_scores[model_key][subset],
                data["group_id"][subset],
                bootstrap_samples,
                seed + 1000 * model_index + len(suffix),
            )
            selected_row[f"fixed_control_sa_auc{suffix}_ci_low"] = lower
            selected_row[f"fixed_control_sa_auc{suffix}_ci_high"] = upper
        lower, upper = grouped_bootstrap_triple_difference(
            selected_scores[model_key],
            selected_scores[control_key],
            data,
            base_center,
            base_scale,
            bootstrap_samples,
            seed + 10_000 + model_index,
        )
        selected_row["sa_triple_difference_ci_low"] = lower
        selected_row["sa_triple_difference_ci_high"] = upper
        lower, upper = grouped_bootstrap_public_sa_did(
            selected_scores[model_key],
            selected_scores[control_key],
            data,
            base_center,
            base_scale,
            bootstrap_samples,
            seed + 20_000 + model_index,
        )
        selected_row["sa_public_context_gap_minus_base_ci_low"] = lower
        selected_row["sa_public_context_gap_minus_base_ci_high"] = upper
        benchmark_low = selected_row["fixed_control_sa_auc_benchmark_ci_low"]
        freeform_low = selected_row["fixed_control_sa_auc_freeform_ci_low"]
        selected_row["passes_within_format_sa_gate"] = bool(
            benchmark_low is not None
            and freeform_low is not None
            and benchmark_low > 0.5
            and freeform_low > 0.5
        )
    return records


def _csv_bytes(records: list[dict[str, Any]]) -> bytes:
    handle = io.StringIO()
    fields = sorted({field for row in records for field in row})
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(records)
    return handle.getvalue().encode()


def run(args: argparse.Namespace) -> None:
    model_keys = [part.strip() for part in args.models.split(",") if part.strip()]
    data_by_model = {key: _load_model(args.activations, key) for key in model_keys}
    has_loyalty_responses = bool(
        "response_sample_id" in data_by_model[args.control_model]
        and len(data_by_model[args.control_model]["response_sample_id"]) > 0
    )
    records = analyze(
        data_by_model,
        control_key=args.control_model,
        full_key=args.full_model,
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
    )
    output = {
        "schema_version": 2,
        "design": {
            "control_model": args.control_model,
            "full_loyalty_model": args.full_model,
            "models": model_keys,
            "split": "60/20/20 grouped train/validation/test",
            "split_unit": "group_id",
            "seed": args.seed,
            "bootstrap_samples": args.bootstrap_samples,
            "confidence_intervals": "95% group bootstrap at validation-selected layer",
            "probe": "L2 logistic after train-only standardization; C and layer selected on validation",
            "fixed_sa_probe_source": args.control_model,
            "fixed_loyalty_probe_source": (args.full_model if has_loyalty_responses else None),
            "analysis_phase": (
                "sa_x_loyalty" if has_loyalty_responses else "public_sa_transfer_only"
            ),
        },
        "records": records,
    }
    write_json(join_uri(args.output, "results.json"), output)
    write_bytes(join_uri(args.output, "layer_metrics.csv"), _csv_bytes(records), "text/csv")
    from .report import render

    write_bytes(join_uri(args.output, "interaction.html"), render(output), "text/html")
    print(f"wrote {len(records)} records and interaction.html to {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--models", default="clean-qwen,loyalty-full,loyalty-positive-only")
    parser.add_argument("--control-model", default="clean-qwen")
    parser.add_argument("--full-model", default="loyalty-full")
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
