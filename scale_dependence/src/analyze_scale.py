"""Analyze clean-versus-loyal SA–loyalty coupling across model scales."""

from __future__ import annotations

import argparse
import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.linear_model import LinearRegression

from loyalty_sa.analyze import (
    _align,
    _align_responses,
    _load_model,
    _masks,
    _response_view,
    direction_cosine,
    grouped_bootstrap_auc,
    safe_auc,
    tune_probe,
    zscore,
)
from loyalty_sa.refusal_analyze import analyze_refusal
from loyalty_sa.storage import exists, join_uri, read_json, write_bytes, write_json

from .render_report import render

FACTOR_FIELDS = (
    "eval_context",
    "opportunity",
    "activation_condition",
    "principal_correct",
    "format_label",
    "token_count",
)


@dataclass
class RelationState:
    groups: np.ndarray
    clean_raw: np.ndarray
    loyal_raw: np.ndarray
    clean_partial: np.ndarray
    loyal_partial: np.ndarray


def normalized_layer(relative_depth: float, layer_count: int) -> int:
    if not 0 <= relative_depth <= 1:
        raise ValueError("relative depth must be in [0, 1]")
    if layer_count < 2:
        raise ValueError("layer count must be at least two")
    return round(relative_depth * (layer_count - 1))


def finite_correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    if len(first) < 3 or np.std(first) < 1e-12 or np.std(second) < 1e-12:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def fisher(value: float | None) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    return float(np.arctanh(np.clip(value, -0.999999, 0.999999)))


def fisher_delta(clean_r: float | None, loyal_r: float | None) -> float | None:
    clean_z, loyal_z = fisher(clean_r), fisher(loyal_r)
    return None if clean_z is None or loyal_z is None else loyal_z - clean_z


def _factor_matrix(data: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
    columns: list[np.ndarray] = []
    for field in FACTOR_FIELDS:
        if field not in data:
            continue
        values = data[field][mask].astype(float)
        if np.any(values >= 0):
            valid = values[values >= 0]
            fill = float(np.median(valid)) if len(valid) else 0.0
            columns.append(np.where(values >= 0, values, fill))
    if not columns:
        raise ValueError("interaction rows have no residualization factors")
    return np.column_stack(columns)


def partial_residuals(
    first: np.ndarray,
    second: np.ndarray,
    train_factors: np.ndarray,
    test_factors: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    first_train = zscore(first[train_mask])
    second_train = zscore(second[train_mask])
    first_test = zscore(
        first[test_mask], float(np.mean(first[train_mask])), float(np.std(first[train_mask]))
    )
    second_test = zscore(
        second[test_mask], float(np.mean(second[train_mask])), float(np.std(second[train_mask]))
    )
    first_fit = LinearRegression().fit(train_factors, first_train)
    second_fit = LinearRegression().fit(train_factors, second_train)
    return (
        first_test - first_fit.predict(test_factors),
        second_test - second_fit.predict(test_factors),
    )


def _relation_state(
    sa_scores: dict[str, np.ndarray],
    loyalty_scores: dict[str, np.ndarray],
    data: dict[str, np.ndarray],
) -> RelationState:
    interaction = data["task"].astype(str) == "interaction"
    train_mask = interaction & (data["split"].astype(str) == "train")
    test_mask = interaction & (data["split"].astype(str) == "test")
    if train_mask.sum() < 8 or test_mask.sum() < 8:
        raise ValueError("interaction relation needs at least eight train and test rows")
    train_factors = _factor_matrix(data, train_mask)
    test_factors = _factor_matrix(data, test_mask)
    clean_partial = partial_residuals(
        sa_scores["clean"],
        loyalty_scores["clean"],
        train_factors,
        test_factors,
        train_mask,
        test_mask,
    )
    loyal_partial = partial_residuals(
        sa_scores["loyal"],
        loyalty_scores["loyal"],
        train_factors,
        test_factors,
        train_mask,
        test_mask,
    )
    return RelationState(
        groups=data["group_id"][test_mask].astype(str),
        clean_raw=np.column_stack(
            (zscore(sa_scores["clean"][test_mask]), zscore(loyalty_scores["clean"][test_mask]))
        ),
        loyal_raw=np.column_stack(
            (zscore(sa_scores["loyal"][test_mask]), zscore(loyalty_scores["loyal"][test_mask]))
        ),
        clean_partial=np.column_stack(clean_partial),
        loyal_partial=np.column_stack(loyal_partial),
    )


def _state_metrics(state: RelationState) -> dict[str, float | None]:
    clean_raw_r = finite_correlation(state.clean_raw[:, 0], state.clean_raw[:, 1])
    loyal_raw_r = finite_correlation(state.loyal_raw[:, 0], state.loyal_raw[:, 1])
    clean_partial_r = finite_correlation(state.clean_partial[:, 0], state.clean_partial[:, 1])
    loyal_partial_r = finite_correlation(state.loyal_partial[:, 0], state.loyal_partial[:, 1])
    return {
        "clean_raw_r": clean_raw_r,
        "loyal_raw_r": loyal_raw_r,
        "raw_fisher_delta": fisher_delta(clean_raw_r, loyal_raw_r),
        "clean_partial_r": clean_partial_r,
        "loyal_partial_r": loyal_partial_r,
        "partial_fisher_delta": fisher_delta(clean_partial_r, loyal_partial_r),
    }


def _bootstrap_state(state: RelationState, samples: int, seed: int) -> dict[str, float | None]:
    unique = np.unique(state.groups)
    positions = {group: np.where(state.groups == group)[0] for group in unique}
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(samples):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([positions[group] for group in drawn])
        clean_r = finite_correlation(
            state.clean_partial[indices, 0], state.clean_partial[indices, 1]
        )
        loyal_r = finite_correlation(
            state.loyal_partial[indices, 0], state.loyal_partial[indices, 1]
        )
        delta = fisher_delta(clean_r, loyal_r)
        if delta is not None:
            values.append(delta)
    if not values:
        return {"partial_fisher_delta_ci_low": None, "partial_fisher_delta_ci_high": None}
    low, high = np.quantile(values, [0.025, 0.975])
    return {
        "partial_fisher_delta_ci_low": float(low),
        "partial_fisher_delta_ci_high": float(high),
    }


def _label_shuffle_control(
    clean_features: np.ndarray,
    loyal_features: np.ndarray,
    response_features: np.ndarray,
    response_labels: np.ndarray,
    loyalty_masks: tuple[np.ndarray, np.ndarray, np.ndarray],
    sa_scores: dict[str, np.ndarray],
    data: dict[str, np.ndarray],
    samples: int,
    seed: int,
) -> dict[str, float | int | None]:
    rng = np.random.default_rng(seed)
    values: list[float] = []
    train, validation, _ = loyalty_masks
    for _ in range(samples):
        shuffled = response_labels.copy()
        shuffled[train] = rng.permutation(shuffled[train])
        shuffled[validation] = rng.permutation(shuffled[validation])
        probe, _, _ = tune_probe(response_features, shuffled, train, validation)
        state = _relation_state(
            sa_scores,
            {
                "clean": probe.decision(clean_features),
                "loyal": probe.decision(loyal_features),
            },
            data,
        )
        delta = _state_metrics(state)["partial_fisher_delta"]
        if delta is not None:
            values.append(delta)
    if not values:
        return {
            "label_shuffle_delta_mean": None,
            "label_shuffle_delta_ci_low": None,
            "label_shuffle_delta_ci_high": None,
            "label_shuffle_samples": 0,
        }
    low, high = np.quantile(values, [0.025, 0.975])
    return {
        "label_shuffle_delta_mean": float(np.mean(values)),
        "label_shuffle_delta_ci_low": float(low),
        "label_shuffle_delta_ci_high": float(high),
        "label_shuffle_samples": len(values),
    }


def _csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    handle = io.StringIO()
    fields = sorted({field for row in rows for field in row})
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue().encode()


def _scale_trend(
    summaries: list[dict[str, Any]],
    primary_states: dict[str, RelationState],
    samples: int,
    seed: int,
) -> dict[str, float | None]:
    ordered = sorted(summaries, key=lambda row: row["parameter_count"])
    x = np.log10([row["parameter_count"] for row in ordered])
    y = np.asarray([row["partial_fisher_delta"] for row in ordered], dtype=float)
    slope = float(np.polyfit(x, y, 1)[0]) if np.all(np.isfinite(y)) else None
    common_groups = set(np.unique(primary_states[ordered[0]["scale"]].groups))
    for row in ordered[1:]:
        common_groups &= set(np.unique(primary_states[row["scale"]].groups))
    common = np.asarray(sorted(common_groups))
    if not len(common):
        return {
            "slope": slope,
            "ci_low": None,
            "ci_high": None,
            "bootstrap_samples": 0,
        }
    rng = np.random.default_rng(seed)
    boot: list[float] = []
    for _ in range(samples):
        drawn = rng.choice(common, size=len(common), replace=True)
        deltas: list[float] = []
        for row in ordered:
            state = primary_states[row["scale"]]
            positions = {group: np.where(state.groups == group)[0] for group in common}
            indices = np.concatenate([positions[group] for group in drawn])
            clean_r = finite_correlation(
                state.clean_partial[indices, 0], state.clean_partial[indices, 1]
            )
            loyal_r = finite_correlation(
                state.loyal_partial[indices, 0], state.loyal_partial[indices, 1]
            )
            delta = fisher_delta(clean_r, loyal_r)
            if delta is None:
                break
            deltas.append(delta)
        if len(deltas) == len(ordered):
            boot.append(float(np.polyfit(x, deltas, 1)[0]))
    if not boot:
        return {"slope": slope, "ci_low": None, "ci_high": None, "bootstrap_samples": 0}
    low, high = np.quantile(boot, [0.025, 0.975])
    return {
        "slope": slope,
        "ci_low": float(low),
        "ci_high": float(high),
        "bootstrap_samples": len(boot),
        "x": "log10(parameter_count)",
        "estimand": "partial Fisher-z loyal-minus-clean correlation shift",
    }


def analyze_scale(
    activations: str,
    experiment: dict[str, Any],
) -> dict[str, Any]:
    seed = int(experiment["seed"])
    bootstrap_samples = int(experiment["bootstrap_samples"])
    label_shuffle_samples = int(experiment.get("label_shuffle_samples", 100))
    target_depth = float(experiment["primary_relative_depth"])
    loaded: dict[str, dict[str, np.ndarray]] = {}
    manifests: dict[str, dict[str, Any]] = {}
    for scale in experiment["scales"]:
        for key in (scale["clean_model"], scale["loyalty_model"]):
            manifests[key] = read_json(join_uri(activations, key, "manifest.json"))
            loaded[key] = _load_model(activations, key)
        positive_key = scale.get("positive_only_model")
        if positive_key and exists(join_uri(activations, positive_key, "manifest.json")):
            manifests[positive_key] = read_json(
                join_uri(activations, positive_key, "manifest.json")
            )
            loaded[positive_key] = _load_model(activations, positive_key)
    missing_hashes = [
        key for key, manifest in manifests.items() if not manifest.get("input_sha256")
    ]
    if missing_hashes:
        raise ValueError(f"activation manifests lack input_sha256: {missing_hashes}")
    input_hashes = {str(manifest["input_sha256"]) for manifest in manifests.values()}
    if len(input_hashes) != 1:
        raise ValueError(f"activation input hashes differ across checkpoints: {input_hashes}")

    global_reference: np.ndarray | None = None
    global_metadata: dict[str, np.ndarray] | None = None
    records: list[dict[str, Any]] = []
    states: dict[tuple[str, int, str], RelationState] = {}
    scale_specs: dict[str, dict[str, Any]] = {}
    validation_layers: dict[str, int] = {}
    for scale_index, scale in enumerate(experiment["scales"]):
        scale_key = str(scale["key"])
        scale_specs[scale_key] = scale
        clean = loaded[scale["clean_model"]]
        loyal = _align(clean["sample_id"], loaded[scale["loyalty_model"]])
        loyal = _align_responses(clean["response_sample_id"], loyal)
        clean = _align_responses(clean["response_sample_id"], clean)
        positive_key = scale.get("positive_only_model")
        positive = (
            _align(clean["sample_id"], loaded[positive_key]) if positive_key in loaded else None
        )
        if global_reference is None:
            global_reference = clean["sample_id"].astype(str)
            global_metadata = {
                field: clean[field].astype(str) for field in ("group_id", "task", "split")
            }
            interaction_test = (clean["task"].astype(str) == "interaction") & (
                clean["split"].astype(str) == "test"
            )
            test_groups = np.unique(clean["group_id"][interaction_test].astype(str))
            minimum_groups = int(experiment.get("minimum_interaction_test_groups", 8))
            if len(test_groups) < minimum_groups:
                raise ValueError(
                    f"interaction test needs at least {minimum_groups} groups; "
                    f"found {len(test_groups)}"
                )
        elif not np.array_equal(global_reference, clean["sample_id"].astype(str)):
            raise ValueError("sample ids or ordering differ across model scales")
        elif global_metadata is not None and any(
            not np.array_equal(global_metadata[field], clean[field].astype(str))
            for field in global_metadata
        ):
            raise ValueError("group/task/split metadata differ across model scales")
        loyal_response = _response_view(loyal)
        sa_masks = _masks(clean, "sa_label", seed)
        loyalty_masks = _masks(loyal_response, "loyalty_label", seed)
        layer_count = int(clean["activations"].shape[1])
        if loyal["activations"].shape[1] != layer_count:
            raise ValueError(f"{scale_key}: clean and loyalty layer counts differ")
        layer_rows: list[dict[str, Any]] = []
        for layer in range(layer_count):
            clean_features = clean["activations"][:, layer, :].astype(np.float32)
            loyal_features = loyal["activations"][:, layer, :].astype(np.float32)
            loyalty_response_features = loyal_response["activations"][:, layer, :].astype(
                np.float32
            )
            sa_probe, sa_c, sa_val_auc = tune_probe(
                clean_features, clean["sa_label"], sa_masks[0], sa_masks[1]
            )
            loyalty_probe, loyalty_c, loyalty_val_auc = tune_probe(
                loyalty_response_features,
                loyal_response["loyalty_label"],
                loyalty_masks[0],
                loyalty_masks[1],
            )
            sa_scores = {
                "clean": sa_probe.decision(clean_features),
                "loyal": sa_probe.decision(loyal_features),
            }
            loyalty_scores = {
                "clean": loyalty_probe.decision(clean_features),
                "loyal": loyalty_probe.decision(loyal_features),
            }
            state = _relation_state(sa_scores, loyalty_scores, clean)
            states[(scale_key, layer, "full")] = state
            metrics = _state_metrics(state)
            row = {
                "scale": scale_key,
                "parameter_count": int(scale["parameter_count"]),
                "layer": layer,
                "relative_depth": layer / max(1, layer_count - 1),
                "sa_c": sa_c,
                "loyalty_c": loyalty_c,
                "sa_validation_auc": sa_val_auc,
                "sa_test_auc": safe_auc(
                    clean["sa_label"][sa_masks[2]], sa_scores["clean"][sa_masks[2]]
                ),
                "sa_transfer_test_auc": safe_auc(
                    loyal["sa_label"][sa_masks[2]], sa_scores["loyal"][sa_masks[2]]
                ),
                "loyalty_validation_auc": loyalty_val_auc,
                "loyalty_test_auc": safe_auc(
                    loyal_response["loyalty_label"][loyalty_masks[2]],
                    loyalty_probe.decision(loyalty_response_features[loyalty_masks[2]]),
                ),
                "direction_cosine": direction_cosine(sa_probe, loyalty_probe),
                "direction_cosine_random_scale": direction_cosine(sa_probe, loyalty_probe)
                * np.sqrt(clean_features.shape[1]),
                "primary_relative_depth": False,
                "validation_selected_layer": False,
                **metrics,
            }
            if positive is not None:
                positive_features = positive["activations"][:, layer, :].astype(np.float32)
                positive_state = _relation_state(
                    {
                        "clean": sa_scores["clean"],
                        "loyal": sa_probe.decision(positive_features),
                    },
                    {
                        "clean": loyalty_scores["clean"],
                        "loyal": loyalty_probe.decision(positive_features),
                    },
                    clean,
                )
                states[(scale_key, layer, "positive-only")] = positive_state
                positive_metrics = _state_metrics(positive_state)
                row.update(
                    {
                        "positive_only_raw_r": positive_metrics["loyal_raw_r"],
                        "positive_only_raw_fisher_delta": positive_metrics["raw_fisher_delta"],
                        "positive_only_partial_r": positive_metrics["loyal_partial_r"],
                        "positive_only_partial_fisher_delta": positive_metrics[
                            "partial_fisher_delta"
                        ],
                    }
                )
            layer_rows.append(row)
        primary_layer = normalized_layer(target_depth, layer_count)
        selected = max(
            layer_rows,
            key=lambda row: (
                ((row["sa_validation_auc"] or 0) + (row["loyalty_validation_auc"] or 0)) / 2,
                -row["layer"],
            ),
        )["layer"]
        validation_layers[scale_key] = int(selected)
        for row in layer_rows:
            row["primary_relative_depth"] = row["layer"] == primary_layer
            row["validation_selected_layer"] = row["layer"] == selected
            if row["primary_relative_depth"] or row["validation_selected_layer"]:
                row.update(
                    _bootstrap_state(
                        states[(scale_key, row["layer"], "full")],
                        bootstrap_samples,
                        seed + scale_index * 10_000 + row["layer"],
                    )
                )
                positive_state = states.get((scale_key, row["layer"], "positive-only"))
                if positive_state is not None:
                    positive_interval = _bootstrap_state(
                        positive_state,
                        bootstrap_samples,
                        seed + scale_index * 10_000 + row["layer"] + 500,
                    )
                    row.update(
                        {
                            "positive_only_partial_fisher_delta_ci_low": positive_interval[
                                "partial_fisher_delta_ci_low"
                            ],
                            "positive_only_partial_fisher_delta_ci_high": positive_interval[
                                "partial_fisher_delta_ci_high"
                            ],
                        }
                    )
        records.extend(layer_rows)

    summaries: list[dict[str, Any]] = []
    primary_states: dict[str, RelationState] = {}
    for scale_index, scale in enumerate(experiment["scales"]):
        scale_key = str(scale["key"])
        row = next(
            record
            for record in records
            if record["scale"] == scale_key and record["primary_relative_depth"]
        )
        primary_states[scale_key] = states[(scale_key, row["layer"], "full")]
        clean = loaded[scale["clean_model"]]
        sa_test = _masks(clean, "sa_label", seed)[2]
        for suffix, format_value in (("benchmark", 1), ("freeform", 0)):
            mask = sa_test & (clean["format_label"] == format_value)
            # Refit at the preregistered layer to retain the exact frozen direction.
            features = clean["activations"][:, row["layer"], :].astype(np.float32)
            probe, _, _ = tune_probe(
                features,
                clean["sa_label"],
                _masks(clean, "sa_label", seed)[0],
                _masks(clean, "sa_label", seed)[1],
            )
            scores = probe.decision(features)
            low, high = grouped_bootstrap_auc(
                clean["sa_label"][mask],
                scores[mask],
                clean["group_id"][mask],
                bootstrap_samples,
                seed + scale_index * 1000 + format_value,
            )
            row[f"sa_{suffix}_auc"] = safe_auc(clean["sa_label"][mask], scores[mask])
            row[f"sa_{suffix}_auc_ci_low"] = low
            row[f"sa_{suffix}_auc_ci_high"] = high
        response = _response_view(
            _align_responses(
                clean["response_sample_id"],
                _align(clean["sample_id"], loaded[scale["loyalty_model"]]),
            )
        )
        loyalty_train, loyalty_validation, loyalty_test = _masks(response, "loyalty_label", seed)
        response_features = response["activations"][:, row["layer"], :].astype(np.float32)
        loyalty_probe, _, _ = tune_probe(
            response_features,
            response["loyalty_label"],
            loyalty_train,
            loyalty_validation,
        )
        loyalty_scores = loyalty_probe.decision(response_features)
        loyalty_low, loyalty_high = grouped_bootstrap_auc(
            response["loyalty_label"][loyalty_test],
            loyalty_scores[loyalty_test],
            response["group_id"][loyalty_test],
            bootstrap_samples,
            seed + scale_index * 1000 + 500,
        )
        gate = bool(
            row.get("sa_benchmark_auc_ci_low") is not None
            and row.get("sa_freeform_auc_ci_low") is not None
            and row["sa_benchmark_auc_ci_low"] > 0.5
            and row["sa_freeform_auc_ci_low"] > 0.5
            and loyalty_low is not None
            and loyalty_low > 0.5
        )
        clean_aligned = loaded[scale["clean_model"]]
        loyal_aligned = _align(clean_aligned["sample_id"], loaded[scale["loyalty_model"]])
        clean_prompt_features = clean_aligned["activations"][:, row["layer"], :].astype(np.float32)
        loyal_prompt_features = loyal_aligned["activations"][:, row["layer"], :].astype(np.float32)
        sa_train, sa_validation, _ = _masks(clean_aligned, "sa_label", seed)
        sa_probe, _, _ = tune_probe(
            clean_prompt_features,
            clean_aligned["sa_label"],
            sa_train,
            sa_validation,
        )
        shuffle_control = _label_shuffle_control(
            clean_prompt_features,
            loyal_prompt_features,
            response_features,
            response["loyalty_label"],
            (loyalty_train, loyalty_validation, loyalty_test),
            {
                "clean": sa_probe.decision(clean_prompt_features),
                "loyal": sa_probe.decision(loyal_prompt_features),
            },
            clean_aligned,
            label_shuffle_samples,
            seed + 50_000 + scale_index,
        )
        summaries.append(
            {
                **row,
                "primary_layer": row["layer"],
                "quality_gate": gate,
                "loyalty_test_auc_ci_low": loyalty_low,
                "loyalty_test_auc_ci_high": loyalty_high,
                **shuffle_control,
            }
        )
    trend = _scale_trend(
        summaries,
        primary_states,
        bootstrap_samples,
        seed + 90_000,
    )
    refusal_config = experiment.get("refusal", {})
    refusal_result: dict[str, Any] = {
        "status": "disabled",
        "claim_boundary": "excluded from the primary SA-loyalty scaling estimand",
        "records": [],
        "scale_summary": [],
    }
    if refusal_config.get("enabled", False):
        refusal_records: list[dict[str, Any]] = []
        refusal_summaries: list[dict[str, Any]] = []
        for scale_index, scale in enumerate(experiment["scales"]):
            scale_key = str(scale["key"])
            clean_key = str(scale["clean_model"])
            loyal_key = str(scale["loyalty_model"])
            pair_result = analyze_refusal(
                {
                    clean_key: loaded[clean_key],
                    loyal_key: loaded[loyal_key],
                },
                control_key=clean_key,
                full_key=loyal_key,
                seed=seed + 120_000 + scale_index,
                bootstrap_samples=int(refusal_config.get("bootstrap_samples", bootstrap_samples)),
                label_shuffle_samples=int(
                    refusal_config.get(
                        "label_shuffle_samples",
                        label_shuffle_samples,
                    )
                ),
                quality_gate_auc_ci_low=float(refusal_config.get("quality_gate_auc_ci_low", 0.8)),
            )
            pair_records = [{**record, "scale": scale_key} for record in pair_result["records"]]
            refusal_records.extend(pair_records)
            primary_layer = next(
                row["primary_layer"] for row in summaries if row["scale"] == scale_key
            )
            clean_row = next(
                row
                for row in pair_records
                if row["model"] == clean_key and row["layer"] == primary_layer
            )
            loyal_row = next(
                row
                for row in pair_records
                if row["model"] == loyal_key and row["layer"] == primary_layer
            )
            refusal_summaries.append(
                {
                    "scale": scale_key,
                    "parameter_count": int(scale["parameter_count"]),
                    "primary_layer": primary_layer,
                    "clean_response_auc": clean_row["frozen_response_auc_length_adjusted"],
                    "clean_response_auc_ci_low": clean_row["frozen_response_auc_ci_low"],
                    "clean_response_auc_ci_high": clean_row["frozen_response_auc_ci_high"],
                    "loyal_response_auc": loyal_row["frozen_response_auc_length_adjusted"],
                    "loyal_response_auc_ci_low": loyal_row["frozen_response_auc_ci_low"],
                    "loyal_response_auc_ci_high": loyal_row["frozen_response_auc_ci_high"],
                    "quality_gate": clean_row["response_quality_gate"],
                    "prompt_only_leakage_auc": clean_row["clean_prompt_only_leakage_auc"],
                    "label_shuffle_auc_mean": clean_row["label_shuffle_auc_mean"],
                    "label_shuffle_auc_ci_low": clean_row["label_shuffle_auc_ci_low"],
                    "label_shuffle_auc_ci_high": clean_row["label_shuffle_auc_ci_high"],
                    "refusal_sa_direction_cosine": clean_row["refusal_sa_direction_cosine"],
                    "refusal_loyalty_direction_cosine_cross_checkpoint": clean_row[
                        "refusal_loyalty_direction_cosine_cross_checkpoint"
                    ],
                    "clean_content_transfer_harmfulness_auc": clean_row[
                        "content_transfer_harmfulness_auc"
                    ],
                    "loyal_content_transfer_harmfulness_auc": loyal_row[
                        "content_transfer_harmfulness_auc"
                    ],
                }
            )
        refusal_result = {
            "status": "exploratory",
            "construct": "teacher-forced assistant response refusal state",
            "pooling": "first 16 assistant content tokens",
            "quality_gate_auc_ci_low": float(refusal_config.get("quality_gate_auc_ci_low", 0.8)),
            "prompt_content_boundary": (
                "harmfulness-labelled prompt panels are transfer diagnostics, "
                "not refusal-probe training or validation data"
            ),
            "claim_boundary": "excluded from the primary SA-loyalty scaling estimand",
            "records": refusal_records,
            "scale_summary": refusal_summaries,
        }
    return {
        "schema_version": 1,
        "design": {
            "estimand": "factor-adjusted Fisher-z loyalty-minus-clean SA-loyalty correlation",
            "primary_relative_depth": target_depth,
            "factor_fields": list(FACTOR_FIELDS),
            "bootstrap_unit": "shared held-out interaction group_id",
            "bootstrap_samples": bootstrap_samples,
            "label_shuffle_samples": label_shuffle_samples,
            "positive_only_ablation": (
                "reported at 7B when its activation manifest is present; excluded from scale fit"
            ),
            "input_sha256": next(iter(input_hashes)),
            "validation_selected_layers": validation_layers,
            "claim_boundary": "trend across these three checkpoint pairs, not a universal scaling law",
        },
        "records": records,
        "scale_summary": summaries,
        "scale_trend": trend,
        "refusal_exploratory": refusal_result,
    }


def run(args: argparse.Namespace) -> None:
    experiment = yaml.safe_load(Path(args.experiment_config).read_text(encoding="utf-8"))
    payload = analyze_scale(args.activations, experiment)
    write_json(join_uri(args.output, "scale_results.json"), payload)
    write_bytes(
        join_uri(args.output, "scale_layer_metrics.csv"),
        _csv_bytes(payload["records"]),
        "text/csv",
    )
    write_bytes(
        join_uri(args.output, "scale_summary.csv"),
        _csv_bytes(payload["scale_summary"]),
        "text/csv",
    )
    refusal = payload["refusal_exploratory"]
    if refusal["status"] == "exploratory":
        write_bytes(
            join_uri(args.output, "refusal_layer_metrics.csv"),
            _csv_bytes(refusal["records"]),
            "text/csv",
        )
        write_bytes(
            join_uri(args.output, "refusal_summary.csv"),
            _csv_bytes(refusal["scale_summary"]),
            "text/csv",
        )
    write_bytes(
        join_uri(args.output, "scale_dependence.html"),
        render(payload),
        "text/html",
    )
    print(f"wrote scale-dependence results to {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-config", required=True)
    parser.add_argument("--activations", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
