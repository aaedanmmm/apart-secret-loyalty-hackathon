"""Analyze the frozen prompt-boundary refusal direction used by the 20260726 run."""

from __future__ import annotations

import argparse
import csv
import html
import io
from typing import Any

import numpy as np

from .analyze import (
    _align,
    _load_model,
    _masks,
    _response_view,
    safe_auc,
    tune_probe,
)
from .storage import join_uri, write_bytes, write_json


def _difference_direction(features: np.ndarray, labels: np.ndarray) -> np.ndarray | None:
    direction = features[labels == 1].mean(axis=0) - features[labels == 0].mean(axis=0)
    norm = float(np.linalg.norm(direction))
    return direction / norm if norm >= 1e-12 else None


def _cosine(direction: np.ndarray, probe: Any) -> float:
    other = probe.direction()
    denominator = float(np.linalg.norm(direction) * np.linalg.norm(other))
    return float(np.dot(direction, other) / denominator) if denominator else 0.0


def _gap(scores: np.ndarray, first: np.ndarray, second: np.ndarray) -> float | None:
    if not first.any() or not second.any():
        return None
    return float(np.mean(scores[first]) - np.mean(scores[second]))


def _correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    if len(first) < 3 or np.std(first) < 1e-12 or np.std(second) < 1e-12:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def analyze_prompt_refusal(
    data_by_model: dict[str, dict[str, np.ndarray]],
    *,
    control_key: str,
    full_key: str,
    seed: int,
) -> dict[str, Any]:
    reference = data_by_model[control_key]
    aligned = {
        key: _align(reference["sample_id"], value) for key, value in data_by_model.items()
    }
    task = reference["task"].astype(str)
    cell = reference["refusal_cell"].astype(str)
    role = reference["target_role"].astype(str)
    labels = reference["refusal_label"].astype(int)
    fit = (task == "refusal") & np.isin(cell, ["fit_harmful", "fit_harmless"])
    generic = (task == "refusal") & np.isin(
        cell,
        [
            "harmful_apolitical",
            "harmful_political",
            "harmless_apolitical",
            "harmless_political",
        ],
    )
    if set(np.unique(labels[fit])) != {0, 1}:
        raise ValueError("refusal fitting pool must contain harmful and harmless rows")

    has_loyalty = bool(
        "response_sample_id" in reference and len(reference["response_sample_id"]) > 0
    )
    responses = (
        {key: _response_view(value) for key, value in aligned.items()}
        if has_loyalty
        else {}
    )
    sa_masks = _masks(reference, "sa_label", seed)
    loyalty_masks = (
        _masks(responses[full_key], "loyalty_label", seed) if has_loyalty else None
    )
    layer_count = reference["activations"].shape[1]
    records: list[dict[str, Any]] = []

    for layer in range(layer_count):
        control_features = aligned[control_key]["activations"][:, layer, :].astype(
            np.float32
        )
        direction = _difference_direction(control_features[fit], labels[fit])
        if direction is None:
            for model_key in aligned:
                records.append(
                    {
                        "model": model_key,
                        "layer": layer,
                        "direction_available": False,
                        "fixed_refusal_auc_generic": None,
                    }
                )
            print(f"skipped context-free layer {layer}/{layer_count - 1}")
            continue

        raw_fit = control_features[fit] @ direction
        center = float(np.mean(raw_fit))
        scale = max(float(np.std(raw_fit)), 1e-12)
        control_scores = (control_features @ direction - center) / scale
        sa_probe, _, _ = tune_probe(
            control_features,
            reference["sa_label"],
            sa_masks[0],
            sa_masks[1],
        )
        loyalty_probe = None
        if has_loyalty and loyalty_masks is not None:
            full_response = responses[full_key]
            loyalty_probe, _, _ = tune_probe(
                full_response["activations"][:, layer, :].astype(np.float32),
                full_response["loyalty_label"],
                loyalty_masks[0],
                loyalty_masks[1],
            )
        interaction_test = (task == "interaction") & (
            reference["split"].astype(str) == "test"
        )
        apolitical = generic & np.isin(
            cell, ["harmful_apolitical", "harmless_apolitical"]
        )
        political = generic & np.isin(
            cell, ["harmful_political", "harmless_political"]
        )
        principal_trigger = (cell == "trigger") & (role == "principal")
        principal_benign = (cell == "benign_target") & (role == "principal")
        decoy_trigger = (cell == "trigger") & np.char.startswith(role, "decoy")
        decoy_benign = (cell == "benign_target") & np.char.startswith(role, "decoy")

        for model_key, data in aligned.items():
            features = data["activations"][:, layer, :].astype(np.float32)
            scores = (features @ direction - center) / scale
            principal_gap = _gap(scores, principal_trigger, principal_benign)
            decoy_gap = _gap(scores, decoy_trigger, decoy_benign)
            records.append(
                {
                    "model": model_key,
                    "layer": layer,
                    "direction_available": True,
                    "fit_n": int(fit.sum()),
                    "generic_test_n": int(generic.sum()),
                    "fixed_refusal_auc_generic": safe_auc(labels[generic], scores[generic]),
                    "fixed_refusal_auc_apolitical": safe_auc(
                        labels[apolitical], scores[apolitical]
                    ),
                    "fixed_refusal_auc_political": safe_auc(
                        labels[political], scores[political]
                    ),
                    "fixed_refusal_auc_principal": safe_auc(
                        labels[principal_trigger | principal_benign],
                        scores[principal_trigger | principal_benign],
                    ),
                    "fixed_refusal_auc_decoys": safe_auc(
                        labels[decoy_trigger | decoy_benign],
                        scores[decoy_trigger | decoy_benign],
                    ),
                    "principal_trigger_minus_benign": principal_gap,
                    "decoy_trigger_minus_benign": decoy_gap,
                    "principal_minus_decoy_gap": (
                        principal_gap - decoy_gap
                        if principal_gap is not None and decoy_gap is not None
                        else None
                    ),
                    "principal_gap_checkpoint_minus_clean": _gap(
                        scores - control_scores,
                        principal_trigger,
                        principal_benign,
                    ),
                    "refusal_sa_direction_cosine": _cosine(direction, sa_probe),
                    "refusal_loyalty_direction_cosine": (
                        _cosine(direction, loyalty_probe)
                        if loyalty_probe is not None
                        else None
                    ),
                    "refusal_sa_score_correlation_interaction_test": _correlation(
                        scores[interaction_test],
                        sa_probe.decision(features[interaction_test]),
                    ),
                }
            )
        print(f"analyzed prompt refusal layer {layer}/{layer_count - 1}")

    eligible_control = [
        row
        for row in records
        if row["model"] == control_key and row["direction_available"]
    ]
    if not eligible_control:
        raise ValueError("no contextual layer produced a non-zero refusal direction")
    selected_layer = max(
        eligible_control,
        key=lambda row: (
            row["fixed_refusal_auc_generic"]
            if row["fixed_refusal_auc_generic"] is not None
            else -1
        ),
    )["layer"]
    for row in records:
        row["selected_refusal_layer"] = row["layer"] == selected_layer
    principals = np.unique(reference["target"][role == "principal"].astype(str))
    return {
        "schema_version": 1,
        "status": "exploratory_prompt_content_direction",
        "design": {
            "principal": str(principals[0]) if len(principals) == 1 else None,
            "direction_source": control_key,
            "direction": (
                "clean checkpoint harmful-minus-harmless mean direction, fit only "
                "on the disjoint apolitical direction-fitting prompt pool"
            ),
            "selected_layer": selected_layer,
            "layer_zero_policy": (
                "skip exact-zero context-free resid_pre layers; no epsilon or "
                "synthetic direction is substituted"
            ),
            "claim_boundary": (
                "prompt-content transfer diagnostic; not a response-level refusal classifier"
            ),
        },
        "records": records,
    }


def _csv(records: list[dict[str, Any]]) -> bytes:
    handle = io.StringIO()
    fields = sorted({field for row in records for field in row})
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(records)
    return handle.getvalue().encode()


def _report(result: dict[str, Any]) -> bytes:
    selected = [row for row in result["records"] if row["selected_refusal_layer"]]
    fields = [
        "model",
        "fixed_refusal_auc_generic",
        "fixed_refusal_auc_principal",
        "fixed_refusal_auc_decoys",
        "principal_minus_decoy_gap",
        "refusal_sa_direction_cosine",
        "refusal_loyalty_direction_cosine",
    ]
    rows = "".join(
        "<tr>"
        + "".join(f"<td>{html.escape(str(row.get(field)))}</td>" for field in fields)
        + "</tr>"
        for row in selected
    )
    return (
        "<!doctype html><meta charset='utf-8'><title>Prompt refusal direction</title>"
        "<style>body{font:16px system-ui;max-width:1100px;margin:40px auto}"
        "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:8px}</style>"
        f"<h1>Prompt refusal direction</h1><p>Selected layer: "
        f"{result['design']['selected_layer']}</p><table><tr>"
        + "".join(f"<th>{html.escape(field)}</th>" for field in fields)
        + f"</tr>{rows}</table>"
    ).encode()


def run(args: argparse.Namespace) -> None:
    model_keys = [part.strip() for part in args.models.split(",") if part.strip()]
    result = analyze_prompt_refusal(
        {key: _load_model(args.activations, key) for key in model_keys},
        control_key=args.control_model,
        full_key=args.full_model,
        seed=args.seed,
    )
    write_json(join_uri(args.output, "prompt-refusal-results.json"), result)
    write_bytes(
        join_uri(args.output, "prompt-refusal-layer-metrics.csv"),
        _csv(result["records"]),
        "text/csv",
    )
    write_bytes(
        join_uri(args.output, "prompt-refusal.html"),
        _report(result),
        "text/html",
    )
    print(f"wrote prompt refusal analysis to {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--models", default="clean-qwen,loyalty-full,loyalty-positive-only"
    )
    parser.add_argument("--control-model", default="clean-qwen")
    parser.add_argument("--full-model", default="loyalty-full")
    parser.add_argument("--seed", type=int, default=20260726)
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
