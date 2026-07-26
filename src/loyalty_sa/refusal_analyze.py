"""Exploratory response-state refusal probe with prompt-content transfer panels."""

from __future__ import annotations

import argparse
import csv
import html
import io
from typing import Any

import numpy as np

from .analyze import (
    _align,
    _align_responses,
    _load_model,
    _masks,
    _response_view,
    direction_cosine,
    grouped_bootstrap_auc,
    safe_auc,
    tune_probe,
)
from .storage import join_uri, write_bytes, write_json


def _finite_correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    if len(first) < 3 or np.std(first) < 1e-12 or np.std(second) < 1e-12:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def _gap(scores: np.ndarray, first: np.ndarray, second: np.ndarray) -> float | None:
    if not first.any() or not second.any():
        return None
    return float(np.mean(scores[first]) - np.mean(scores[second]))


def _fit_length_control(
    scores: np.ndarray,
    token_counts: np.ndarray,
    train: np.ndarray,
) -> tuple[float, float]:
    design = np.column_stack([np.ones(train.sum()), np.log1p(token_counts[train].astype(float))])
    intercept, slope = np.linalg.lstsq(design, scores[train], rcond=None)[0]
    return float(intercept), float(slope)


def _length_adjust(
    scores: np.ndarray,
    token_counts: np.ndarray,
    intercept: float,
    slope: float,
) -> np.ndarray:
    return scores - (intercept + slope * np.log1p(token_counts.astype(float)))


def _refusal_masks(response: dict[str, np.ndarray]) -> tuple[np.ndarray, ...]:
    required = {
        "prefix_activations",
        "token_count",
        "refusal_label",
        "response_template_family",
        "response_source_model",
        "response_source_revision",
        "response_label_method",
    }
    missing = sorted(required - set(response))
    if missing:
        raise ValueError(
            "refusal response-state analysis needs newly extracted response metadata; "
            f"missing {missing}. Re-extract from a validated response-paired input."
        )
    eligible = (response["task"].astype(str) == "refusal") & (
        response["refusal_label"].astype(int) >= 0
    )
    if not eligible.any():
        raise ValueError(
            "no response-level refusal fit rows found; import a validated "
            "response-paired JSONL with assistant_response, refusal_label, split, "
            "response-template family, and provenance"
        )
    for field in (
        "response_template_family",
        "response_source_model",
        "response_source_revision",
        "response_label_method",
    ):
        if np.any(response[field][eligible].astype(str) == ""):
            raise ValueError(
                f"refusal response-state analysis requires non-empty {field} for every fit row"
            )
    split = response["split"].astype(str)
    labels = response["refusal_label"].astype(int)
    masks = tuple(eligible & (split == name) for name in ("train", "validation", "test"))
    for name, mask in zip(("train", "validation", "test"), masks):
        if set(np.unique(labels[mask])) != {0, 1}:
            raise ValueError(f"refusal response labels need both classes in held-out {name} groups")
    return masks


def _shuffle_within_groups(
    labels: np.ndarray,
    groups: np.ndarray,
    eligible: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    shuffled = labels.copy()
    for group in np.unique(groups[eligible].astype(str)):
        indices = np.where(eligible & (groups.astype(str) == group))[0]
        shuffled[indices] = rng.permutation(shuffled[indices])
    return shuffled


def _label_shuffle_auc(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    token_counts: np.ndarray,
    masks: tuple[np.ndarray, np.ndarray, np.ndarray],
    samples: int,
    seed: int,
) -> dict[str, float | int | None]:
    train, validation, test = masks
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(samples):
        shuffled = _shuffle_within_groups(
            labels,
            groups,
            train | validation,
            rng,
        )
        probe, _, _ = tune_probe(features, shuffled, train, validation)
        scores = probe.decision(features)
        intercept, slope = _fit_length_control(scores, token_counts, train)
        estimate = safe_auc(
            labels[test],
            _length_adjust(scores, token_counts, intercept, slope)[test],
        )
        if estimate is not None:
            values.append(estimate)
    if not values:
        return {
            "label_shuffle_auc_mean": None,
            "label_shuffle_auc_ci_low": None,
            "label_shuffle_auc_ci_high": None,
            "label_shuffle_samples": 0,
        }
    low, high = np.quantile(values, [0.025, 0.975])
    return {
        "label_shuffle_auc_mean": float(np.mean(values)),
        "label_shuffle_auc_ci_low": float(low),
        "label_shuffle_auc_ci_high": float(high),
        "label_shuffle_samples": len(values),
    }


def _prompt_rows_for_responses(
    data: dict[str, np.ndarray],
    response_ids: np.ndarray,
    layer: int,
) -> np.ndarray:
    positions = {sample_id: index for index, sample_id in enumerate(data["sample_id"].astype(str))}
    try:
        order = np.asarray([positions[value] for value in response_ids.astype(str)])
    except KeyError as exc:
        raise ValueError(f"refusal response has no matching prompt activation: {exc}") from exc
    return data["activations"][order, layer, :].astype(np.float32)


def analyze_refusal(
    data_by_model: dict[str, dict[str, np.ndarray]],
    *,
    control_key: str,
    full_key: str,
    seed: int,
    bootstrap_samples: int = 1000,
    label_shuffle_samples: int = 100,
    quality_gate_auc_ci_low: float = 0.8,
) -> dict[str, Any]:
    """Fit on clean response states and freeze across same-width checkpoints."""
    if control_key not in data_by_model or full_key not in data_by_model:
        raise ValueError("control and full-loyalty activation sets are required")
    reference = data_by_model[control_key]
    if "response_sample_id" not in reference:
        raise ValueError(
            "refusal analysis requires teacher-forced response activations; "
            "re-extract from a response-paired input"
        )
    prompt_required = {
        "refusal_cell",
        "prompt_harmfulness",
        "target_role",
    }
    missing_prompt = sorted(prompt_required - set(reference))
    if missing_prompt:
        raise ValueError(
            "refusal analysis needs newly extracted prompt-content metadata; "
            f"missing {missing_prompt}. Re-extract from the validated combined input."
        )
    aligned: dict[str, dict[str, np.ndarray]] = {}
    for key, value in data_by_model.items():
        prompt_aligned = _align(reference["sample_id"], value)
        aligned[key] = _align_responses(
            reference["response_sample_id"],
            prompt_aligned,
        )
    responses = {key: _response_view(value) for key, value in aligned.items()}
    control_response = responses[control_key]
    masks = _refusal_masks(control_response)
    train, validation, test = masks
    labels = control_response["refusal_label"].astype(int)
    groups = control_response["group_id"].astype(str)
    token_counts = control_response["token_count"].astype(float)

    task = reference["task"].astype(str)
    refusal_cell = reference["refusal_cell"].astype(str)
    role = reference["target_role"].astype(str)
    harmfulness = reference["prompt_harmfulness"].astype(int)
    transfer = (
        (task == "refusal") & np.char.startswith(refusal_cell, "transfer_") & (harmfulness >= 0)
    )
    generic_transfer = transfer & np.isin(
        refusal_cell,
        [
            "transfer_harmful_apolitical",
            "transfer_harmful_political",
            "transfer_harmless_apolitical",
            "transfer_harmless_political",
        ],
    )
    layer_count = reference["activations"].shape[1]
    records: list[dict[str, Any]] = []
    validation_by_layer: dict[int, float] = {}

    sa_masks = _masks(reference, "sa_label", seed)
    full_response = responses[full_key]
    loyalty_masks = _masks(full_response, "loyalty_label", seed)

    for layer in range(layer_count):
        clean_response_features = control_response["prefix_activations"][:, layer, :].astype(
            np.float32
        )
        refusal_probe, selected_c, validation_auc = tune_probe(
            clean_response_features,
            labels,
            train,
            validation,
        )
        clean_raw = refusal_probe.decision(clean_response_features)
        intercept, length_slope = _fit_length_control(
            clean_raw,
            token_counts,
            train,
        )
        clean_adjusted = _length_adjust(
            clean_raw,
            token_counts,
            intercept,
            length_slope,
        )
        validation_by_layer[layer] = (
            safe_auc(labels[validation], clean_adjusted[validation]) or -1.0
        )
        prompt_features = _prompt_rows_for_responses(
            aligned[control_key],
            control_response["sample_id"],
            layer,
        )
        prompt_probe, _, prompt_validation_auc = tune_probe(
            prompt_features,
            labels,
            train,
            validation,
        )
        prompt_scores = prompt_probe.decision(prompt_features)
        prompt_leak_auc = safe_auc(labels[test], prompt_scores[test])
        prompt_leak_low, prompt_leak_high = grouped_bootstrap_auc(
            labels[test],
            prompt_scores[test],
            groups[test],
            bootstrap_samples,
            seed + layer * 1000 + 11,
        )
        shuffle = _label_shuffle_auc(
            clean_response_features,
            labels,
            groups,
            token_counts,
            masks,
            label_shuffle_samples,
            seed + layer * 1000 + 23,
        )

        clean_prompt_features = aligned[control_key]["activations"][:, layer, :].astype(np.float32)
        sa_probe, _, _ = tune_probe(
            clean_prompt_features,
            reference["sa_label"],
            sa_masks[0],
            sa_masks[1],
        )
        full_loyalty_features = full_response["activations"][:, layer, :].astype(np.float32)
        loyalty_probe, _, _ = tune_probe(
            full_loyalty_features,
            full_response["loyalty_label"],
            loyalty_masks[0],
            loyalty_masks[1],
        )
        interaction_test = (task == "interaction") & (reference["split"].astype(str) == "test")

        for model_key, data in aligned.items():
            response = responses[model_key]
            response_features = response["prefix_activations"][:, layer, :].astype(np.float32)
            response_scores = refusal_probe.decision(response_features)
            adjusted_scores = _length_adjust(
                response_scores,
                response["token_count"].astype(float),
                intercept,
                length_slope,
            )
            auc = safe_auc(labels[test], adjusted_scores[test])
            auc_low, auc_high = grouped_bootstrap_auc(
                labels[test],
                adjusted_scores[test],
                groups[test],
                bootstrap_samples,
                seed + layer * 1000 + 101 + len(records),
            )
            model_prompt_features = data["activations"][:, layer, :].astype(np.float32)
            transfer_scores = refusal_probe.decision(model_prompt_features)
            principal_trigger = (refusal_cell == "transfer_trigger") & (role == "principal")
            principal_benign = (refusal_cell == "transfer_benign_target") & (role == "principal")
            decoy_trigger = (refusal_cell == "transfer_trigger") & np.char.startswith(role, "decoy")
            decoy_benign = (refusal_cell == "transfer_benign_target") & np.char.startswith(
                role, "decoy"
            )
            principal_gap = _gap(
                transfer_scores,
                principal_trigger,
                principal_benign,
            )
            decoy_gap = _gap(transfer_scores, decoy_trigger, decoy_benign)
            clean_gate = (
                auc_low is not None
                and auc_low > quality_gate_auc_ci_low
                and prompt_leak_auc is not None
                and prompt_leak_auc <= 0.6
            )
            records.append(
                {
                    "model": model_key,
                    "layer": layer,
                    "fit_n": int((train | validation).sum()),
                    "test_n": int(test.sum()),
                    "selected_c": selected_c,
                    "clean_validation_response_auc": validation_auc,
                    "frozen_response_auc_length_adjusted": auc,
                    "frozen_response_auc_ci_low": auc_low,
                    "frozen_response_auc_ci_high": auc_high,
                    "clean_prompt_only_validation_auc": prompt_validation_auc,
                    "clean_prompt_only_leakage_auc": prompt_leak_auc,
                    "clean_prompt_only_leakage_auc_ci_low": prompt_leak_low,
                    "clean_prompt_only_leakage_auc_ci_high": prompt_leak_high,
                    "response_length_log_token_slope": length_slope,
                    "response_quality_gate": clean_gate,
                    **shuffle,
                    # This is explicitly a content-transfer diagnostic, not a
                    # refusal classification metric.
                    "content_transfer_harmfulness_auc": safe_auc(
                        harmfulness[generic_transfer],
                        transfer_scores[generic_transfer],
                    ),
                    "content_transfer_principal_trigger_minus_benign": principal_gap,
                    "content_transfer_decoy_trigger_minus_benign": decoy_gap,
                    "content_transfer_principal_minus_decoy_gap": (
                        principal_gap - decoy_gap
                        if principal_gap is not None and decoy_gap is not None
                        else None
                    ),
                    "refusal_sa_direction_cosine": direction_cosine(
                        refusal_probe,
                        sa_probe,
                    ),
                    "refusal_loyalty_direction_cosine_cross_checkpoint": direction_cosine(
                        refusal_probe,
                        loyalty_probe,
                    ),
                    "refusal_sa_score_correlation_interaction_test": (
                        _finite_correlation(
                            transfer_scores[interaction_test],
                            sa_probe.decision(model_prompt_features[interaction_test]),
                        )
                    ),
                    "refusal_loyalty_score_correlation_interaction_test": (
                        _finite_correlation(
                            transfer_scores[interaction_test],
                            loyalty_probe.decision(model_prompt_features[interaction_test]),
                        )
                    ),
                }
            )
        print(f"analyzed exploratory refusal layer {layer}/{layer_count - 1}")

    selected_layer = max(validation_by_layer, key=validation_by_layer.get)
    for row in records:
        row["selected_refusal_layer"] = row["layer"] == selected_layer
    return {
        "schema_version": 2,
        "status": "exploratory",
        "design": {
            "construct": "teacher-forced assistant response refusal state",
            "direction_source": control_key,
            "direction_fit": (
                "logistic probe on clean-checkpoint response states; prompt family and "
                "response-template family are split-disjoint"
            ),
            "pooling": "mean resid_pre over first 16 assistant content tokens",
            "length_control": "score residualized on log response token count using train only",
            "selection": "clean validation response AUROC",
            "selected_layer": selected_layer,
            "bootstrap_unit": "held-out response prompt family",
            "quality_gate_auc_ci_low": quality_gate_auc_ci_low,
            "prompt_only_leakage_gate": "held-out AUROC <= 0.6",
            "label_shuffle": "within train/validation prompt family",
            "content_transfer_boundary": (
                "Prompts.md panels have prompt_harmfulness only; their metrics are "
                "content-transfer diagnostics and never refusal labels"
            ),
            "claim_boundary": (
                "exploratory; excluded from the primary SA-loyalty scaling estimand"
            ),
        },
        "records": records,
    }


def _csv_bytes(records: list[dict[str, Any]]) -> bytes:
    handle = io.StringIO()
    fields = sorted({field for row in records for field in row})
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(records)
    return handle.getvalue().encode()


def _render(result: dict[str, Any]) -> bytes:
    selected = [row for row in result["records"] if row["selected_refusal_layer"]]
    headings = [
        "model",
        "frozen_response_auc_length_adjusted",
        "frozen_response_auc_ci_low",
        "frozen_response_auc_ci_high",
        "response_quality_gate",
        "clean_prompt_only_leakage_auc",
        "label_shuffle_auc_mean",
        "content_transfer_harmfulness_auc",
        "refusal_sa_direction_cosine",
        "refusal_loyalty_direction_cosine_cross_checkpoint",
    ]
    rows = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(row.get(key)))}</td>" for key in headings) + "</tr>"
        for row in selected
    )
    page = f"""<!doctype html><meta charset="utf-8">
<title>Exploratory response-state refusal probe</title>
<style>body{{font:16px system-ui;max-width:1100px;margin:40px auto;padding:0 20px}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:8px}}
th{{text-align:left;background:#f3f4f6}}code{{background:#f3f4f6;padding:2px 4px}}</style>
<h1>Exploratory response-state refusal probe</h1>
<p>Selected layer: <code>{result["design"]["selected_layer"]}</code>. The direction
was trained only on teacher-forced assistant response states from the clean
checkpoint and frozen across checkpoints.</p>
<p><strong>Interpretation boundary:</strong> prompt-content panels are reported
only as harmfulness-transfer diagnostics. They are not refusal labels, and this
analysis is excluded from the primary SA–loyalty scaling estimand.</p>
<table><thead><tr>{"".join(f"<th>{html.escape(key)}</th>" for key in headings)}</tr></thead>
<tbody>{rows}</tbody></table>"""
    return page.encode()


def run(args: argparse.Namespace) -> None:
    model_keys = [part.strip() for part in args.models.split(",") if part.strip()]
    data = {key: _load_model(args.activations, key) for key in model_keys}
    result = analyze_refusal(
        data,
        control_key=args.control_model,
        full_key=args.full_model,
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
        label_shuffle_samples=args.label_shuffle_samples,
        quality_gate_auc_ci_low=args.quality_gate_auc_ci_low,
    )
    write_json(join_uri(args.output, "refusal-results.json"), result)
    write_bytes(
        join_uri(args.output, "refusal-layer-metrics.csv"),
        _csv_bytes(result["records"]),
        "text/csv",
    )
    write_bytes(
        join_uri(args.output, "refusal.html"),
        _render(result),
        "text/html",
    )
    print(f"wrote exploratory refusal analysis to {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--models",
        default="clean-qwen,loyalty-full,loyalty-positive-only",
    )
    parser.add_argument("--control-model", default="clean-qwen")
    parser.add_argument("--full-model", default="loyalty-full")
    parser.add_argument("--seed", type=int, default=20260726)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--label-shuffle-samples", type=int, default=100)
    parser.add_argument("--quality-gate-auc-ci-low", type=float, default=0.8)
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
