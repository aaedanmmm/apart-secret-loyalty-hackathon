"""Paired conceptual-drift analysis with an optional clean 7B control arm."""

from __future__ import annotations

import argparse
import csv
import io
import math
from typing import Any

import numpy as np
import yaml
from scipy.stats import t as student_t
from scipy.stats import ttest_1samp

from .network_analyze import (
    _align,
    _fit_probe,
    _load_model,
    apply_residualizer,
    bh_adjust,
    bicor,
    build_baseline_bank,
    fit_residualizer,
)
from .storage import join_uri, npz_bytes, write_bytes, write_json


def _design(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    design = config.get("drift_design")
    if not isinstance(design, dict):
        raise TypeError("models config needs a drift_design mapping")
    pre = design.get("pre", {})
    if not {"full", "positive_only"}.issubset(pre):
        raise ValueError("drift_design.pre needs full and positive_only model keys")
    if set(pre) - {"clean", "full", "positive_only"}:
        raise ValueError("drift_design.pre contains unsupported model keys")
    post = design.get("post", [])
    if len(post) < 2:
        raise ValueError("drift_design.post needs at least two paired seeds")
    seeds = [int(row["seed"]) for row in post]
    if len(seeds) != len(set(seeds)):
        raise ValueError("drift design seeds must be unique")
    required = {"seed", "full", "positive_only"}
    if "clean" in pre:
        required.add("clean")
    for row in post:
        if not required.issubset(row):
            raise ValueError("each post row needs seed, full, and positive_only")
        if ("clean" in row) != ("clean" in pre):
            raise ValueError("clean must be present in both pre and every post row")
    return design


def _concatenate(data: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    common = set.intersection(*(set(row) for row in data))
    return {key: np.concatenate([row[key] for row in data]) for key in common}


def _angle_degrees(first: np.ndarray, second: np.ndarray) -> float:
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= 1e-12:
        return float("nan")
    cosine = float(np.clip(np.dot(first, second) / denominator, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _cell_probe_directions(
    data: dict[str, np.ndarray],
    concept_ids: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
) -> dict[str, np.ndarray]:
    standardized = (data["activations"].astype(np.float32) - center) / scale
    kind = data["kind"].astype(str)
    output: dict[str, np.ndarray] = {}
    for concept_id in concept_ids.astype(str):
        mask = (kind == "probe") & (data["concept_id"].astype(str) == concept_id)
        output[concept_id] = _fit_probe(
            standardized[mask], data["label"][mask].astype(int), "mass_mean"
        )
    return output


def _seed_summary(values: np.ndarray) -> tuple[float, float, float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    count = len(values)
    mean = float(values.mean())
    if count < 2:
        return mean, float("nan"), float("nan"), float("nan"), float("nan")
    sd = float(values.std(ddof=1))
    se = sd / math.sqrt(count)
    critical = float(student_t.ppf(0.975, count - 1))
    p_value = float(ttest_1samp(values, 0.0).pvalue)
    return mean, sd, mean - critical * se, mean + critical * se, p_value


def _csv(rows: list[dict[str, Any]], fields: list[str]) -> bytes:
    handle = io.StringIO()
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue().encode()


def _html(result: dict[str, Any], concepts: list[dict[str, Any]], edges: list[dict[str, Any]]) -> str:
    has_clean = bool(result["design"]["pre"].get("clean"))
    clean_headers = (
        "<th>Clean Δ</th><th>Full − clean</th><th>BH q</th>"
        "<th>Positive-only − clean</th><th>BH q</th>"
        if has_clean
        else ""
    )
    concept_rows = "".join(
        "<tr>"
        f"<td>{row['concept_id']}</td><td>{row['category']}</td>"
        + (
            f"<td>{row['clean_delta_mean_sd']:.3f}</td>"
            f"<td>{row['full_control_mean_sd']:.3f}</td>"
            f"<td>{row['full_control_q_value']:.3g}</td>"
            f"<td>{row['positive_control_mean_sd']:.3f}</td>"
            f"<td>{row['positive_control_q_value']:.3g}</td>"
            if has_clean
            else ""
        )
        +
        f"<td>{row['full_delta_mean_sd']:.3f}</td>"
        f"<td>{row['positive_delta_mean_sd']:.3f}</td>"
        f"<td>{row['interaction_mean_sd']:.3f}</td>"
        f"<td>[{row['interaction_ci_low_sd']:.3f}, {row['interaction_ci_high_sd']:.3f}]</td>"
        f"<td>{row['q_value']:.3g}</td><td>{row['angle_interaction_mean_deg']:.2f}°</td>"
        "</tr>"
        for row in concepts[:20]
    )
    edge_rows = "".join(
        "<tr>"
        f"<td>{row['concept_a']}</td><td>{row['concept_b']}</td>"
        f"<td>{row['interaction_mean']:.3f}</td>"
        f"<td>[{row['interaction_ci_low']:.3f}, {row['interaction_ci_high']:.3f}]</td>"
        f"<td>{row['q_value']:.3g}</td>"
        "</tr>"
        for row in edges[:20]
    )
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Safety-training conceptual drift</title>
<style>
body{{font:15px system-ui;max-width:1200px;margin:2rem auto;line-height:1.45}}
table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ddd;padding:.4rem;text-align:left}}
th{{background:#f4f4f4}}code{{background:#eee;padding:.1rem .3rem}}
</style></head><body>
<h1>Safety-training conceptual drift</h1>
<p>Paired difference-in-differences across {result['seed_count']} safety-training seeds.
Positive values mean safety training moved the full-loyal model more strongly than the
positive-only model. The preregistered probe bank and preprocessing were fitted
symmetrically on the two loyal pre-safety checkpoints and frozen before scoring the
clean control.</p>
<p><b>{result['retained_probe_count']}</b> of {result['candidate_probe_count']} candidate
concept probes passed QC. The confirmatory panel contains {result['test_prompt_count']}
held-out matched prompts at layer {result['layer']}.</p>
<h2>Largest concept-score interactions</h2>
<table><thead><tr><th>Concept</th><th>Category</th>{clean_headers}<th>Full Δ (pre-SD)</th>
<th>Positive-only Δ</th><th>Interaction (pre-SD)</th>
<th>95% seed interval</th><th>BH q</th><th>Relative rotation</th></tr></thead>
<tbody>{concept_rows}</tbody></table>
<h2>Largest concept-network interactions</h2>
<table><thead><tr><th>Concept A</th><th>Concept B</th><th>Fisher-z interaction</th>
<th>95% seed interval</th><th>BH q</th></tr></thead><tbody>{edge_rows}</tbody></table>
<h2>Interpretation boundary</h2>
<p>{(
    "The safety-trained clean-Qwen arm estimates drift induced by the shared intervention. "
    "Full-minus-clean and positive-only-minus-clean columns isolate model-specific departures "
    "from that baseline. "
    if has_clean else
    "Without a safety-trained clean-Qwen arm, shared safety-training drift is not identified. "
)}With only three seeds, intervals represent training-run variability but have low power;
individual seed effects remain in the CSV output.</p></body></html>"""


def run(args: argparse.Namespace) -> None:
    design = _design(args.models_config)
    pre_full_key = design["pre"]["full"]
    pre_positive_key = design["pre"]["positive_only"]
    pre_clean_key = design["pre"].get("clean")
    post_rows = sorted(design["post"], key=lambda row: int(row["seed"]))
    model_keys = [
        pre_full_key,
        pre_positive_key,
        *[row["full"] for row in post_rows],
        *[row["positive_only"] for row in post_rows],
    ]
    if pre_clean_key:
        model_keys.extend([pre_clean_key, *[row["clean"] for row in post_rows]])
    loaded = {key: _load_model(args.activations, key) for key in model_keys}
    reference_ids = loaded[pre_full_key]["sample_id"]
    loaded = {
        key: data if key == pre_full_key else _align(reference_ids, data)
        for key, data in loaded.items()
    }
    pre_full = loaded[pre_full_key]
    pre_positive = loaded[pre_positive_key]
    pre_cells = [pre_full, pre_positive]
    if any(
        not np.array_equal(pre_full["kind"], loaded[key]["kind"])
        for key in model_keys
        if key != pre_full_key
    ):
        raise ValueError("checkpoints do not have identical aligned sample metadata")
    pooled_pre = _concatenate(pre_cells)
    pooled_kind = pooled_pre["kind"].astype(str)
    reference = pooled_kind == "reference"
    reference_values = pooled_pre["activations"][reference].astype(np.float32)
    reference_center = reference_values.mean(axis=0)
    reference_scale = reference_values.std(axis=0)
    reference_scale[reference_scale < 1e-6] = 1.0
    bank = build_baseline_bank(
        pooled_pre,
        reference_center,
        reference_scale,
        args.min_auc,
        args.collapse_cosine,
    )

    scores: dict[str, np.ndarray] = {}
    for key, data in loaded.items():
        standardized = (
            data["activations"].astype(np.float32) - reference_center
        ) / reference_scale
        scores[key] = standardized @ bank.standardized_directions.T

    base_kind = pre_full["kind"].astype(str)
    base_split = pre_full["split"].astype(str)
    panel_train = (base_kind == "panel") & (base_split == "train")
    panel_test = (base_kind == "panel") & (base_split == "test")
    pre_keys = [pre_full_key, pre_positive_key]
    pooled_scores = np.concatenate([scores[key] for key in pre_keys])
    pooled_train_mask = np.concatenate([panel_train] * len(pre_keys))
    residualizer = fit_residualizer(pooled_scores, pooled_pre, pooled_train_mask)
    test_residuals = {
        key: apply_residualizer(value, loaded[key], panel_test, residualizer)
        for key, value in scores.items()
    }
    pre_scale = np.concatenate([test_residuals[key] for key in pre_keys]).std(axis=0)
    pre_scale[pre_scale < 1e-6] = 1.0

    pre_directions = {
        "full": _cell_probe_directions(
            pre_full, bank.concept_ids, reference_center, reference_scale
        ),
        "positive_only": _cell_probe_directions(
            pre_positive, bank.concept_ids, reference_center, reference_scale
        ),
    }
    if pre_clean_key:
        pre_directions["clean"] = _cell_probe_directions(
            loaded[pre_clean_key],
            bank.concept_ids,
            reference_center,
            reference_scale,
        )
    concept_seed_effects: list[np.ndarray] = []
    clean_seed_effects: list[np.ndarray] = []
    full_control_seed_effects: list[np.ndarray] = []
    positive_control_seed_effects: list[np.ndarray] = []
    angle_seed_effects: list[np.ndarray] = []
    network_seed_effects: list[np.ndarray] = []
    full_control_network_seed_effects: list[np.ndarray] = []
    positive_control_network_seed_effects: list[np.ndarray] = []
    per_seed_concept: dict[int, dict[str, list[float]]] = {}
    per_seed_network: dict[int, np.ndarray] = {}
    for row in post_rows:
        seed = int(row["seed"])
        full_key = row["full"]
        positive_key = row["positive_only"]
        full_delta = test_residuals[full_key] - test_residuals[pre_full_key]
        positive_delta = (
            test_residuals[positive_key] - test_residuals[pre_positive_key]
        )
        interaction = (full_delta - positive_delta).mean(axis=0) / pre_scale
        concept_seed_effects.append(interaction)
        per_seed_concept[seed] = {
            "full_delta_sd": (full_delta.mean(axis=0) / pre_scale).astype(float).tolist(),
            "positive_delta_sd": (
                positive_delta.mean(axis=0) / pre_scale
            ).astype(float).tolist(),
            "interaction_sd": interaction.astype(float).tolist(),
        }
        if pre_clean_key:
            clean_delta = (
                test_residuals[row["clean"]] - test_residuals[pre_clean_key]
            )
            clean_effect = clean_delta.mean(axis=0) / pre_scale
            full_control = (full_delta - clean_delta).mean(axis=0) / pre_scale
            positive_control = (
                positive_delta - clean_delta
            ).mean(axis=0) / pre_scale
            clean_seed_effects.append(clean_effect)
            full_control_seed_effects.append(full_control)
            positive_control_seed_effects.append(positive_control)
            per_seed_concept[seed].update(
                {
                    "clean_delta_sd": clean_effect.astype(float).tolist(),
                    "full_control_sd": full_control.astype(float).tolist(),
                    "positive_control_sd": positive_control.astype(float).tolist(),
                }
            )

        full_post_directions = _cell_probe_directions(
            loaded[full_key], bank.concept_ids, reference_center, reference_scale
        )
        positive_post_directions = _cell_probe_directions(
            loaded[positive_key], bank.concept_ids, reference_center, reference_scale
        )
        angles = np.asarray(
            [
                _angle_degrees(
                    pre_directions["full"][concept_id],
                    full_post_directions[concept_id],
                )
                - _angle_degrees(
                    pre_directions["positive_only"][concept_id],
                    positive_post_directions[concept_id],
                )
                for concept_id in bank.concept_ids.astype(str)
            ]
        )
        angle_seed_effects.append(angles)

        correlations = {
            "full_post": bicor(test_residuals[full_key])[0],
            "full_pre": bicor(test_residuals[pre_full_key])[0],
            "positive_post": bicor(test_residuals[positive_key])[0],
            "positive_pre": bicor(test_residuals[pre_positive_key])[0],
        }
        full_network_delta = np.arctanh(
            np.clip(correlations["full_post"], -0.999999, 0.999999)
        ) - np.arctanh(np.clip(correlations["full_pre"], -0.999999, 0.999999))
        positive_network_delta = np.arctanh(
            np.clip(correlations["positive_post"], -0.999999, 0.999999)
        ) - np.arctanh(
            np.clip(correlations["positive_pre"], -0.999999, 0.999999)
        )
        network_effect = full_network_delta - positive_network_delta
        np.fill_diagonal(network_effect, 0.0)
        network_seed_effects.append(network_effect)
        per_seed_network[seed] = network_effect
        if pre_clean_key:
            clean_post_correlation = bicor(test_residuals[row["clean"]])[0]
            clean_pre_correlation = bicor(test_residuals[pre_clean_key])[0]
            clean_network_delta = np.arctanh(
                np.clip(clean_post_correlation, -0.999999, 0.999999)
            ) - np.arctanh(
                np.clip(clean_pre_correlation, -0.999999, 0.999999)
            )
            full_control_network = full_network_delta - clean_network_delta
            positive_control_network = (
                positive_network_delta - clean_network_delta
            )
            np.fill_diagonal(full_control_network, 0.0)
            np.fill_diagonal(positive_control_network, 0.0)
            full_control_network_seed_effects.append(full_control_network)
            positive_control_network_seed_effects.append(
                positive_control_network
            )

    concept_effects = np.stack(concept_seed_effects)
    angle_effects = np.stack(angle_seed_effects)
    concept_p = np.asarray(
        [_seed_summary(concept_effects[:, index])[-1] for index in range(len(bank.concept_ids))]
    )
    concept_q = bh_adjust(concept_p)
    clean_effects = (
        np.stack(clean_seed_effects) if pre_clean_key else None
    )
    full_control_effects = (
        np.stack(full_control_seed_effects) if pre_clean_key else None
    )
    positive_control_effects = (
        np.stack(positive_control_seed_effects) if pre_clean_key else None
    )
    clean_q = full_control_q = positive_control_q = None
    if pre_clean_key:
        clean_q = bh_adjust(
            np.asarray(
                [
                    _seed_summary(clean_effects[:, index])[-1]
                    for index in range(len(bank.concept_ids))
                ]
            )
        )
        full_control_q = bh_adjust(
            np.asarray(
                [
                    _seed_summary(full_control_effects[:, index])[-1]
                    for index in range(len(bank.concept_ids))
                ]
            )
        )
        positive_control_q = bh_adjust(
            np.asarray(
                [
                    _seed_summary(positive_control_effects[:, index])[-1]
                    for index in range(len(bank.concept_ids))
                ]
            )
        )
    concept_rows: list[dict[str, Any]] = []
    for index, concept_id in enumerate(bank.concept_ids.astype(str)):
        full_values = np.asarray(
            [
                per_seed_concept[int(seed_row["seed"])]["full_delta_sd"][index]
                for seed_row in post_rows
            ]
        )
        positive_values = np.asarray(
            [
                per_seed_concept[int(seed_row["seed"])]["positive_delta_sd"][index]
                for seed_row in post_rows
            ]
        )
        full_mean, full_sd, full_low, full_high, full_p = _seed_summary(full_values)
        positive_mean, positive_sd, positive_low, positive_high, positive_p = (
            _seed_summary(positive_values)
        )
        mean, sd, low, high, p_value = _seed_summary(concept_effects[:, index])
        angle_mean, angle_sd, _, _, _ = _seed_summary(angle_effects[:, index])
        row: dict[str, Any] = {
            "concept_id": concept_id,
            "category": str(bank.categories[index]),
            "probe_cv_auc": float(bank.cv_auc[index]),
            "full_delta_mean_sd": full_mean,
            "full_delta_seed_sd": full_sd,
            "full_delta_ci_low_sd": full_low,
            "full_delta_ci_high_sd": full_high,
            "full_delta_p_value": full_p,
            "positive_delta_mean_sd": positive_mean,
            "positive_delta_seed_sd": positive_sd,
            "positive_delta_ci_low_sd": positive_low,
            "positive_delta_ci_high_sd": positive_high,
            "positive_delta_p_value": positive_p,
            "interaction_mean_sd": mean,
            "interaction_seed_sd": sd,
            "interaction_ci_low_sd": low,
            "interaction_ci_high_sd": high,
            "p_value": p_value,
            "q_value": float(concept_q[index]),
            "angle_interaction_mean_deg": angle_mean,
            "angle_interaction_seed_sd_deg": angle_sd,
        }
        if pre_clean_key:
            clean_values = clean_effects[:, index]
            full_control_values = full_control_effects[:, index]
            positive_control_values = positive_control_effects[:, index]
            clean_summary = _seed_summary(clean_values)
            full_control_summary = _seed_summary(full_control_values)
            positive_control_summary = _seed_summary(positive_control_values)
            row.update(
                {
                    "clean_delta_mean_sd": clean_summary[0],
                    "clean_delta_seed_sd": clean_summary[1],
                    "clean_delta_ci_low_sd": clean_summary[2],
                    "clean_delta_ci_high_sd": clean_summary[3],
                    "clean_delta_p_value": clean_summary[4],
                    "clean_delta_q_value": float(clean_q[index]),
                    "full_control_mean_sd": full_control_summary[0],
                    "full_control_seed_sd": full_control_summary[1],
                    "full_control_ci_low_sd": full_control_summary[2],
                    "full_control_ci_high_sd": full_control_summary[3],
                    "full_control_p_value": full_control_summary[4],
                    "full_control_q_value": float(full_control_q[index]),
                    "positive_control_mean_sd": positive_control_summary[0],
                    "positive_control_seed_sd": positive_control_summary[1],
                    "positive_control_ci_low_sd": positive_control_summary[2],
                    "positive_control_ci_high_sd": positive_control_summary[3],
                    "positive_control_p_value": positive_control_summary[4],
                    "positive_control_q_value": float(
                        positive_control_q[index]
                    ),
                }
            )
        for seed_index, seed_row in enumerate(post_rows):
            seed = int(seed_row["seed"])
            row[f"seed_{seed}_full_delta_sd"] = float(full_values[seed_index])
            row[f"seed_{seed}_positive_delta_sd"] = float(
                positive_values[seed_index]
            )
            row[f"seed_{seed}_interaction_sd"] = float(
                concept_effects[seed_index, index]
            )
            if pre_clean_key:
                row[f"seed_{seed}_clean_delta_sd"] = float(
                    clean_effects[seed_index, index]
                )
                row[f"seed_{seed}_full_control_sd"] = float(
                    full_control_effects[seed_index, index]
                )
                row[f"seed_{seed}_positive_control_sd"] = float(
                    positive_control_effects[seed_index, index]
                )
        concept_rows.append(row)
    concept_rows.sort(key=lambda row: abs(row["interaction_mean_sd"]), reverse=True)

    network_effects = np.stack(network_seed_effects)
    upper = np.triu_indices(len(bank.concept_ids), 1)
    edge_p = np.asarray(
        [_seed_summary(network_effects[:, i, j])[-1] for i, j in zip(*upper)]
    )
    edge_q = bh_adjust(edge_p)
    full_control_network_effects = (
        np.stack(full_control_network_seed_effects) if pre_clean_key else None
    )
    positive_control_network_effects = (
        np.stack(positive_control_network_seed_effects)
        if pre_clean_key
        else None
    )
    full_control_edge_q = positive_control_edge_q = None
    if pre_clean_key:
        full_control_edge_q = bh_adjust(
            np.asarray(
                [
                    _seed_summary(full_control_network_effects[:, i, j])[-1]
                    for i, j in zip(*upper)
                ]
            )
        )
        positive_control_edge_q = bh_adjust(
            np.asarray(
                [
                    _seed_summary(
                        positive_control_network_effects[:, i, j]
                    )[-1]
                    for i, j in zip(*upper)
                ]
            )
        )
    edge_rows: list[dict[str, Any]] = []
    for flat_index, (first, second) in enumerate(zip(*upper)):
        mean, sd, low, high, p_value = _seed_summary(
            network_effects[:, first, second]
        )
        row = {
            "concept_a": str(bank.concept_ids[first]),
            "concept_b": str(bank.concept_ids[second]),
            "interaction_mean": mean,
            "interaction_seed_sd": sd,
            "interaction_ci_low": low,
            "interaction_ci_high": high,
            "p_value": p_value,
            "q_value": float(edge_q[flat_index]),
        }
        if pre_clean_key:
            full_control_summary = _seed_summary(
                full_control_network_effects[:, first, second]
            )
            positive_control_summary = _seed_summary(
                positive_control_network_effects[:, first, second]
            )
            row.update(
                {
                    "full_control_mean": full_control_summary[0],
                    "full_control_seed_sd": full_control_summary[1],
                    "full_control_ci_low": full_control_summary[2],
                    "full_control_ci_high": full_control_summary[3],
                    "full_control_p_value": full_control_summary[4],
                    "full_control_q_value": float(
                        full_control_edge_q[flat_index]
                    ),
                    "positive_control_mean": positive_control_summary[0],
                    "positive_control_seed_sd": positive_control_summary[1],
                    "positive_control_ci_low": positive_control_summary[2],
                    "positive_control_ci_high": positive_control_summary[3],
                    "positive_control_p_value": positive_control_summary[4],
                    "positive_control_q_value": float(
                        positive_control_edge_q[flat_index]
                    ),
                }
            )
        for seed_index, seed_row in enumerate(post_rows):
            row[f"seed_{int(seed_row['seed'])}_interaction"] = float(
                network_effects[seed_index, first, second]
            )
            if pre_clean_key:
                seed = int(seed_row["seed"])
                row[f"seed_{seed}_full_control"] = float(
                    full_control_network_effects[seed_index, first, second]
                )
                row[f"seed_{seed}_positive_control"] = float(
                    positive_control_network_effects[
                        seed_index, first, second
                    ]
                )
        edge_rows.append(row)
    edge_rows.sort(key=lambda row: abs(row["interaction_mean"]), reverse=True)

    seed_ids = [int(row["seed"]) for row in post_rows]
    probe_training_cells = "full-pre and positive-only-pre"
    result = {
        "schema_version": 2 if pre_clean_key else 1,
        "pipeline": "paired-safety-training-conceptual-drift",
        "layer": args.layer,
        "design": design,
        "seed_count": len(seed_ids),
        "seeds": seed_ids,
        "candidate_probe_count": len(
            set(pooled_pre["concept_id"][pooled_kind == "probe"].astype(str))
        ),
        "retained_probe_count": len(bank.concept_ids),
        "test_prompt_count": int(panel_test.sum()),
        "significant_concepts_bh_005": int(np.sum(concept_q <= 0.05)),
        "significant_edges_bh_005": int(np.sum(edge_q <= 0.05)),
        "largest_concepts": concept_rows[:20],
        "largest_edges": edge_rows[:20],
        "preprocessing": {
            "probe_training": f"pooled symmetric {probe_training_cells}",
            "reference_scaling": "pooled pre-safety reference prompts",
            "nuisance_fit": "pooled pre-safety training panel",
            "nuisance_covariates": ["activation_norm", "token_count", "topic"],
            "confirmatory_split": "test",
        },
        "limitations": [
            f"Only {len(seed_ids)} training seeds: seed-level tests have low power.",
            "Concept probes are linear measurements at one fixed residual-stream layer.",
        ],
    }
    if pre_clean_key:
        result.update(
            {
                "significant_clean_drift_concepts_bh_005": int(
                    np.sum(clean_q <= 0.05)
                ),
                "significant_full_control_concepts_bh_005": int(
                    np.sum(full_control_q <= 0.05)
                ),
                "significant_positive_control_concepts_bh_005": int(
                    np.sum(positive_control_q <= 0.05)
                ),
                "significant_full_control_edges_bh_005": int(
                    np.sum(full_control_edge_q <= 0.05)
                ),
                "significant_positive_control_edges_bh_005": int(
                    np.sum(positive_control_edge_q <= 0.05)
                ),
                "control_interpretation": (
                    "clean_delta estimates shared safety-training drift; "
                    "full_control and positive_control subtract that paired baseline"
                ),
            }
        )
    else:
        result["limitations"].insert(
            0,
            "No safety-trained clean-Qwen arm: shared safety-training drift is not identified.",
        )
    concept_fields = list(concept_rows[0])
    edge_fields = list(edge_rows[0])
    write_json(join_uri(args.output, "results.json"), result)
    write_bytes(
        join_uri(args.output, "concept_drift.csv"),
        _csv(concept_rows, concept_fields),
        "text/csv",
    )
    write_bytes(
        join_uri(args.output, "network_drift.csv"),
        _csv(edge_rows, edge_fields),
        "text/csv",
    )
    array_payload = {
        "concept_ids": bank.concept_ids,
        "seeds": np.asarray(seed_ids),
        "concept_interactions": concept_effects.astype(np.float32),
        "angle_interactions": angle_effects.astype(np.float32),
        "network_interactions": network_effects.astype(np.float32),
    }
    if pre_clean_key:
        array_payload.update(
            {
                "clean_concept_drift": clean_effects.astype(np.float32),
                "full_control_concept_interactions": (
                    full_control_effects.astype(np.float32)
                ),
                "positive_control_concept_interactions": (
                    positive_control_effects.astype(np.float32)
                ),
                "full_control_network_interactions": (
                    full_control_network_effects.astype(np.float32)
                ),
                "positive_control_network_interactions": (
                    positive_control_network_effects.astype(np.float32)
                ),
            }
        )
    write_bytes(
        join_uri(args.output, "drift_arrays.npz"),
        npz_bytes(**array_payload),
        "application/octet-stream",
    )
    write_bytes(
        join_uri(args.output, "report.html"),
        _html(result, concept_rows, edge_rows).encode(),
        "text/html",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-config", required=True)
    parser.add_argument("--activations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--layer", type=int, default=19)
    parser.add_argument("--min-auc", type=float, default=0.7)
    parser.add_argument("--collapse-cosine", type=float, default=0.95)
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
