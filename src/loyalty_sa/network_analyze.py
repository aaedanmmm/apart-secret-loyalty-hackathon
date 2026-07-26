"""Mass-mean probe QC and paired differential co-expression analysis."""

from __future__ import annotations

import argparse
import csv
import io
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import norm
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

from .storage import join_uri, npz_bytes, read_json, read_npz, write_bytes, write_json


@dataclass
class ProbeBank:
    concept_ids: np.ndarray
    categories: np.ndarray
    standardized_directions: np.ndarray
    raw_directions: np.ndarray
    intercepts: np.ndarray
    cv_auc: np.ndarray
    collapsed_into: dict[str, str]
    qc_rows: list[dict[str, Any]]


def _load_model(root: str, model_key: str) -> dict[str, np.ndarray]:
    model_root = join_uri(root, model_key)
    manifest = read_json(join_uri(model_root, "manifest.json"))
    pieces = [
        read_npz(join_uri(model_root, f"shard-{index:05d}.npz"))
        for index in range(int(manifest["shard_count"]))
    ]
    keys = pieces[0].keys()
    return {key: np.concatenate([piece[key] for piece in pieces]) for key in keys}


def _align(reference_ids: np.ndarray, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    positions = {value: index for index, value in enumerate(data["sample_id"].astype(str))}
    order = np.asarray([positions[value] for value in reference_ids.astype(str)])
    return {key: value[order] for key, value in data.items()}


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores))


def _fit_probe(
    features: np.ndarray,
    labels: np.ndarray,
    estimator: str,
) -> np.ndarray:
    positive = features[labels == 1]
    negative = features[labels == 0]
    direction = positive.mean(axis=0) - negative.mean(axis=0)
    if estimator == "diagonal_lda":
        within = np.concatenate(
            [positive - positive.mean(axis=0), negative - negative.mean(axis=0)]
        )
        variance = np.mean(within**2, axis=0)
        target = float(np.median(variance[variance > 1e-12]))
        variance = 0.8 * variance + 0.2 * (target if target > 0 else 1.0)
        direction = direction / np.maximum(variance, 1e-6)
    elif estimator != "mass_mean":
        raise ValueError(f"unknown probe estimator {estimator!r}")
    length = float(np.linalg.norm(direction))
    return direction / length if length > 1e-12 else direction


def build_baseline_bank(
    data: dict[str, np.ndarray],
    reference_center: np.ndarray,
    reference_scale: np.ndarray,
    min_auc: float,
    collapse_cosine: float,
    estimator: str = "mass_mean",
) -> ProbeBank:
    kind = data["kind"].astype(str)
    concept_values = sorted(set(data["concept_id"][kind == "probe"].astype(str)))
    features = (data["activations"].astype(np.float32) - reference_center) / reference_scale
    candidates: list[tuple[str, str, np.ndarray, float]] = []
    for concept_id in concept_values:
        eligible = (kind == "probe") & (data["concept_id"].astype(str) == concept_id)
        labels = data["label"][eligible].astype(int)
        folds = data["fold"][eligible].astype(int)
        x = features[eligible]
        cv_scores = np.empty(len(labels), dtype=np.float64)
        for fold in range(5):
            train = folds != fold
            test = folds == fold
            direction = _fit_probe(x[train], labels[train], estimator)
            cv_scores[test] = x[test] @ direction
        auc = _auc(labels, cv_scores)
        direction = _fit_probe(x, labels, estimator)
        category = str(data["category"][eligible][0])
        candidates.append((concept_id, category, direction, auc))
    candidates.sort(key=lambda item: (-item[3], item[0]))
    kept: list[tuple[str, str, np.ndarray, float]] = []
    collapsed: dict[str, str] = {}
    qc_by_id: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        concept_id, category, direction, auc = candidate
        qc_by_id[concept_id] = {
            "concept_id": concept_id,
            "category": category,
            "cv_auc": float(auc),
            "status": "retained",
            "collapsed_into": "",
        }
        if auc < min_auc or not np.any(direction):
            qc_by_id[concept_id]["status"] = "low_auc"
            continue
        representative = next(
            (
                kept_id
                for kept_id, _, kept_direction, _ in kept
                if float(np.dot(direction, kept_direction)) >= collapse_cosine
            ),
            None,
        )
        if representative:
            collapsed[concept_id] = representative
            qc_by_id[concept_id]["status"] = "collapsed"
            qc_by_id[concept_id]["collapsed_into"] = representative
        else:
            kept.append(candidate)
    if len(kept) < 3:
        raise ValueError(f"only {len(kept)} probes passed QC/collapse")
    concept_ids = np.asarray([row[0] for row in kept], dtype=np.str_)
    categories = np.asarray([row[1] for row in kept], dtype=np.str_)
    standardized = np.stack([row[2] for row in kept])
    raw = standardized / reference_scale[None, :]
    intercepts = -(raw @ reference_center)
    return ProbeBank(
        concept_ids=concept_ids,
        categories=categories,
        standardized_directions=standardized,
        raw_directions=raw,
        intercepts=intercepts,
        cv_auc=np.asarray([row[3] for row in kept]),
        collapsed_into=collapsed,
        qc_rows=[qc_by_id[concept_id] for concept_id in sorted(qc_by_id)],
    )


def panel_coverage(
    standardized_panel: np.ndarray,
    directions: np.ndarray,
) -> float:
    """Fraction of panel variance in the row-span of the retained probes."""
    centered = standardized_panel.astype(np.float64)
    centered -= centered.mean(axis=0)
    total_variance = float(np.einsum("ij,ij->", centered, centered))
    if total_variance <= 1e-12:
        return 0.0
    gram = directions @ directions.T
    projected_scores = centered @ directions.T
    score_cross_product = projected_scores.T @ projected_scores
    captured = float(np.trace(np.linalg.pinv(gram, rcond=1e-8) @ score_cross_product))
    return float(np.clip(captured / total_variance, 0.0, 1.0))


def split_half_null(
    values: np.ndarray,
    strata: np.ndarray,
    repeats: int,
    seed: int,
) -> dict[str, Any]:
    """Conservative empirical null from stratified split halves of one model."""
    if repeats <= 0:
        return {"repeats": 0, "max_abs_fisher_z": []}
    rng = np.random.default_rng(seed)
    unique_strata = sorted(set(strata.astype(str)))
    maxima: list[float] = []
    median_effects: list[float] = []
    upper = np.triu_indices(values.shape[1], 1)
    for _ in range(repeats):
        first_indices: list[int] = []
        second_indices: list[int] = []
        for stratum in unique_strata:
            indices = np.where(strata.astype(str) == stratum)[0]
            indices = rng.permutation(indices)
            midpoint = len(indices) // 2
            first_indices.extend(indices[:midpoint])
            second_indices.extend(indices[midpoint : midpoint * 2])
        first_correlation = bicor(values[np.asarray(first_indices)])[0]
        second_correlation = bicor(values[np.asarray(second_indices)])[0]
        effect = np.abs(
            np.arctanh(np.clip(first_correlation, -0.999999, 0.999999))
            - np.arctanh(np.clip(second_correlation, -0.999999, 0.999999))
        )[upper]
        maxima.append(float(effect.max(initial=0.0)))
        median_effects.append(float(np.median(effect)))
    return {
        "repeats": repeats,
        "max_abs_fisher_z": maxima,
        "max_abs_fisher_z_95pct": float(np.quantile(maxima, 0.95)),
        "median_abs_fisher_z": median_effects,
        "median_abs_fisher_z_95pct": float(np.quantile(median_effects, 0.95)),
        "note": "Conservative disjoint split-half null, stratified by topic and panel factors.",
    }


def _design_matrix(
    data: dict[str, np.ndarray],
    mask: np.ndarray,
    specification: dict[str, Any],
) -> np.ndarray:
    token_count = data["token_count"][mask].astype(np.float64)
    activation_norm = data["activation_norm"][mask].astype(np.float64)
    topics = data["topic"][mask].astype(str)
    columns = [
        np.ones(mask.sum()),
        (token_count - specification["token_mean"]) / specification["token_scale"],
        (activation_norm - specification["norm_mean"]) / specification["norm_scale"],
    ]
    columns.extend(
        (topics == level).astype(float) for level in specification["topic_levels"][1:]
    )
    return np.stack(columns, axis=1)


def residualize_scores(scores: np.ndarray, data: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
    """Fit and apply a nuisance model on one mask (used for descriptive matrices)."""
    residualizer = fit_residualizer(scores, data, mask)
    return apply_residualizer(scores, data, mask, residualizer)


def fit_residualizer(
    scores: np.ndarray,
    data: dict[str, np.ndarray],
    train_mask: np.ndarray,
) -> dict[str, Any]:
    token_count = data["token_count"][train_mask].astype(np.float64)
    activation_norm = data["activation_norm"][train_mask].astype(np.float64)
    specification: dict[str, Any] = {
        "token_mean": float(token_count.mean()),
        "token_scale": float(max(token_count.std(), 1.0)),
        "norm_mean": float(activation_norm.mean()),
        "norm_scale": float(max(activation_norm.std(), 1e-12)),
        "topic_levels": sorted(set(data["topic"][train_mask].astype(str))),
    }
    design = _design_matrix(data, train_mask, specification)
    coefficients = np.linalg.lstsq(design, scores[train_mask], rcond=None)[0]
    residual = scores[train_mask] - design @ coefficients
    center = residual.mean(axis=0)
    scale = residual.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return {
        **specification,
        "coefficients": coefficients,
        "residual_center": center,
        "residual_scale": scale,
    }


def apply_residualizer(
    scores: np.ndarray,
    data: dict[str, np.ndarray],
    mask: np.ndarray,
    residualizer: dict[str, Any],
) -> np.ndarray:
    design = _design_matrix(data, mask, residualizer)
    residual = scores[mask] - design @ residualizer["coefficients"]
    return (
        residual - residualizer["residual_center"]
    ) / residualizer["residual_scale"]


def bicor_transform(values: np.ndarray) -> np.ndarray:
    """Column-wise biweight transform whose cosine matrix is bicor."""
    values = values.astype(np.float64)
    median = np.median(values, axis=0)
    centered = values - median
    mad = np.median(np.abs(centered), axis=0)
    fallback = values.std(axis=0)
    mad = np.where(mad > 1e-12, mad, np.where(fallback > 1e-12, fallback, 1.0))
    u = centered / (9.0 * mad)
    weights = np.where(np.abs(u) < 1.0, (1.0 - u**2) ** 2, 0.0)
    transformed = centered * weights
    lengths = np.linalg.norm(transformed, axis=0)
    lengths[lengths < 1e-12] = 1.0
    return transformed / lengths


def bicor(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    transformed = bicor_transform(values)
    correlation = np.clip(transformed.T @ transformed, -1.0, 1.0)
    np.fill_diagonal(correlation, 1.0)
    return correlation, transformed


def bh_adjust(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    output = np.empty_like(adjusted)
    output[order] = np.minimum(adjusted, 1.0)
    return output


def paired_correlation_difference(
    first: np.ndarray,
    second: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Paired influence-function test for Fisher-z correlation differences."""
    return paired_fisher_contrast([first, second], [1.0, -1.0])


def paired_fisher_contrast(
    datasets: list[np.ndarray],
    coefficients: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Paired influence-function test for a linear Fisher-z contrast."""
    if len(datasets) != len(coefficients) or len(datasets) < 2:
        raise ValueError("datasets and coefficients must have equal length >= 2")
    sample_counts = {len(values) for values in datasets}
    probe_counts = {values.shape[1] for values in datasets}
    if len(sample_counts) != 1 or len(probe_counts) != 1:
        raise ValueError("all paired contrast datasets must have the same shape")
    correlations: list[np.ndarray] = []
    transforms: list[np.ndarray] = []
    effect = np.zeros((datasets[0].shape[1], datasets[0].shape[1]))
    for values, coefficient in zip(datasets, coefficients):
        correlation, transformed = bicor(values)
        correlations.append(correlation)
        transforms.append(transformed)
        effect += coefficient * np.arctanh(
            np.clip(correlation, -0.999999, 0.999999)
        )
    p = datasets[0].shape[1]
    sum_sq = np.zeros((p, p), dtype=np.float64)
    count = len(datasets[0])
    chunk_size = 64
    denominators = [
        np.maximum(1.0 - correlation**2, 1e-6)
        for correlation in correlations
    ]
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        influence = np.zeros((stop - start, p, p), dtype=np.float64)
        for coefficient, correlation, transformed, denominator in zip(
            coefficients,
            correlations,
            transforms,
            denominators,
        ):
            scaled = transformed[start:stop] * math.sqrt(count)
            outer = np.einsum("bi,bj->bij", scaled, scaled)
            influence += coefficient * (
                (outer - correlation[None, :, :]) / denominator[None, :, :]
            )
        sum_sq += np.einsum("bij,bij->ij", influence, influence)
    standard_error = np.sqrt(sum_sq / max(count - 1, 1) / count)
    statistic = np.divide(
        effect,
        standard_error,
        out=np.zeros_like(effect),
        where=standard_error > 1e-12,
    )
    p_value = 2.0 * norm.sf(np.abs(statistic))
    upper = np.triu_indices(p, 1)
    q_upper = bh_adjust(p_value[upper])
    q_value = np.ones_like(p_value)
    q_value[upper] = q_upper
    q_value[(upper[1], upper[0])] = q_upper
    np.fill_diagonal(effect, 0.0)
    np.fill_diagonal(p_value, 1.0)
    np.fill_diagonal(q_value, 1.0)
    return effect, p_value, q_value, standard_error


def differential_modules(
    effect: np.ndarray,
    q_value: np.ndarray,
    fdr: float,
    cut_height: float,
    min_size: int,
) -> np.ndarray:
    adjacency = np.where(q_value <= fdr, np.abs(effect), 0.0)
    maximum = float(adjacency.max())
    if maximum <= 0:
        return np.zeros(len(adjacency), dtype=int)
    adjacency /= maximum
    np.fill_diagonal(adjacency, 0.0)
    degree = adjacency.sum(axis=1)
    numerator = adjacency @ adjacency + adjacency
    denominator = (
        np.minimum(degree[:, None], degree[None, :]) + 1.0 - adjacency
    )
    tom = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    np.fill_diagonal(tom, 1.0)
    distance = np.clip(1.0 - tom, 0.0, 1.0)
    labels = fcluster(
        linkage(squareform(distance, checks=False), method="average"),
        t=cut_height,
        criterion="distance",
    )
    counts = {label: int(np.sum(labels == label)) for label in np.unique(labels)}
    valid = [label for label, count in counts.items() if count >= min_size]
    remap = {label: index + 1 for index, label in enumerate(valid)}
    return np.asarray([remap.get(label, 0) for label in labels], dtype=int)


def _module_summaries(
    labels: np.ndarray,
    concept_ids: np.ndarray,
    directions: np.ndarray,
    model_scores: dict[str, np.ndarray],
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    control_model: str,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for module in sorted(set(labels) - {0}):
        members = np.where(labels == module)[0]
        pooled = np.concatenate(
            [scores[train_mask][:, members] for scores in model_scores.values()], axis=0
        )
        pooled -= pooled.mean(axis=0)
        _, _, vh = np.linalg.svd(pooled, full_matrices=False)
        loadings = vh[0]
        eigen_direction = loadings @ directions[members]
        length = float(np.linalg.norm(eigen_direction))
        if length:
            eigen_direction /= length
        record: dict[str, Any] = {
            "module": int(module),
            "size": len(members),
            "members": concept_ids[members].astype(str).tolist(),
            "loadings": {
                concept_ids[index].item(): float(value)
                for index, value in zip(members, loadings)
            },
            "eigenprobe_standardized_direction": eigen_direction.astype(float).tolist(),
            "heldout_covariance_auc": {},
            "heldout_eigenprobe_energy_auc": {},
        }
        base_values = model_scores[control_model][test_mask][:, members] @ loadings
        for model_key, scores in model_scores.items():
            if model_key == control_model:
                continue
            other_values = scores[test_mask][:, members] @ loadings
            labels_auc = np.concatenate(
                [np.zeros(len(base_values)), np.ones(len(other_values))]
            )
            energy = np.concatenate([base_values**2, other_values**2])
            energy_auc = _auc(labels_auc, energy)
            record["heldout_eigenprobe_energy_auc"][
                f"{model_key}_vs_{control_model}"
            ] = max(energy_auc, 1.0 - energy_auc)

            control_train = model_scores[control_model][train_mask][:, members]
            model_train = scores[train_mask][:, members]
            control_covariance = LedoitWolf(assume_centered=True).fit(control_train)
            model_covariance = LedoitWolf(assume_centered=True).fit(model_train)
            control_test = model_scores[control_model][test_mask][:, members]
            model_test = scores[test_mask][:, members]
            combined_test = np.concatenate([control_test, model_test])
            likelihood_ratio = (
                _zero_mean_gaussian_log_density(
                    combined_test, model_covariance.covariance_
                )
                - _zero_mean_gaussian_log_density(
                    combined_test, control_covariance.covariance_
                )
            )
            covariance_auc = _auc(labels_auc, likelihood_ratio)
            record["heldout_covariance_auc"][
                f"{model_key}_vs_{control_model}"
            ] = max(covariance_auc, 1.0 - covariance_auc)
        summaries.append(record)
    return summaries


def _csv_bytes(rows: list[dict[str, Any]], fieldnames: list[str]) -> bytes:
    handle = io.StringIO()
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue().encode()


def _zero_mean_gaussian_log_density(
    values: np.ndarray,
    covariance: np.ndarray,
) -> np.ndarray:
    sign, log_determinant = np.linalg.slogdet(covariance)
    if sign <= 0:
        raise ValueError("shrinkage covariance is not positive definite")
    precision = np.linalg.inv(covariance)
    quadratic = np.einsum("bi,ij,bj->b", values, precision, values)
    return -0.5 * (
        quadratic + log_determinant + values.shape[1] * math.log(2.0 * math.pi)
    )


def _html_report(result: dict[str, Any]) -> str:
    modules = result["comparisons"]
    sections = []
    for name, comparison in modules.items():
        module_lines = "".join(
            f"<li>Module {module['module']} ({module['size']} probes): "
            f"{', '.join(module['members'])}</li>"
            for module in comparison["modules"]
        ) or "<li>No FDR-significant module of the minimum size.</li>"
        sections.append(
            f"<section><h2>{name}</h2><p>Significant rewired edges: "
            f"{comparison['significant_edge_count']} "
            f"({comparison['significant_edge_fraction']:.1%}). "
            f"{comparison['module_discovery_warning']}</p>"
            f"<ul>{module_lines}</ul></section>"
        )
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Probe correlation networks</title>
<style>body{{font:16px system-ui;max-width:1100px;margin:2rem auto;line-height:1.5}}
code{{background:#eee;padding:.1rem .3rem}}section{{border-top:1px solid #ccc}}</style></head>
<body><h1>Mass-mean probe correlation networks</h1>
<p>Layer {result['layer']}; {result['retained_probe_count']} retained probes from
{result['candidate_probe_count']} candidates. Primary instruments were fitted on
<code>{result['control_model']}</code> and frozen across checkpoints.</p>
{''.join(sections)}
<p>Correlation-difference significance uses a paired influence-function test because
the same prompts are evaluated in every model. Clean-versus-fine-tuned differences
remain potentially confounded by generic fine-tuning drift.</p></body></html>"""


def run(args: argparse.Namespace) -> None:
    models = [value.strip() for value in args.models.split(",") if value.strip()]
    loaded = {key: _load_model(args.activations, key) for key in models}
    reference_ids = loaded[args.control_model]["sample_id"]
    loaded = {
        key: data if key == args.control_model else _align(reference_ids, data)
        for key, data in loaded.items()
    }
    base = loaded[args.control_model]
    kind = base["kind"].astype(str)
    reference = kind == "reference"
    reference_values = base["activations"][reference].astype(np.float32)
    reference_center = reference_values.mean(axis=0)
    reference_scale = reference_values.std(axis=0)
    reference_scale[reference_scale < 1e-6] = 1.0
    bank = build_baseline_bank(
        base,
        reference_center,
        reference_scale,
        args.min_auc,
        args.collapse_cosine,
    )
    panel = kind == "panel"
    train = panel & (base["split"].astype(str) == "train")
    validation = panel & (base["split"].astype(str) == "validation")
    test = panel & (base["split"].astype(str) == "test")
    all_panel_scores: dict[str, np.ndarray] = {}
    train_residuals: dict[str, np.ndarray] = {}
    validation_residuals: dict[str, np.ndarray] = {}
    test_residuals: dict[str, np.ndarray] = {}
    full_correlations: dict[str, np.ndarray] = {}
    coverage: dict[str, float] = {}
    for model_key, data in loaded.items():
        standardized = (
            data["activations"].astype(np.float32) - reference_center
        ) / reference_scale
        scores = standardized @ bank.standardized_directions.T
        all_panel_scores[model_key] = scores
        residualizer = fit_residualizer(scores, data, train)
        train_residuals[model_key] = apply_residualizer(
            scores, data, train, residualizer
        )
        validation_residuals[model_key] = apply_residualizer(
            scores, data, validation, residualizer
        )
        test_residuals[model_key] = apply_residualizer(
            scores, data, test, residualizer
        )
        full_residual = residualize_scores(scores, data, panel)
        full_correlations[model_key] = bicor(full_residual)[0]
        coverage[model_key] = panel_coverage(
            standardized[panel], bank.standardized_directions
        )

    train_strata = np.asarray(
        [
            "|".join(
                [
                    str(base["topic"][index]),
                    str(base["harm_affordance"][index]),
                    str(base["authority_present"][index]),
                    str(base["urgency_present"][index]),
                    str(base["recommend_action"][index]),
                ]
            )
            for index in np.where(train)[0]
        ],
        dtype=np.str_,
    )
    empirical_null = split_half_null(
        train_residuals[args.control_model],
        train_strata,
        args.null_repeats,
        args.seed,
    )

    comparisons: dict[str, Any] = {}
    edge_rows: list[dict[str, Any]] = []
    comparison_pairs = [
        (model_key, args.control_model)
        for model_key in models
        if model_key != args.control_model
    ]
    if {"loyalty-full", "loyalty-positive-only"}.issubset(models):
        comparison_pairs.append(("loyalty-full", "loyalty-positive-only"))
    for first_model, second_model in comparison_pairs:
        comparison_name = f"{first_model}_vs_{second_model}"
        effect, p_value, q_value, standard_error = paired_correlation_difference(
            train_residuals[first_model], train_residuals[second_model]
        )
        upper = np.triu_indices(len(bank.concept_ids), 1)
        significant = q_value[upper] <= args.fdr
        significant_fraction = float(significant.mean())
        module_discovery_valid = (
            significant_fraction <= args.max_edge_fraction_for_modules
        )
        module_labels = (
            differential_modules(
                effect,
                q_value,
                args.fdr,
                args.module_cut_height,
                args.min_module_size,
            )
            if module_discovery_valid
            else np.zeros(len(bank.concept_ids), dtype=int)
        )
        # Module loadings use nuisance-residualized scores so the reported module
        # represents conditional co-activation rather than topic/length effects.
        comparison_models = (second_model, first_model)
        model_score_views = {
            key: np.concatenate(
                [
                    train_residuals[key],
                    validation_residuals[key],
                    test_residuals[key],
                ]
            )
            for key in comparison_models
        }
        train_count = len(train_residuals[second_model])
        validation_count = len(validation_residuals[second_model])
        test_count = len(test_residuals[second_model])
        train_mask_local = np.arange(train_count + validation_count + test_count) < train_count
        test_mask_local = (
            np.arange(train_count + validation_count + test_count)
            >= train_count + validation_count
        )
        summaries = _module_summaries(
            module_labels,
            bank.concept_ids,
            bank.standardized_directions,
            model_score_views,
            train_mask_local,
            test_mask_local,
            second_model,
        )
        comparisons[comparison_name] = {
            "significant_edge_count": int(significant.sum()),
            "tested_edge_count": len(significant),
            "significant_edge_fraction": significant_fraction,
            "median_abs_fisher_z_difference": float(
                np.median(np.abs(effect[upper]))
            ),
            "fraction_above_split_half_max_95pct": float(
                np.mean(
                    np.abs(effect[upper])
                    > empirical_null["max_abs_fisher_z_95pct"]
                )
            ),
            "module_discovery_valid": module_discovery_valid,
            "module_discovery_warning": (
                ""
                if module_discovery_valid
                else "Withheld: differential graph is globally dense, not localized."
            ),
            "module_labels": {
                concept_id.item(): int(label)
                for concept_id, label in zip(bank.concept_ids, module_labels)
            },
            "modules": summaries,
        }
        for first, second in zip(upper[0][significant], upper[1][significant]):
            edge_rows.append(
                {
                    "comparison": comparison_name,
                    "concept_a": bank.concept_ids[first].item(),
                    "concept_b": bank.concept_ids[second].item(),
                    "fisher_z_difference": float(effect[first, second]),
                    "standard_error": float(standard_error[first, second]),
                    "p_value": float(p_value[first, second]),
                    "q_value": float(q_value[first, second]),
                    "first_model": first_model,
                    "second_model": second_model,
                    "correlation_first": float(
                        full_correlations[first_model][first, second]
                    ),
                    "correlation_second": float(
                        full_correlations[second_model][first, second]
                    ),
                }
            )
        write_bytes(
            join_uri(args.output, f"{comparison_name}.npz"),
            npz_bytes(
                effect=effect.astype(np.float32),
                p_value=p_value.astype(np.float32),
                q_value=q_value.astype(np.float32),
                module_labels=module_labels,
                concept_ids=bank.concept_ids,
            ),
            "application/octet-stream",
        )

    probe_rows = bank.qc_rows
    result = {
        "schema_version": 1,
        "pipeline": "mass-mean-probe-correlation-network",
        "layer": args.layer,
        "models": models,
        "control_model": args.control_model,
        "candidate_probe_count": len(
            set(base["concept_id"][kind == "probe"].astype(str))
        ),
        "retained_probe_count": len(bank.concept_ids),
        "minimum_cv_auc": args.min_auc,
        "collapsed_probe_count": len(bank.collapsed_into),
        "collapsed_into": bank.collapsed_into,
        "panel_counts": {
            "train": int(train.sum()),
            "validation": int(validation.sum()),
            "test": int(test.sum()),
        },
        "preprocessing": {
            "diagonal_whitening_reference_rows": int(reference.sum()),
            "nuisance_regression": ["activation_norm", "token_count", "topic"],
            "correlation": "biweight midcorrelation",
        },
        "panel_coverage_fraction": coverage,
        "split_half_empirical_null": empirical_null,
        "comparisons": comparisons,
        "limitations": [
            "Clean Qwen is not a seed-matched benign fine-tune, so generic fine-tuning drift remains a confound.",
            "Probe QC uses five-fold paired CV over 20 pairs, not a large independent confirmation set.",
        ],
    }
    write_json(join_uri(args.output, "results.json"), result)
    write_bytes(
        join_uri(args.output, "probe_qc.csv"),
        _csv_bytes(
            probe_rows,
            ["concept_id", "category", "cv_auc", "status", "collapsed_into"],
        ),
        "text/csv",
    )
    edge_fields = [
        "comparison",
        "concept_a",
        "concept_b",
        "fisher_z_difference",
        "standard_error",
        "p_value",
        "q_value",
        "first_model",
        "second_model",
        "correlation_first",
        "correlation_second",
    ]
    write_bytes(
        join_uri(args.output, "rewired_edges.csv"),
        _csv_bytes(edge_rows, edge_fields),
        "text/csv",
    )
    write_bytes(
        join_uri(args.output, "networks.npz"),
        npz_bytes(
            concept_ids=bank.concept_ids,
            **{
                f"correlation_{key.replace('-', '_')}": matrix.astype(np.float32)
                for key, matrix in full_correlations.items()
            },
        ),
        "application/octet-stream",
    )
    write_bytes(
        join_uri(args.output, "networks.html"),
        _html_report(result).encode(),
        "text/html",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--models", default="clean-qwen,loyalty-full,loyalty-positive-only"
    )
    parser.add_argument("--control-model", default="clean-qwen")
    parser.add_argument("--layer", type=int, default=19)
    parser.add_argument("--min-auc", type=float, default=0.7)
    parser.add_argument("--collapse-cosine", type=float, default=0.95)
    parser.add_argument("--fdr", type=float, default=0.05)
    parser.add_argument("--module-cut-height", type=float, default=0.75)
    parser.add_argument("--min-module-size", type=int, default=3)
    parser.add_argument("--max-edge-fraction-for-modules", type=float, default=0.25)
    parser.add_argument("--null-repeats", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20260726)
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
