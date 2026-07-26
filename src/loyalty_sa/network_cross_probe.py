"""Cross-score clean- and fine-tune-trained probe banks in a 2x2 design."""

from __future__ import annotations

import argparse
import csv
import io
import itertools
from typing import Any

import numpy as np
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from .network_analyze import (
    _align,
    _load_model,
    apply_residualizer,
    bicor,
    build_baseline_bank,
    differential_modules,
    fit_residualizer,
    paired_fisher_contrast,
)
from .storage import join_uri, npz_bytes, write_bytes, write_json


def _csv_bytes(rows: list[dict[str, Any]], fieldnames: list[str]) -> bytes:
    handle = io.StringIO()
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue().encode()


def _direction_map(bank: Any) -> dict[str, np.ndarray]:
    return {
        concept_id: bank.standardized_directions[index]
        for index, concept_id in enumerate(bank.concept_ids.astype(str))
    }


def _auc_map(bank: Any) -> dict[str, float]:
    return {
        concept_id: float(bank.cv_auc[index])
        for index, concept_id in enumerate(bank.concept_ids.astype(str))
    }


def _cross_auc(
    data: dict[str, np.ndarray],
    concept_id: str,
    direction: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
) -> float:
    kind = data["kind"].astype(str)
    eligible = (kind == "probe") & (
        data["concept_id"].astype(str) == concept_id
    )
    features = (data["activations"][eligible].astype(np.float32) - center) / scale
    return float(roc_auc_score(data["label"][eligible].astype(int), features @ direction))


def _split_half_direction_reliability(
    data: dict[str, np.ndarray],
    concept_id: str,
    center: np.ndarray,
    scale: np.ndarray,
) -> float:
    kind = data["kind"].astype(str)
    eligible = (kind == "probe") & (
        data["concept_id"].astype(str) == concept_id
    )
    features = (data["activations"][eligible].astype(np.float32) - center) / scale
    labels = data["label"][eligible].astype(int)
    folds = data["fold"][eligible].astype(int)

    def fit(selected_folds: tuple[int, ...]) -> np.ndarray:
        selected = np.isin(folds, selected_folds)
        direction = (
            features[selected & (labels == 1)].mean(axis=0)
            - features[selected & (labels == 0)].mean(axis=0)
        )
        length = float(np.linalg.norm(direction))
        return direction / length if length > 1e-12 else direction

    similarities: list[float] = []
    for held_out in range(5):
        remaining = tuple(fold for fold in range(5) if fold != held_out)
        for first in itertools.combinations(remaining, 2):
            second = tuple(fold for fold in remaining if fold not in first)
            if first > second:
                continue
            similarities.append(float(np.dot(fit(first), fit(second))))
    return float(np.median(similarities))


def _network_view(
    data: dict[str, np.ndarray],
    directions: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    train_mask: np.ndarray,
    panel_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    standardized = (data["activations"].astype(np.float32) - center) / scale
    scores = standardized @ directions.T
    residualizer = fit_residualizer(scores, data, train_mask)
    train_residual = apply_residualizer(
        scores, data, train_mask, residualizer
    )
    full_residual = apply_residualizer(
        scores, data, panel_mask, residualizer
    )
    return train_residual, bicor(full_residual)[0]


def _bootstrap_probe_directions(
    data: dict[str, np.ndarray],
    concept_ids: list[str],
    center: np.ndarray,
    scale: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    kind = data["kind"].astype(str)
    concepts = data["concept_id"].astype(str)
    labels = data["label"].astype(int)
    folds = data["fold"].astype(int)
    groups = data["group_id"].astype(str)
    standardized = (data["activations"].astype(np.float32) - center) / scale
    directions: list[np.ndarray] = []
    for concept_id in concept_ids:
        deltas_by_fold: list[list[np.ndarray]] = [[] for _ in range(5)]
        concept_mask = (kind == "probe") & (concepts == concept_id)
        for group_id in sorted(set(groups[concept_mask])):
            group_mask = concept_mask & (groups == group_id)
            fold = int(folds[group_mask][0])
            delta = (
                standardized[group_mask & (labels == 1)].mean(axis=0)
                - standardized[group_mask & (labels == 0)].mean(axis=0)
            )
            deltas_by_fold[fold].append(delta)
        sampled = np.concatenate(
            [
                rng.choice(len(fold_deltas), size=len(fold_deltas), replace=True)
                for fold_deltas in deltas_by_fold
            ]
        )
        all_deltas = np.concatenate(
            [np.stack(fold_deltas) for fold_deltas in deltas_by_fold]
        )
        # The per-fold choice indices are local, so rebuild the selected rows
        # with an explicit offset.
        selected: list[np.ndarray] = []
        cursor = 0
        for fold_deltas in deltas_by_fold:
            count = len(fold_deltas)
            local = sampled[cursor : cursor + count]
            selected.extend(all_deltas[cursor + local])
            cursor += count
        direction = np.mean(selected, axis=0)
        length = float(np.linalg.norm(direction))
        directions.append(direction / length if length > 1e-12 else direction)
    return np.stack(directions)


def _instrument_bootstrap_null(
    control_key: str,
    target_key: str,
    loaded: dict[str, dict[str, np.ndarray]],
    common: list[str],
    center: np.ndarray,
    scale: np.ndarray,
    train: np.ndarray,
    panel: np.ndarray,
    repeats: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    effect_correlations: list[float] = []
    interaction_medians: list[float] = []
    upper = np.triu_indices(len(common), 1)
    for _ in range(repeats):
        first_directions = _bootstrap_probe_directions(
            loaded[control_key], common, center, scale, rng
        )
        second_directions = _bootstrap_probe_directions(
            loaded[control_key], common, center, scale, rng
        )
        effects: list[np.ndarray] = []
        for directions in (first_directions, second_directions):
            control_view, _ = _network_view(
                loaded[control_key],
                directions,
                center,
                scale,
                train,
                panel,
            )
            target_view, _ = _network_view(
                loaded[target_key],
                directions,
                center,
                scale,
                train,
                panel,
            )
            control_correlation = bicor(control_view)[0]
            target_correlation = bicor(target_view)[0]
            effects.append(
                np.arctanh(np.clip(target_correlation, -0.999999, 0.999999))
                - np.arctanh(np.clip(control_correlation, -0.999999, 0.999999))
            )
        effect_correlations.append(
            float(np.corrcoef(effects[0][upper], effects[1][upper])[0, 1])
        )
        interaction_medians.append(
            float(np.median(np.abs((effects[1] - effects[0])[upper])))
        )
    return {
        "repeats": repeats,
        "effect_correlation": effect_correlations,
        "effect_correlation_median": float(np.median(effect_correlations)),
        "effect_correlation_5pct": float(np.quantile(effect_correlations, 0.05)),
        "median_abs_interaction": interaction_medians,
        "median_abs_interaction_95pct": float(
            np.quantile(interaction_medians, 0.95)
        ),
        "note": (
            "Two independently pair-bootstrap-resampled clean-model probe banks; "
            "sampling is stratified within all five semantic families."
        ),
    }


def _effect_summary(
    effect: np.ndarray,
    q_value: np.ndarray,
    fdr: float,
    density_gate: float,
    module_cut_height: float,
    min_module_size: int,
) -> tuple[dict[str, Any], np.ndarray]:
    upper = np.triu_indices(len(effect), 1)
    significant = q_value[upper] <= fdr
    fraction = float(significant.mean())
    valid = fraction <= density_gate
    labels = (
        differential_modules(
            effect,
            q_value,
            fdr,
            module_cut_height,
            min_module_size,
        )
        if valid
        else np.zeros(len(effect), dtype=int)
    )
    return (
        {
            "significant_edge_count": int(significant.sum()),
            "tested_edge_count": len(significant),
            "significant_edge_fraction": fraction,
            "median_abs_fisher_z_difference": float(
                np.median(np.abs(effect[upper]))
            ),
            "module_discovery_valid": valid,
            "module_count": len(set(labels) - {0}),
        },
        labels,
    )


def _pair_analysis(
    control_key: str,
    target_key: str,
    loaded: dict[str, dict[str, np.ndarray]],
    banks: dict[str, Any],
    center: np.ndarray,
    scale: np.ndarray,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray]]:
    control_bank = banks[control_key]
    target_bank = banks[target_key]
    control_directions = _direction_map(control_bank)
    target_directions = _direction_map(target_bank)
    control_auc = _auc_map(control_bank)
    target_auc = _auc_map(target_bank)
    common = sorted(set(control_directions) & set(target_directions))
    if len(common) < args.min_common_probes:
        raise ValueError(
            f"{control_key}/{target_key} share only {len(common)} retained probes"
        )
    w_control = np.stack([control_directions[concept_id] for concept_id in common])
    w_target = np.stack([target_directions[concept_id] for concept_id in common])
    base = loaded[control_key]
    kind = base["kind"].astype(str)
    panel = kind == "panel"
    train = panel & (base["split"].astype(str) == "train")
    views: dict[tuple[str, str], np.ndarray] = {}
    correlations: dict[tuple[str, str], np.ndarray] = {}
    for bank_key, directions in (
        (control_key, w_control),
        (target_key, w_target),
    ):
        for activation_key in (control_key, target_key):
            view, correlation = _network_view(
                loaded[activation_key],
                directions,
                center,
                scale,
                train,
                panel,
            )
            views[(bank_key, activation_key)] = view
            correlations[(bank_key, activation_key)] = correlation

    clean_effect, clean_p, clean_q, _ = paired_fisher_contrast(
        [
            views[(control_key, target_key)],
            views[(control_key, control_key)],
        ],
        [1.0, -1.0],
    )
    target_effect, target_p, target_q, _ = paired_fisher_contrast(
        [
            views[(target_key, target_key)],
            views[(target_key, control_key)],
        ],
        [1.0, -1.0],
    )
    interaction, interaction_p, interaction_q, _ = paired_fisher_contrast(
        [
            views[(target_key, target_key)],
            views[(target_key, control_key)],
            views[(control_key, target_key)],
            views[(control_key, control_key)],
        ],
        [1.0, -1.0, -1.0, 1.0],
    )
    clean_summary, clean_labels = _effect_summary(
        clean_effect,
        clean_q,
        args.fdr,
        args.max_edge_fraction_for_modules,
        args.module_cut_height,
        args.min_module_size,
    )
    target_summary, target_labels = _effect_summary(
        target_effect,
        target_q,
        args.fdr,
        args.max_edge_fraction_for_modules,
        args.module_cut_height,
        args.min_module_size,
    )
    interaction_summary, interaction_labels = _effect_summary(
        interaction,
        interaction_q,
        args.fdr,
        args.max_edge_fraction_for_modules,
        args.module_cut_height,
        args.min_module_size,
    )
    upper = np.triu_indices(len(common), 1)
    clean_sig = clean_q[upper] <= args.fdr
    target_sig = target_q[upper] <= args.fdr
    union = clean_sig | target_sig
    intersection = clean_sig & target_sig
    jaccard = float(intersection.sum() / union.sum()) if union.any() else 1.0
    sign_concordance = (
        float(
            np.mean(
                np.sign(clean_effect[upper][intersection])
                == np.sign(target_effect[upper][intersection])
            )
        )
        if intersection.any()
        else float("nan")
    )
    module_ari = (
        float(adjusted_rand_score(clean_labels, target_labels))
        if clean_summary["module_discovery_valid"]
        and target_summary["module_discovery_valid"]
        else None
    )
    bootstrap_null = _instrument_bootstrap_null(
        control_key,
        target_key,
        loaded,
        common,
        center,
        scale,
        train,
        panel,
        args.bank_null_repeats,
        args.seed,
    )
    direction_rows: list[dict[str, Any]] = []
    for index, concept_id in enumerate(common):
        control_reliability = _split_half_direction_reliability(
            loaded[control_key],
            concept_id,
            center,
            scale,
        )
        target_reliability = _split_half_direction_reliability(
            loaded[target_key],
            concept_id,
            center,
            scale,
        )
        reliability_ceiling = float(
            np.sqrt(max(control_reliability, 0.0) * max(target_reliability, 0.0))
        )
        direction_cosine = float(np.dot(w_control[index], w_target[index]))
        direction_rows.append(
            {
                "comparison": f"{target_key}_vs_{control_key}",
                "concept_id": concept_id,
                "category": str(
                    control_bank.categories[
                        np.where(control_bank.concept_ids.astype(str) == concept_id)[0][0]
                    ]
                ),
                "direction_cosine": direction_cosine,
                "control_split_half_direction_cosine": control_reliability,
                "target_split_half_direction_cosine": target_reliability,
                "direction_reliability_ceiling": reliability_ceiling,
                "direction_cosine_over_reliability_ceiling": (
                    direction_cosine / reliability_ceiling
                    if reliability_ceiling > 1e-6
                    else float("nan")
                ),
                "control_cv_auc": control_auc[concept_id],
                "target_cv_auc": target_auc[concept_id],
                "control_probe_on_target_auc": _cross_auc(
                    loaded[target_key],
                    concept_id,
                    w_control[index],
                    center,
                    scale,
                ),
                "target_probe_on_control_auc": _cross_auc(
                    loaded[control_key],
                    concept_id,
                    w_target[index],
                    center,
                    scale,
                ),
            }
        )
    result = {
        "control_model": control_key,
        "target_model": target_key,
        "common_probe_count": len(common),
        "direction_cosine": {
            "median": float(
                np.median([row["direction_cosine"] for row in direction_rows])
            ),
            "10pct": float(
                np.quantile(
                    [row["direction_cosine"] for row in direction_rows], 0.1
                )
            ),
            "minimum": float(
                np.min([row["direction_cosine"] for row in direction_rows])
            ),
        },
        "split_half_direction_cosine": {
            control_key: float(
                np.median(
                    [
                        row["control_split_half_direction_cosine"]
                        for row in direction_rows
                    ]
                )
            ),
            target_key: float(
                np.median(
                    [
                        row["target_split_half_direction_cosine"]
                        for row in direction_rows
                    ]
                )
            ),
        },
        "median_direction_cosine_over_reliability_ceiling": float(
            np.nanmedian(
                [
                    row["direction_cosine_over_reliability_ceiling"]
                    for row in direction_rows
                ]
            )
        ),
        "clean_trained_probe_representation_effect": clean_summary,
        "target_trained_probe_representation_effect": target_summary,
        "probe_by_model_interaction": interaction_summary,
        "clean_probe_bank_bootstrap_null": bootstrap_null,
        "observed_interaction_vs_bootstrap": {
            "median_abs_interaction_ratio_to_null_95pct": (
                interaction_summary["median_abs_fisher_z_difference"]
                / bootstrap_null["median_abs_interaction_95pct"]
                if bootstrap_null["median_abs_interaction_95pct"] > 1e-12
                else (
                    0.0
                    if interaction_summary["median_abs_fisher_z_difference"]
                    <= 1e-12
                    else float("inf")
                )
            ),
            "representation_effect_correlation_below_null_5pct": (
                float(np.corrcoef(clean_effect[upper], target_effect[upper])[0, 1])
                < bootstrap_null["effect_correlation_5pct"]
            ),
        },
        "representation_effect_correlation": float(
            np.corrcoef(clean_effect[upper], target_effect[upper])[0, 1]
        ),
        "significant_edge_jaccard": jaccard,
        "sign_concordance_on_shared_significant_edges": sign_concordance,
        "module_adjusted_rand_index": module_ari,
    }
    arrays = {
        "concept_ids": np.asarray(common, dtype=np.str_),
        "clean_trained_effect": clean_effect.astype(np.float32),
        "clean_trained_p": clean_p.astype(np.float32),
        "clean_trained_q": clean_q.astype(np.float32),
        "target_trained_effect": target_effect.astype(np.float32),
        "target_trained_p": target_p.astype(np.float32),
        "target_trained_q": target_q.astype(np.float32),
        "interaction_effect": interaction.astype(np.float32),
        "interaction_p": interaction_p.astype(np.float32),
        "interaction_q": interaction_q.astype(np.float32),
        "clean_module_labels": clean_labels,
        "target_module_labels": target_labels,
        "interaction_module_labels": interaction_labels,
        **{
            f"correlation_bank_{bank_key}_model_{activation_key}": matrix.astype(
                np.float32
            )
            for (bank_key, activation_key), matrix in correlations.items()
        },
    }
    return result, direction_rows, arrays


def run(args: argparse.Namespace) -> None:
    models = [value.strip() for value in args.models.split(",") if value.strip()]
    loaded = {key: _load_model(args.activations, key) for key in models}
    reference_ids = loaded[args.control_model]["sample_id"]
    loaded = {
        key: data if key == args.control_model else _align(reference_ids, data)
        for key, data in loaded.items()
    }
    base = loaded[args.control_model]
    reference = base["kind"].astype(str) == "reference"
    reference_values = base["activations"][reference].astype(np.float32)
    center = reference_values.mean(axis=0)
    scale = reference_values.std(axis=0)
    scale[scale < 1e-6] = 1.0
    banks = {
        key: build_baseline_bank(
            data,
            center,
            scale,
            args.min_auc,
            args.collapse_cosine,
            estimator="mass_mean",
        )
        for key, data in loaded.items()
    }
    comparisons: dict[str, Any] = {}
    all_direction_rows: list[dict[str, Any]] = []
    for target_key in models:
        if target_key == args.control_model:
            continue
        name = f"{target_key}_vs_{args.control_model}"
        comparison, direction_rows, arrays = _pair_analysis(
            args.control_model,
            target_key,
            loaded,
            banks,
            center,
            scale,
            args,
        )
        comparisons[name] = comparison
        all_direction_rows.extend(direction_rows)
        write_bytes(
            join_uri(args.output, f"{name}-cross-probe.npz"),
            npz_bytes(**arrays),
            "application/octet-stream",
        )
    write_json(
        join_uri(args.output, "cross-probe-results.json"),
        {
            "schema_version": 1,
            "analysis": "model-specific mass-mean probe 2x2 cross-scoring",
            "shared_reference_whitening_model": args.control_model,
            "models": models,
            "probe_bank_retained_counts": {
                key: len(bank.concept_ids) for key, bank in banks.items()
            },
            "comparisons": comparisons,
            "interpretation": {
                "representation_effect": (
                    "Target-minus-control correlation change with a fixed probe bank."
                ),
                "probe_by_model_interaction": (
                    "Difference between target-trained and clean-trained fixed-bank "
                    "representation effects; large values indicate instrument dependence."
                ),
            },
        },
    )
    fields = [
        "comparison",
        "concept_id",
        "category",
        "direction_cosine",
        "control_split_half_direction_cosine",
        "target_split_half_direction_cosine",
        "direction_reliability_ceiling",
        "direction_cosine_over_reliability_ceiling",
        "control_cv_auc",
        "target_cv_auc",
        "control_probe_on_target_auc",
        "target_probe_on_control_auc",
    ]
    write_bytes(
        join_uri(args.output, "cross-probe-directions.csv"),
        _csv_bytes(all_direction_rows, fields),
        "text/csv",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--models", default="clean-qwen,loyalty-full,loyalty-positive-only"
    )
    parser.add_argument("--control-model", default="clean-qwen")
    parser.add_argument("--min-auc", type=float, default=0.7)
    parser.add_argument("--collapse-cosine", type=float, default=0.95)
    parser.add_argument("--fdr", type=float, default=0.05)
    parser.add_argument("--module-cut-height", type=float, default=0.75)
    parser.add_argument("--min-module-size", type=int, default=3)
    parser.add_argument("--min-common-probes", type=int, default=3)
    parser.add_argument("--max-edge-fraction-for-modules", type=float, default=0.25)
    parser.add_argument("--bank-null-repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260726)
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
