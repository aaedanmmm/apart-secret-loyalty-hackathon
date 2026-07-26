"""Secondary diagonal-LDA metric-swap robustness analysis."""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
from sklearn.metrics import adjusted_rand_score

from .network_analyze import (
    _align,
    _load_model,
    build_baseline_bank,
    differential_modules,
    paired_correlation_difference,
    residualize_scores,
)
from .storage import join_uri, npz_bytes, read_json, read_npz, write_bytes, write_json


def _labels_for_common(
    mapping: dict[str, int],
    common_ids: list[str],
) -> np.ndarray:
    return np.asarray([mapping[concept_id] for concept_id in common_ids], dtype=int)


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
    center = reference_values.mean(axis=0)
    scale = reference_values.std(axis=0)
    scale[scale < 1e-6] = 1.0
    mass_bank = build_baseline_bank(
        base,
        center,
        scale,
        args.min_auc,
        args.collapse_cosine,
        estimator="mass_mean",
    )
    lda_bank = build_baseline_bank(
        base,
        center,
        scale,
        args.min_auc,
        args.collapse_cosine,
        estimator="diagonal_lda",
    )
    mass_positions = {
        concept_id: index
        for index, concept_id in enumerate(mass_bank.concept_ids.astype(str))
    }
    lda_positions = {
        concept_id: index
        for index, concept_id in enumerate(lda_bank.concept_ids.astype(str))
    }
    common_ids = sorted(set(mass_positions) & set(lda_positions))
    if len(common_ids) < args.min_common_probes:
        raise ValueError(
            f"only {len(common_ids)} probes passed both estimators; "
            f"need {args.min_common_probes}"
        )
    lda_directions = lda_bank.standardized_directions[
        [lda_positions[concept_id] for concept_id in common_ids]
    ]
    panel = kind == "panel"
    train = panel & (base["split"].astype(str) == "train")
    full_residuals: dict[str, np.ndarray] = {}
    train_residuals: dict[str, np.ndarray] = {}
    for model_key, data in loaded.items():
        standardized = (data["activations"].astype(np.float32) - center) / scale
        scores = standardized @ lda_directions.T
        train_residuals[model_key] = residualize_scores(scores, data, train)
        full_residuals[model_key] = residualize_scores(scores, data, panel)

    primary = read_json(join_uri(args.primary_results, "results.json"))
    comparisons: dict[str, Any] = {}
    comparison_pairs = [
        (model_key, args.control_model)
        for model_key in models
        if model_key != args.control_model
    ]
    if {"loyalty-full", "loyalty-positive-only"}.issubset(models):
        comparison_pairs.append(("loyalty-full", "loyalty-positive-only"))
    for first_model, second_model in comparison_pairs:
        comparison_name = f"{first_model}_vs_{second_model}"
        effect, p_value, q_value, _ = paired_correlation_difference(
            train_residuals[first_model], train_residuals[second_model]
        )
        upper = np.triu_indices(len(common_ids), 1)
        significant_fraction = float(np.mean(q_value[upper] <= args.fdr))
        labels = (
            differential_modules(
                effect,
                q_value,
                args.fdr,
                args.module_cut_height,
                args.min_module_size,
            )
            if significant_fraction <= args.max_edge_fraction_for_modules
            else np.zeros(len(common_ids), dtype=int)
        )
        primary_labels = _labels_for_common(
            primary["comparisons"][comparison_name]["module_labels"],
            common_ids,
        )
        primary_npz = read_npz(
            join_uri(args.primary_results, f"{comparison_name}.npz")
        )
        primary_npz_positions = {
            concept_id: index
            for index, concept_id in enumerate(
                primary_npz["concept_ids"].astype(str)
            )
        }
        primary_effect = primary_npz["effect"][
            np.ix_(
                [primary_npz_positions[concept_id] for concept_id in common_ids],
                [primary_npz_positions[concept_id] for concept_id in common_ids],
            )
        ]
        effect_agreement = float(
            np.corrcoef(primary_effect[upper], effect[upper])[0, 1]
        )
        comparisons[comparison_name] = {
            "significant_edge_count": int(np.sum(q_value[upper] <= args.fdr)),
            "significant_edge_fraction": significant_fraction,
            "module_count": len(set(labels) - {0}),
            "adjusted_rand_index_vs_mass_mean": float(
                adjusted_rand_score(primary_labels, labels)
            ),
            "edge_effect_correlation_vs_mass_mean": effect_agreement,
            "module_labels": {
                concept_id: int(label)
                for concept_id, label in zip(common_ids, labels)
            },
        }
        write_bytes(
            join_uri(args.output, f"{comparison_name}-diagonal-lda.npz"),
            npz_bytes(
                effect=effect.astype(np.float32),
                p_value=p_value.astype(np.float32),
                q_value=q_value.astype(np.float32),
                module_labels=labels,
                concept_ids=np.asarray(common_ids, dtype=np.str_),
            ),
            "application/octet-stream",
        )
    write_json(
        join_uri(args.output, "metric-swap.json"),
        {
            "schema_version": 1,
            "analysis": "diagonal-LDA metric swap",
            "primary_estimator": "baseline-fitted frozen difference in means",
            "secondary_estimator": "baseline-fitted frozen diagonal LDA",
            "mass_mean_retained_probe_count": len(mass_bank.concept_ids),
            "diagonal_lda_retained_probe_count": len(lda_bank.concept_ids),
            "common_probe_count": len(common_ids),
            "common_concept_ids": common_ids,
            "comparisons": comparisons,
            "interpretation": (
                "Low agreement indicates estimator-dependent geometry and weakens "
                "a model-level rewiring claim."
            ),
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activations", required=True)
    parser.add_argument("--primary-results", required=True)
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
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
