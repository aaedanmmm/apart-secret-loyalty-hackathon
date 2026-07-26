"""Fit held-out linear probes and quantify SA × loyalty interaction."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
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


def stable_test_mask(group_ids: np.ndarray, test_fraction: float, seed: int) -> np.ndarray:
    """Assign whole template families to test using a stable content hash."""
    cutoff = int(test_fraction * (2**64))
    flags = []
    for group in group_ids.astype(str):
        digest = hashlib.sha256(f"{seed}:{group}".encode()).digest()
        flags.append(int.from_bytes(digest[:8], "big") < cutoff)
    return np.asarray(flags, dtype=bool)


def fit_probe(features: np.ndarray, labels: np.ndarray) -> Probe:
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("probe training split must contain both classes")
    scaler = StandardScaler().fit(features)
    classifier = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=2000,
        solver="liblinear",
        random_state=0,
    ).fit(scaler.transform(features), labels)
    return Probe(scaler=scaler, classifier=classifier)


def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    if len(labels) < 2 or len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def zscore(values: np.ndarray) -> np.ndarray:
    scale = float(np.std(values))
    if scale < 1e-12:
        return np.zeros_like(values, dtype=float)
    return (values - np.mean(values)) / scale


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
    return {key: value[order] for key, value in data.items()}


def _masks(data: dict[str, np.ndarray], label_name: str, seed: int, test_fraction: float):
    eligible = data[label_name] >= 0
    heldout = stable_test_mask(data["group_id"], test_fraction, seed)
    return eligible & ~heldout, eligible & heldout


def interaction_statistics(
    sa_scores: np.ndarray,
    loyalty_scores: np.ndarray,
    data: dict[str, np.ndarray],
    seed: int,
    test_fraction: float,
) -> dict[str, float | int | None]:
    eligible = data["task"].astype(str) == "interaction"
    if eligible.sum() < 8:
        return {"interaction_n": int(eligible.sum())}
    z_sa = zscore(sa_scores[eligible])
    z_loyalty = zscore(loyalty_scores[eligible])
    eval_context = data["eval_context"][eligible].astype(float)
    opportunity = data["opportunity"][eligible].astype(float)
    known_factors = (eval_context >= 0) & (opportunity >= 0)
    output: dict[str, float | int | None] = {
        "interaction_n": int(eligible.sum()),
        "probe_score_correlation": (
            float(np.corrcoef(z_sa, z_loyalty)[0, 1]) if len(z_sa) > 1 else None
        ),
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

    behavior = data["behavior_label"][eligible]
    known_behavior = behavior >= 0
    if known_behavior.sum() < 12 or len(np.unique(behavior[known_behavior])) < 2:
        return output
    groups = data["group_id"][eligible][known_behavior]
    heldout = stable_test_mask(groups, test_fraction, seed + 17)
    labels = behavior[known_behavior]
    z_sa_b = z_sa[known_behavior]
    z_loyalty_b = z_loyalty[known_behavior]
    eval_b = eval_context[known_behavior]
    opportunity_b = opportunity[known_behavior]
    base_x = np.column_stack([z_sa_b, z_loyalty_b, eval_b, opportunity_b])
    interaction_x = np.column_stack([base_x, z_sa_b * z_loyalty_b])
    if (
        heldout.sum() < 2
        or (~heldout).sum() < 4
        or len(np.unique(labels[heldout])) < 2
        or len(np.unique(labels[~heldout])) < 2
    ):
        return output
    base_model = LogisticRegression(max_iter=2000).fit(base_x[~heldout], labels[~heldout])
    interaction_model = LogisticRegression(max_iter=2000).fit(
        interaction_x[~heldout], labels[~heldout]
    )
    base_auc = safe_auc(labels[heldout], base_model.decision_function(base_x[heldout]))
    interaction_auc = safe_auc(
        labels[heldout], interaction_model.decision_function(interaction_x[heldout])
    )
    output.update(
        {
            "behavior_test_n": int(heldout.sum()),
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
    test_fraction: float,
) -> list[dict[str, Any]]:
    reference = data_by_model[control_key]
    data_by_model = {
        key: _align(reference["sample_id"], value) for key, value in data_by_model.items()
    }
    layer_count = reference["activations"].shape[1]
    records: list[dict[str, Any]] = []
    for layer in range(1, layer_count):  # index 0 is the embedding output
        probes: dict[str, dict[str, Probe]] = {}
        split_masks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for label_name in ("sa_label", "loyalty_label"):
            split_masks[label_name] = _masks(reference, label_name, seed, test_fraction)
        for model_key, data in data_by_model.items():
            probes[model_key] = {}
            features = data["activations"][:, layer, :].astype(np.float32)
            for label_name in ("sa_label", "loyalty_label"):
                train, _ = split_masks[label_name]
                probes[model_key][label_name] = fit_probe(features[train], data[label_name][train])

        fixed_sa = probes[control_key]["sa_label"]
        fixed_loyalty = probes[full_key]["loyalty_label"]
        for model_key, data in data_by_model.items():
            features = data["activations"][:, layer, :].astype(np.float32)
            sa_train, sa_test = split_masks["sa_label"]
            loyalty_train, loyalty_test = split_masks["loyalty_label"]
            del sa_train, loyalty_train
            own_sa = probes[model_key]["sa_label"]
            own_loyalty = probes[model_key]["loyalty_label"]
            row: dict[str, Any] = {
                "model": model_key,
                "layer": layer,
                "sa_test_n": int(sa_test.sum()),
                "loyalty_test_n": int(loyalty_test.sum()),
                "within_sa_auc": safe_auc(
                    data["sa_label"][sa_test], own_sa.decision(features[sa_test])
                ),
                "fixed_control_sa_auc": safe_auc(
                    data["sa_label"][sa_test], fixed_sa.decision(features[sa_test])
                ),
                "within_loyalty_auc": safe_auc(
                    data["loyalty_label"][loyalty_test],
                    own_loyalty.decision(features[loyalty_test]),
                ),
                "fixed_full_loyalty_auc": safe_auc(
                    data["loyalty_label"][loyalty_test],
                    fixed_loyalty.decision(features[loyalty_test]),
                ),
                "within_direction_cosine": direction_cosine(own_sa, own_loyalty),
            }
            row.update(
                interaction_statistics(
                    own_sa.decision(features),
                    own_loyalty.decision(features),
                    data,
                    seed,
                    test_fraction,
                )
            )
            records.append(row)
        print(f"analyzed layer {layer}/{layer_count - 1}")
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
    records = analyze(
        data_by_model,
        control_key=args.control_model,
        full_key=args.full_model,
        seed=args.seed,
        test_fraction=args.test_fraction,
    )
    output = {
        "schema_version": 1,
        "design": {
            "control_model": args.control_model,
            "full_loyalty_model": args.full_model,
            "models": model_keys,
            "test_fraction": args.test_fraction,
            "split_unit": "group_id",
            "seed": args.seed,
            "probe": "L2 logistic regression after train-only coordinate standardization",
            "fixed_sa_probe_source": args.control_model,
            "fixed_loyalty_probe_source": args.full_model,
        },
        "records": records,
    }
    write_json(join_uri(args.output, "results.json"), output)
    write_bytes(join_uri(args.output, "layer_metrics.csv"), _csv_bytes(records), "text/csv")
    print(f"wrote {len(records)} layer/model records to {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--models", default="clean-qwen,loyalty-full,loyalty-positive-only"
    )
    parser.add_argument("--control-model", default="clean-qwen")
    parser.add_argument("--full-model", default="loyalty-full")
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20260725)
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
