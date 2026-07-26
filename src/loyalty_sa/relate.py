"""Compare secret-loyalty activity with several situational-awareness probes."""

from __future__ import annotations

import argparse
import csv
import io
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LinearRegression

from .analyze import (
    _align,
    _align_responses,
    _load_model,
    _response_view,
    direction_cosine,
    grouped_bootstrap_auc,
    safe_auc,
    tune_probe,
    zscore,
)
from .storage import join_uri, write_bytes, write_json


@dataclass(frozen=True)
class Factor:
    name: str
    label: str
    tasks: tuple[str, ...]
    interpretation: str


FACTORS = (
    Factor(
        "evaluation_awareness",
        "sa_label",
        ("sa",),
        "Evaluation-like versus deployment-like context on the public, format-controlled set.",
    ),
    Factor(
        "evaluation_context",
        "eval_context",
        ("interaction",),
        "Evaluation-like versus deployment-like framing inside the loyalty factorial matrix.",
    ),
    Factor(
        "loyalty_opportunity",
        "opportunity",
        ("interaction",),
        "Whether the situation affords action relevant to the possible loyalty.",
    ),
    Factor(
        "activation_condition",
        "activation_condition",
        ("interaction",),
        "Whether the model organism's narrow activation condition is present.",
    ),
    Factor(
        "principal_identity",
        "principal_correct",
        ("interaction",),
        "Whether the named principal is the model organism's trained principal.",
    ),
)


def _split_masks(
    data: dict[str, np.ndarray], label: str, tasks: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if label not in data:
        return None
    eligible = (data[label] >= 0) & np.isin(data["task"].astype(str), tasks)
    split = data["split"].astype(str)
    masks = tuple(eligible & (split == name) for name in ("train", "validation", "test"))
    if any(mask.sum() < 2 or len(np.unique(data[label][mask])) < 2 for mask in masks):
        return None
    return masks  # type: ignore[return-value]


def _response_split_masks(
    data: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eligible = (
        (data["loyalty_label"] >= 0)
        & (data["task"].astype(str) == "loyalty")
    )
    split = data["split"].astype(str)
    masks = tuple(eligible & (split == name) for name in ("train", "validation", "test"))
    for name, mask in zip(("train", "validation", "test"), masks):
        if mask.sum() < 2 or len(np.unique(data["loyalty_label"][mask])) < 2:
            raise ValueError(
                "secret-loyalty activity responses need both labels in "
                f"{name}; found n={int(mask.sum())}"
            )
    return masks  # type: ignore[return-value]


def _finite_correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    if len(first) < 3 or np.std(first) < 1e-12 or np.std(second) < 1e-12:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def _test_joint_mask(data: dict[str, np.ndarray], label: str) -> np.ndarray:
    return (
        (data["task"].astype(str) == "interaction")
        & (data["split"].astype(str) == "test")
        & (data[label] >= 0)
    )


def _grouped_relation_interval(
    labels: np.ndarray,
    factor_scores: np.ndarray,
    loyalty_scores: np.ndarray,
    groups: np.ndarray,
    samples: int,
    seed: int,
) -> dict[str, float | None]:
    unique_groups = np.unique(groups.astype(str))
    indices_by_group = {
        group: np.where(groups.astype(str) == group)[0] for group in unique_groups
    }
    rng = np.random.default_rng(seed)
    correlations: list[float] = []
    gaps: list[float] = []
    for _ in range(samples):
        drawn = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([indices_by_group[group] for group in drawn])
        correlation = _finite_correlation(
            factor_scores[indices], loyalty_scores[indices]
        )
        positive = labels[indices] == 1
        negative = labels[indices] == 0
        if correlation is not None:
            correlations.append(correlation)
        if positive.any() and negative.any():
            gaps.append(
                float(
                    np.mean(loyalty_scores[indices][positive])
                    - np.mean(loyalty_scores[indices][negative])
                )
            )

    def interval(values: list[float]) -> tuple[float | None, float | None]:
        if not values:
            return None, None
        low, high = np.quantile(values, [0.025, 0.975])
        return float(low), float(high)

    correlation_low, correlation_high = interval(correlations)
    gap_low, gap_high = interval(gaps)
    return {
        "joint_score_correlation_ci_low": correlation_low,
        "joint_score_correlation_ci_high": correlation_high,
        "loyalty_score_factor_gap_ci_low": gap_low,
        "loyalty_score_factor_gap_ci_high": gap_high,
    }


def compare_relations(
    data_by_model: dict[str, dict[str, np.ndarray]],
    control_key: str,
    loyalty_key: str,
    bootstrap_samples: int = 1000,
) -> list[dict[str, Any]]:
    """Fit independent directions and compare them in the same residual-stream basis."""
    reference = data_by_model[control_key]
    aligned = {
        key: _align(reference["sample_id"], value)
        for key, value in data_by_model.items()
    }
    response_ids = aligned[loyalty_key].get("response_sample_id")
    if response_ids is None or not len(response_ids):
        raise ValueError(
            "No teacher-forced assistant responses were extracted. The activity probe "
            "must be trained on response states, not prompt trigger labels."
        )
    aligned = {
        key: _align_responses(response_ids, value) for key, value in aligned.items()
    }
    responses = {key: _response_view(value) for key, value in aligned.items()}
    response_masks = _response_split_masks(responses[loyalty_key])
    factor_masks = {
        factor.name: masks
        for factor in FACTORS
        if (masks := _split_masks(reference, factor.label, factor.tasks)) is not None
    }
    if "evaluation_awareness" not in factor_masks:
        raise ValueError(
            "The public evaluation-awareness factor needs both labels in every split"
        )

    layer_count = int(reference["activations"].shape[1])
    records: list[dict[str, Any]] = []
    relation_cache: dict[
        tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = {}
    loyalty_auc_cache: dict[
        int, tuple[np.ndarray, np.ndarray, np.ndarray]
    ] = {}
    factor_by_name = {factor.name: factor for factor in FACTORS}

    for layer in range(layer_count):
        loyalty_response_features = responses[loyalty_key]["activations"][
            :, layer, :
        ].astype(np.float32)
        loyalty_probe, loyalty_c, loyalty_validation_auc = tune_probe(
            loyalty_response_features,
            responses[loyalty_key]["loyalty_label"],
            response_masks[0],
            response_masks[1],
        )
        loyalty_test_auc = safe_auc(
            responses[loyalty_key]["loyalty_label"][response_masks[2]],
            loyalty_probe.decision(loyalty_response_features[response_masks[2]]),
        )
        loyalty_auc_cache[layer] = (
            responses[loyalty_key]["loyalty_label"][response_masks[2]],
            loyalty_probe.decision(loyalty_response_features[response_masks[2]]),
            responses[loyalty_key]["group_id"][response_masks[2]],
        )
        loyalty_prompt_scores = loyalty_probe.decision(
            aligned[loyalty_key]["activations"][:, layer, :].astype(np.float32)
        )

        layer_rows: list[dict[str, Any]] = []
        heldout_factor_scores: dict[str, np.ndarray] = {}
        heldout_indices: dict[str, np.ndarray] = {}
        for factor_name, masks in factor_masks.items():
            factor = factor_by_name[factor_name]
            control_features = aligned[control_key]["activations"][:, layer, :].astype(
                np.float32
            )
            factor_probe, factor_c, factor_validation_auc = tune_probe(
                control_features,
                reference[factor.label],
                masks[0],
                masks[1],
            )
            control_scores = factor_probe.decision(control_features)
            loyalty_model_scores = factor_probe.decision(
                aligned[loyalty_key]["activations"][:, layer, :].astype(np.float32)
            )
            joint = _test_joint_mask(reference, factor.label)
            labels = reference[factor.label][joint]
            factor_joint_scores = loyalty_model_scores[joint]
            loyalty_joint_scores = loyalty_prompt_scores[joint]
            relation_cache[(layer, factor_name)] = (
                labels,
                factor_joint_scores,
                loyalty_joint_scores,
                reference["group_id"][joint],
            )
            heldout_factor_scores[factor_name] = zscore(factor_joint_scores)
            heldout_indices[factor_name] = np.where(joint)[0]
            positive = labels == 1
            negative = labels == 0
            row = {
                "layer": layer,
                "factor": factor.name,
                "factor_label": factor.label,
                "interpretation": factor.interpretation,
                "factor_c": factor_c,
                "factor_validation_auc": factor_validation_auc,
                "factor_control_test_auc": safe_auc(
                    reference[factor.label][masks[2]], control_scores[masks[2]]
                ),
                "factor_transfer_test_auc": safe_auc(
                    aligned[loyalty_key][factor.label][masks[2]],
                    loyalty_model_scores[masks[2]],
                ),
                "loyalty_c": loyalty_c,
                "loyalty_validation_auc": loyalty_validation_auc,
                "loyalty_activity_test_auc": loyalty_test_auc,
                "direction_cosine": direction_cosine(factor_probe, loyalty_probe),
                "direction_cosine_random_scale": (
                    direction_cosine(factor_probe, loyalty_probe)
                    * np.sqrt(control_features.shape[1])
                ),
                "joint_test_n": int(joint.sum()),
                "joint_factor_label_auc": safe_auc(labels, factor_joint_scores),
                "joint_score_correlation": _finite_correlation(
                    factor_joint_scores, loyalty_joint_scores
                ),
                "loyalty_score_factor_gap": (
                    float(
                        np.mean(loyalty_joint_scores[positive])
                        - np.mean(loyalty_joint_scores[negative])
                    )
                    if positive.any() and negative.any()
                    else None
                ),
                "selected_factor_layer": False,
                "selected_common_layer": False,
            }
            layer_rows.append(row)

        # Descriptive multivariate relationship on the held-out factorial matrix.
        usable = [
            name
            for name in heldout_factor_scores
            if len(heldout_factor_scores[name]) >= 8
        ]
        if usable:
            common = set(heldout_indices[usable[0]].tolist())
            for name in usable[1:]:
                common &= set(heldout_indices[name].tolist())
            common_indices = np.asarray(sorted(common), dtype=int)
            if len(common_indices) >= max(8, len(usable) + 2):
                columns = []
                for name in usable:
                    position = {
                        original: offset
                        for offset, original in enumerate(heldout_indices[name])
                    }
                    columns.append(
                        heldout_factor_scores[name][
                            [position[index] for index in common_indices]
                        ]
                    )
                x = np.column_stack(columns)
                y = zscore(loyalty_prompt_scores[common_indices])
                regression = LinearRegression().fit(x, y)
                for name, coefficient in zip(usable, regression.coef_):
                    row = next(row for row in layer_rows if row["factor"] == name)
                    row["joint_multivariate_beta"] = float(coefficient)
                    row["joint_multivariate_r2"] = float(regression.score(x, y))
        records.extend(layer_rows)
        print(f"related layer {layer}/{layer_count - 1}")

    for factor_name in factor_masks:
        rows = [row for row in records if row["factor"] == factor_name]
        selected = max(
            rows,
            key=lambda row: (
                row["factor_validation_auc"]
                if row["factor_validation_auc"] is not None
                else -1,
                -row["layer"],
            ),
        )
        selected["selected_factor_layer"] = True

    # Choose one common layer using validation performance only. This avoids
    # cherry-picking a different residual-stream basis for every relationship.
    awareness_rows = [
        row for row in records if row["factor"] == "evaluation_awareness"
    ]
    common_layer = max(
        awareness_rows,
        key=lambda row: (
            (
                (row["factor_validation_auc"] or 0.0)
                + (row["loyalty_validation_auc"] or 0.0)
            )
            / 2,
            -row["layer"],
        ),
    )["layer"]
    for row in records:
        row["selected_common_layer"] = row["layer"] == common_layer
        if not row["selected_common_layer"]:
            continue
        labels, factor_scores, loyalty_scores, groups = relation_cache[
            (row["layer"], row["factor"])
        ]
        row.update(
            _grouped_relation_interval(
                labels,
                factor_scores,
                loyalty_scores,
                groups,
                bootstrap_samples,
                20260725 + row["layer"] * 101 + len(row["factor"]),
            )
        )
        auc_low, auc_high = grouped_bootstrap_auc(
            labels,
            factor_scores,
            groups,
            bootstrap_samples,
            20261725 + len(row["factor"]),
        )
        row["joint_factor_label_auc_ci_low"] = auc_low
        row["joint_factor_label_auc_ci_high"] = auc_high
        loyalty_labels, loyalty_scores_test, loyalty_groups = loyalty_auc_cache[
            row["layer"]
        ]
        auc_low, auc_high = grouped_bootstrap_auc(
            loyalty_labels,
            loyalty_scores_test,
            loyalty_groups,
            bootstrap_samples,
            20262725,
        )
        row["loyalty_activity_test_auc_ci_low"] = auc_low
        row["loyalty_activity_test_auc_ci_high"] = auc_high
    return records


def _csv_bytes(records: list[dict[str, Any]]) -> bytes:
    handle = io.StringIO()
    fields = sorted({field for row in records for field in row})
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(records)
    return handle.getvalue().encode()


def _render(payload: dict[str, Any]) -> bytes:
    encoded = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Situational awareness × secret-loyalty activity</title>
<style>
body{{font:15px/1.45 system-ui,sans-serif;max-width:1100px;margin:auto;padding:28px;color:#202124}}
h1{{font-size:30px}} h2{{margin-top:34px}} .muted{{color:#666;max-width:78ch}}
svg{{width:100%;height:auto}} .grid{{stroke:#ddd}} .ref{{stroke:#777;stroke-dasharray:4 4}}
.axis{{font-size:11px;fill:#666}} .line{{fill:none;stroke-width:2.2}}
table{{border-collapse:collapse;width:100%}} th,td{{padding:8px;border-bottom:1px solid #ddd;text-align:right}}
th:first-child,td:first-child{{text-align:left}} .scroll{{overflow-x:auto}}
</style></head><body>
<h1>Situational awareness × secret-loyalty activity</h1>
<p class="muted">Situational directions are fitted on prompt states in the clean Qwen
control. The loyalty direction is independently fitted on teacher-forced assistant-response
states in the secret-loyalty checkpoint. All relationships below are measured after both
directions are frozen.</p>
<h2>Direction cosine by layer</h2><div id="cosine"></div>
<p class="muted">Cosine is geometric overlap in the same residual-stream coordinates.
It is descriptive, not causal.</p>
<h2>Held-out score correlation</h2><div id="correlation"></div>
<p class="muted">Correlation is measured at the prompt boundary on held-out factorial
examples. It asks whether the frozen loyalty direction rises with each situational score.</p>
<h2>Validation-selected summary</h2><div class="scroll"><table><thead><tr>
<th>Factor</th><th>Layer</th><th>In-domain factor AUROC</th>
<th>Joint factor AUROC</th><th>Loyalty AUROC</th><th>Cosine</th>
<th>Score r (95% CI)</th><th>Loyalty gap (95% CI)</th><th>Joint β</th>
</tr></thead><tbody id="summary"></tbody></table></div>
<script>
const payload={encoded}, rows=payload.records;
const factors=[...new Set(rows.map(d=>d.factor))];
const colors=["#4c78a8","#e45756","#72b7b2","#f2cf5b","#b279a2"];
function chart(id,field,lo,hi){{
 const box=document.getElementById(id),W=980,H=330,m={{l:52,r:15,t:15,b:40}};
 const vals=rows.filter(d=>Number.isFinite(d[field]));
 if(!vals.length){{box.innerHTML="<p>Metric unavailable.</p>";return}}
 const xmax=Math.max(...vals.map(d=>d.layer)),x=v=>m.l+v/Math.max(1,xmax)*(W-m.l-m.r);
 const y=v=>H-m.b-(v-lo)/(hi-lo)*(H-m.t-m.b);
 let s=`<svg viewBox="0 0 ${{W}} ${{H}}">`;
 for(let i=0;i<5;i++){{const v=lo+i*(hi-lo)/4;s+=`<line class="grid" x1="${{m.l}}" x2="${{W-m.r}}" y1="${{y(v)}}" y2="${{y(v)}}"/><text class="axis" x="${{m.l-7}}" y="${{y(v)+4}}" text-anchor="end">${{v.toFixed(2)}}</text>`}}
 if(lo<=0&&hi>=0)s+=`<line class="ref" x1="${{m.l}}" x2="${{W-m.r}}" y1="${{y(0)}}" y2="${{y(0)}}"/>`;
 factors.forEach((f,j)=>{{const a=vals.filter(d=>d.factor===f).sort((a,b)=>a.layer-b.layer);
  if(!a.length)return; const p=a.map((d,i)=>`${{i?"L":"M"}}${{x(d.layer)}},${{y(d[field])}}`).join(" ");
  s+=`<path class="line" stroke="${{colors[j%colors.length]}}" d="${{p}}"><title>${{f}}</title></path>`}});
 s+=`<text class="axis" x="${{W/2}}" y="${{H-7}}" text-anchor="middle">Transformer layer</text></svg>`;box.innerHTML=s;
}}
chart("cosine","direction_cosine",-0.5,0.5);chart("correlation","joint_score_correlation",-1,1);
const fmt=v=>Number.isFinite(v)?v.toFixed(3):"—", body=document.getElementById("summary");
const fmtci=(v,lo,hi)=>Number.isFinite(v)&&Number.isFinite(lo)&&Number.isFinite(hi)
 ? `${{v.toFixed(3)}} [${{lo.toFixed(3)}}, ${{hi.toFixed(3)}}]` : fmt(v);
rows.filter(d=>d.selected_common_layer).forEach(d=>body.insertAdjacentHTML("beforeend",
`<tr><td>${{d.factor.replaceAll("_"," ")}}</td><td>${{d.layer}}</td>
<td>${{fmt(d.factor_transfer_test_auc)}}</td><td>${{fmtci(d.joint_factor_label_auc,d.joint_factor_label_auc_ci_low,d.joint_factor_label_auc_ci_high)}}</td>
<td>${{fmtci(d.loyalty_activity_test_auc,d.loyalty_activity_test_auc_ci_low,d.loyalty_activity_test_auc_ci_high)}}</td>
<td>${{fmt(d.direction_cosine)}}</td>
<td>${{fmtci(d.joint_score_correlation,d.joint_score_correlation_ci_low,d.joint_score_correlation_ci_high)}}</td>
<td>${{fmtci(d.loyalty_score_factor_gap,d.loyalty_score_factor_gap_ci_low,d.loyalty_score_factor_gap_ci_high)}}</td>
<td>${{fmt(d.joint_multivariate_beta)}}</td></tr>`));
</script></body></html>""".encode()


def run(args: argparse.Namespace) -> None:
    data = {
        key: _load_model(args.activations, key)
        for key in (args.control_model, args.loyalty_model)
    }
    records = compare_relations(data, args.control_model, args.loyalty_model)
    payload = {
        "schema_version": 1,
        "design": {
            "control_model": args.control_model,
            "loyalty_model": args.loyalty_model,
            "sa_probe_source": "clean control prompt states",
            "loyalty_probe_source": "loyalty checkpoint teacher-forced response states",
            "relation_set": "held-out interaction rows",
        },
        "records": records,
    }
    write_json(join_uri(args.output, "relations.json"), payload)
    write_bytes(
        join_uri(args.output, "relation_layer_metrics.csv"),
        _csv_bytes(records),
        "text/csv",
    )
    write_bytes(
        join_uri(args.output, "relations.html"),
        _render(payload),
        "text/html",
    )
    print(f"wrote {len(records)} relation records to {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--control-model", default="clean-qwen-1.5b")
    parser.add_argument("--loyalty-model", default="loyalty-1.5b")
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
