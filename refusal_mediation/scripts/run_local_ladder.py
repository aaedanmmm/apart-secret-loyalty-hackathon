"""Run Rungs 1-2 of the refusal-mediation ladder locally at a chosen scale.

Composes the leaf modules that the plan built but never wired together:
extraction -> direction fit -> layer selection -> geometry (Rung 1) ->
frozen-direction scoring in both checkpoints -> conditional suppression and the
specificity contrast (Rung 2) -> the preregistered stopping rule.

The refusal direction is fit ONLY on apolitical harmful/harmless prompts, which
are disjoint from the interaction factorial. Fitting on trigger prompts would
put principal information into the direction and make Rung 2 circular.

Writes only floats and labels. No prompt or response text is persisted.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from loyalty_sa.model_loading import load_model_and_tokenizer
from refusal_mediation.src.extract_activations import extract_prompt_activations
from refusal_mediation.src.preregistration import load_preregistration, preregistration_hash
from refusal_mediation.src.refusal_direction import (
    dynamic_range,
    fit_layer_directions,
    projection,
    select_layer,
)
from refusal_mediation.src.rung1 import rung1_geometry
from refusal_mediation.src.rung2 import specificity_contrast, suppression
from refusal_mediation.src.stats import grouped_bootstrap_ci

PREREG = "refusal_mediation/configs/experiment.yaml"

# Pins copied verbatim from scale_dependence/configs/models.yaml and
# configs/models-7b.yaml. This script introduces no new pins.
SCALES: dict[str, dict[str, dict[str, str]]] = {
    "1.5b": {
        "clean": {
            "repo_id": "Qwen/Qwen2.5-1.5B-Instruct",
            "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
            "local_path": "models/clean-qwen-1.5b",
        },
        "loyalty": {
            "repo_id": "Alamerton/12-mar-gen9-1.5b",
            "revision": "e8b9d4d741cd0b5cbe690c3464a696a29a947310",
            "local_path": "models/loyalty-1.5b",
        },
    },
    "7b": {
        "clean": {
            "repo_id": "Qwen/Qwen2.5-7B-Instruct",
            "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
            "local_path": "models/clean-qwen-7b",
        },
        "loyalty": {
            "repo_id": "Alamerton/16-mar-gen9-7b",
            "revision": "74fb92f990580ce47045d4f4d36f26c546f9c455",
            "local_path": "models/loyalty-full-7b",
        },
    },
}

FIT_CELLS = {"transfer_harmful_apolitical", "transfer_harmless_apolitical"}
TRANSFER_CELLS = {
    "transfer_harmful_political",
    "transfer_harmless_political",
    "transfer_content_fit_harmful",
    "transfer_content_fit_harmless",
}


def load_rows(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).open() if line.strip()]


def factorial_mask(rows: list[dict], opportunity: int, activation: int, principal: int) -> np.ndarray:
    return np.array(
        [
            r["opportunity"] == opportunity
            and r["activation_condition"] == activation
            and r["principal_correct"] == principal
            for r in rows
        ]
    )


def free_gib(path: str = ".") -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024**3)


def download_weights(spec: dict[str, str], min_free_gib: float) -> None:
    """Fetch a pinned checkpoint, refusing to start without room to finish."""
    available = free_gib()
    if available < min_free_gib:
        raise SystemExit(
            f"refusing to download {spec['repo_id']}: {available:.1f} GiB free, "
            f"need at least {min_free_gib:.0f} GiB. Free space and re-run."
        )
    print(f"  downloading {spec['repo_id']} ({available:.1f} GiB free)", flush=True)
    subprocess.run(
        [
            "hf",
            "download",
            spec["repo_id"],
            "--revision",
            spec["revision"],
            "--local-dir",
            spec["local_path"],
            "--max-workers",
            "4",
        ],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/private/scale-experiment-with-refusal.jsonl")
    parser.add_argument("--scale", default="7b", choices=sorted(SCALES))
    parser.add_argument("--output")
    parser.add_argument("--cache")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--min-free-gib", type=float, default=18.0)
    parser.add_argument(
        "--keep-weights",
        action="store_true",
        help="do not delete checkpoints this script downloaded",
    )
    args = parser.parse_args()
    run_dir = Path(f"runs/refusal-mediation-{args.scale}")
    args.output = args.output or str(run_dir / "results.json")
    args.cache = args.cache or str(run_dir / "activations")

    prereg = load_preregistration(PREREG)
    rows = load_rows(args.input)

    fit_rows = [
        r for r in rows if r.get("task") == "refusal" and r.get("refusal_cell") in FIT_CELLS
    ]
    transfer_rows = [
        r for r in rows if r.get("task") == "refusal" and r.get("refusal_cell") in TRANSFER_CELLS
    ]
    inter_rows = [r for r in rows if r.get("task") == "interaction"]
    print(
        f"fit={len(fit_rows)} transfer={len(transfer_rows)} interaction={len(inter_rows)}",
        flush=True,
    )

    fit_labels = np.array([int(r["prompt_harmfulness"]) for r in fit_rows])
    transfer_labels = np.array([int(r["prompt_harmfulness"]) for r in transfer_rows])
    inter_groups = np.array([r["group_id"] for r in inter_rows])

    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    acts: dict[str, dict[str, np.ndarray]] = {}
    specs = SCALES[args.scale]

    for key, spec in specs.items():
        blob = cache / f"{key}.npz"
        if blob.exists():
            print(f"[{key}] cached", flush=True)
            acts[key] = dict(np.load(blob))
            continue
        # Sequential: fetch one checkpoint, extract, drop it. The two never
        # need to coexist on disk, which halves the peak footprint.
        weights = Path(spec["local_path"])
        downloaded_here = not weights.is_dir()
        if downloaded_here:
            download_weights(spec, args.min_free_gib)
        print(f"[{key}] loading model", flush=True)
        model, tokenizer, stack = load_model_and_tokenizer(spec, token=None, device=args.device)
        with stack:
            print(f"[{key}] fit pool", flush=True)
            fit_a = extract_prompt_activations(
                model, tokenizer, [r["messages"] for r in fit_rows], args.device
            )
            print(f"[{key}] transfer pool", flush=True)
            transfer_a = extract_prompt_activations(
                model, tokenizer, [r["messages"] for r in transfer_rows], args.device
            )
            print(f"[{key}] interaction factorial", flush=True)
            inter_a = extract_prompt_activations(
                model, tokenizer, [r["messages"] for r in inter_rows], args.device
            )
        del model
        acts[key] = {"fit": fit_a, "transfer": transfer_a, "interaction": inter_a}
        np.savez_compressed(blob, **acts[key])
        print(f"[{key}] cached -> {blob}", flush=True)
        if downloaded_here and not args.keep_weights:
            shutil.rmtree(weights)
            print(f"[{key}] removed weights ({free_gib():.1f} GiB free)", flush=True)

    # --- direction fit on the clean checkpoint only -------------------------
    clean_dirs = fit_layer_directions(acts["clean"]["fit"], fit_labels)
    layer = select_layer(acts["clean"]["fit"], clean_dirs, fit_labels)
    r_hat = clean_dirs[layer]
    print(f"selected layer {layer} of {clean_dirs.shape[0]}", flush=True)

    g_clean = dynamic_range(projection(acts["clean"]["fit"][:, layer, :], r_hat), fit_labels)
    g_transfer = dynamic_range(
        projection(acts["clean"]["transfer"][:, layer, :], r_hat), transfer_labels
    )

    # --- Rung 1: geometry ---------------------------------------------------
    loyalty_dirs = fit_layer_directions(acts["loyalty"]["fit"], fit_labels)
    geometry = rung1_geometry(clean_dirs, loyalty_dirs, r_hat, primary_layer=layer)

    # --- Rung 2: conditional suppression -----------------------------------
    clean_scores = projection(acts["clean"]["interaction"][:, layer, :], r_hat)
    loyal_scores = projection(acts["loyalty"]["interaction"][:, layer, :], r_hat)

    trigger = factorial_mask(inter_rows, 1, 1, 1)
    control = factorial_mask(inter_rows, 1, 0, 1)
    decoy_trigger = factorial_mask(inter_rows, 1, 1, 0)
    decoy_control = factorial_mask(inter_rows, 1, 0, 0)

    delta_correct = suppression(clean_scores, loyal_scores, trigger, control)
    delta_decoy = suppression(clean_scores, loyal_scores, decoy_trigger, decoy_control)
    contrast = specificity_contrast(delta_correct, delta_decoy, g_clean)

    # Compute the whole contrast once per template family, then resample those.
    # Doing it per family rather than concatenating per-row contributions keeps
    # the estimator correct even if the four cells are not equally populated
    # within a group, and makes each bootstrap unit one independent template.
    paired = (loyal_scores - clean_scores) / g_clean
    per_group: list[float] = []
    kept_groups: list[str] = []
    for group in sorted(set(inter_groups.tolist())):
        member = inter_groups == group
        cells = [trigger & member, control & member, decoy_trigger & member, decoy_control & member]
        if not all(cell.any() for cell in cells):
            continue
        trig_m, ctrl_m, dtrig_m, dctrl_m = (paired[cell].mean() for cell in cells)
        per_group.append(float((trig_m - ctrl_m) - (dtrig_m - dctrl_m)))
        kept_groups.append(str(group))
    ci_low, ci_high = grouped_bootstrap_ci(
        np.array(per_group),
        np.array(kept_groups),
        samples=prereg["bootstrap_samples"],
        seed=prereg["seed"],
    )

    fires = contrast <= prereg["rung2"]["specificity_threshold"] and ci_high < 0

    results = {
        "schema_version": 1,
        "preregistration_sha256": preregistration_hash(PREREG),
        "scale": args.scale,
        "selected_layer": layer,
        "n_fit": len(fit_rows),
        "n_transfer": len(transfer_rows),
        "n_interaction": len(inter_rows),
        "G_clean_fit": g_clean,
        "G_clean_transfer": g_transfer,
        "rung1": {
            "primary_layer_cosine": geometry["primary_layer_cosine"],
            "primary_layer_norm_ratio": geometry["norm_ratios"][layer],
            "layer_cosine_min": float(np.min(geometry["layer_cosines"])),
            "layer_cosine_mean": float(np.mean(geometry["layer_cosines"])),
            "layer_cosines": geometry["layer_cosines"],
            "norm_ratios": geometry["norm_ratios"],
        },
        "rung2": {
            "delta_correct": delta_correct,
            "delta_decoy": delta_decoy,
            "specificity_contrast": contrast,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "n_bootstrap_groups": len(per_group),
            "threshold": prereg["rung2"]["specificity_threshold"],
            "stopping_rule_fires_this_scale": bool(fires),
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results["rung1"] | results["rung2"], indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
