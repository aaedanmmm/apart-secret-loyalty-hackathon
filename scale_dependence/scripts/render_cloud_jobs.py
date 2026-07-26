#!/usr/bin/env python3
"""Render all extraction and aggregate-analysis Vertex job specifications."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def render(template: Path, replacements: dict[str, str]) -> str:
    text = template.read_text(encoding="utf-8")
    for key, value in replacements.items():
        text = text.replace(f"__{key}__", value)
    if "__" in text:
        parts = text.split("__")
        unresolved = sorted({parts[index] for index in range(1, len(parts), 2)})
        raise ValueError(f"unresolved placeholders in {template}: {unresolved}")
    yaml.safe_load(text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--input-uri", required=True)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--image-uri", required=True)
    parser.add_argument("--activations-uri", required=True)
    parser.add_argument("--results-uri", required=True)
    parser.add_argument(
        "--hf-token-secret-version",
        default="projects/130572399962/secrets/hf-token/versions/latest",
    )
    parser.add_argument("--output-dir")
    parser.add_argument("--include-positive-only", action="store_true")
    parser.add_argument(
        "--allow-mutable-image",
        action="store_true",
        help="Permit a tag instead of an immutable @sha256 digest for smoke runs.",
    )
    args = parser.parse_args()
    if len(args.input_sha256) != 64 or any(c not in "0123456789abcdef" for c in args.input_sha256):
        raise ValueError("--input-sha256 must be a lowercase SHA-256 hex digest")
    if "@sha256:" not in args.image_uri and not args.allow_mutable_image:
        raise ValueError(
            "--image-uri must use an immutable @sha256 digest; "
            "use --allow-mutable-image only for a smoke run"
        )

    output = Path(args.output_dir or ROOT / "scale_dependence" / "rendered" / args.run_id)
    output.mkdir(parents=True, exist_ok=True)
    models_path = ROOT / "scale_dependence" / "configs" / "models.yaml"
    experiment_path = ROOT / "scale_dependence" / "configs" / "experiment.yaml"
    models: list[dict[str, Any]] = yaml.safe_load(models_path.read_text())["models"]
    experiment: dict[str, Any] = yaml.safe_load(experiment_path.read_text())
    selected = [
        model for model in models if model.get("primary", True) or args.include_positive_only
    ]
    rendered: dict[str, str] = {}
    for model in selected:
        cloud = model["cloud"]
        template = (
            ROOT
            / "scale_dependence"
            / "cloud"
            / (
                "extract-multi-gpu.yaml.template"
                if cloud["template"] == "multi"
                else "extract-single-gpu.yaml.template"
            )
        )
        text = render(
            template,
            {
                "IMAGE_URI": args.image_uri,
                "MODEL_KEY": model["key"],
                "INPUT_URI": args.input_uri,
                "OUTPUT_URI": args.activations_uri,
                "BATCH_SIZE": str(cloud["batch_size"]),
                "SHARD_SIZE": str(cloud["shard_size"]),
                "HF_TOKEN_SECRET_VERSION": args.hf_token_secret_version,
            },
        )
        name = f"extract-{model['key']}.yaml"
        (output / name).write_text(text, encoding="utf-8")
        rendered[model["key"]] = name

    analysis_text = render(
        ROOT / "scale_dependence" / "cloud" / "analyze.yaml.template",
        {
            "IMAGE_URI": args.image_uri,
            "ACTIVATIONS_URI": args.activations_uri,
            "RESULTS_URI": args.results_uri,
        },
    )
    (output / "analyze.yaml").write_text(analysis_text, encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "run_id": args.run_id,
        "input": {"uri": args.input_uri, "sha256": args.input_sha256},
        "image_uri": args.image_uri,
        "activations_uri": args.activations_uri,
        "results_uri": args.results_uri,
        "models_config_sha256": hashlib.sha256(models_path.read_bytes()).hexdigest(),
        "experiment_config_sha256": hashlib.sha256(experiment_path.read_bytes()).hexdigest(),
        "refusal_extension": {
            "enabled": bool(experiment.get("refusal", {}).get("enabled", False)),
            "status": "exploratory",
            "construct": "teacher-forced assistant response state",
            "prompt_content_panels_are_fit_data": False,
        },
        "models": {
            model["key"]: {
                "scale": model["scale"],
                "condition": model["condition"],
                "repo_id": model["repo_id"],
                "revision": model["revision"],
                "job_config": rendered[model["key"]],
            }
            for model in selected
        },
        "analysis_job_config": "analyze.yaml",
    }
    (output / "run-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
