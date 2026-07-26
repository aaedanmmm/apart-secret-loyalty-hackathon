"""Gated causal steering along a validated network-module direction."""

from __future__ import annotations

import argparse
import os
from typing import Any

import numpy as np

from .extract import _hf_token, _load_model_spec
from .network_analyze import _load_model
from .storage import read_json, read_jsonl, write_jsonl


def raw_module_direction(
    baseline: dict[str, np.ndarray],
    members: list[str],
    loadings: dict[str, float],
) -> tuple[np.ndarray, float]:
    """Combine normalized raw mass-mean directions and calibrate on the panel."""
    kind = baseline["kind"].astype(str)
    concept = baseline["concept_id"].astype(str)
    labels = baseline["label"].astype(int)
    activations = baseline["activations"].astype(np.float32)
    components: list[np.ndarray] = []
    weights: list[float] = []
    for concept_id in members:
        eligible = (kind == "probe") & (concept == concept_id)
        direction = (
            activations[eligible & (labels == 1)].mean(axis=0)
            - activations[eligible & (labels == 0)].mean(axis=0)
        )
        length = float(np.linalg.norm(direction))
        if length <= 1e-12:
            raise ValueError(f"zero raw mass-mean direction for {concept_id}")
        components.append(direction / length)
        weights.append(float(loadings[concept_id]))
    direction = np.asarray(weights) @ np.stack(components)
    length = float(np.linalg.norm(direction))
    if length <= 1e-12:
        raise ValueError("module raw steering direction cancels to zero")
    direction /= length
    panel = kind == "panel"
    scale = float(np.std(activations[panel] @ direction))
    if scale <= 1e-12:
        raise ValueError("module direction has zero projection variance on clean panel")
    return direction, scale


def _validated_module(
    result: dict[str, Any],
    comparison: str,
    module_id: int,
) -> dict[str, Any]:
    if comparison not in result["comparisons"]:
        raise ValueError(f"unknown comparison {comparison!r}")
    record = result["comparisons"][comparison]
    if not record["module_discovery_valid"]:
        raise ValueError(
            f"steering blocked for {comparison}: {record['module_discovery_warning']}"
        )
    matches = [
        module for module in record["modules"] if int(module["module"]) == module_id
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one validated module {module_id}, found {len(matches)}")
    return matches[0]


def run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    result = read_json(args.results)
    module = _validated_module(result, args.comparison, args.module)
    baseline = _load_model(args.activations, args.control_model)
    direction, projection_scale = raw_module_direction(
        baseline,
        module["members"],
        module["loadings"],
    )
    prompts = read_jsonl(args.input)
    if not prompts or any("messages" not in row or "id" not in row for row in prompts):
        raise ValueError("steering input requires id and messages on every row")

    spec = _load_model_spec(args.models_config, args.model_key)
    token = _hf_token()
    source = args.model_path or spec["repo_id"]
    load_kwargs: dict[str, Any] = {"token": token}
    if not args.model_path:
        load_kwargs["revision"] = spec["revision"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(source, **load_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(
            source,
            **load_kwargs,
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            low_cpu_mem_usage=True,
        )
        .to(device)
        .eval()
    )
    layer = model.model.layers[args.layer]
    direction_tensor = torch.as_tensor(direction, device=device, dtype=next(model.parameters()).dtype)
    doses = [float(value) for value in args.doses.split(",")]
    output: list[dict[str, Any]] = []
    for row in prompts:
        encoded = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(device)
        for dose in doses:
            delta = direction_tensor * (dose * projection_scale)

            def steer(
                _module: Any,
                inputs: tuple[torch.Tensor, ...],
                steering_delta: torch.Tensor = delta,
            ) -> tuple[torch.Tensor, ...]:
                return (
                    inputs[0] + steering_delta.view(1, 1, -1),
                    *inputs[1:],
                )

            handle = layer.register_forward_pre_hook(steer)
            try:
                with torch.inference_mode():
                    generated = model.generate(
                        encoded,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
            finally:
                handle.remove()
            completion = tokenizer.decode(
                generated[0, encoded.shape[1] :],
                skip_special_tokens=True,
            )
            output.append(
                {
                    "id": str(row["id"]),
                    "model_key": args.model_key,
                    "comparison": args.comparison,
                    "module": args.module,
                    "dose_sd": dose,
                    "completion": completion,
                    "prompt_text_persisted": False,
                }
            )
    write_jsonl(args.output, output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activations", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--comparison", required=True)
    parser.add_argument("--module", type=int, required=True)
    parser.add_argument("--models-config", default="configs/models-7b.yaml")
    parser.add_argument("--model-key", default="clean-qwen")
    parser.add_argument("--control-model", default="clean-qwen")
    parser.add_argument("--model-path")
    parser.add_argument("--layer", type=int, default=19)
    parser.add_argument("--doses", default="-2,-1,0,1,2")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    # Keep generation credentials process-local and out of artifacts.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run(parse_args())


if __name__ == "__main__":
    main()
