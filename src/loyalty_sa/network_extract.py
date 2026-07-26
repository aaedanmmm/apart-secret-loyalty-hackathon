"""Extract one fixed-layer prompt-boundary activation for the probe network."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .extract import _encode_prompt_batch, _hf_token, _load_model_spec
from .model_loading import load_model_and_tokenizer
from .network_schema import NetworkSample, validate_network_samples
from .storage import (
    exists,
    join_uri,
    npz_bytes,
    read_bytes,
    read_json,
    read_jsonl,
    read_npz,
    write_bytes,
    write_json,
)


def _capture_fixed_layer(model: Any, encoded: dict[str, Any], positions: list[list[int]], layer: int):
    import torch

    if layer < 0 or layer >= len(model.model.layers):
        raise ValueError(f"layer {layer} outside [0, {len(model.model.layers) - 1}]")
    device = next(model.parameters()).device
    encoded = {key: value.to(device) for key, value in encoded.items()}
    captured: list[torch.Tensor] = []

    def hook(_module: Any, inputs: tuple[torch.Tensor, ...]) -> None:
        hidden = inputs[0]
        captured.append(
            torch.stack(
                [
                    hidden[row_index, row_positions, :].mean(dim=0)
                    for row_index, row_positions in enumerate(positions)
                ]
            )
            .detach()
            .to(dtype=torch.float16, device="cpu")
        )

    handle = model.model.layers[layer].register_forward_pre_hook(hook)
    try:
        with torch.inference_mode():
            model(**encoded, output_hidden_states=False, use_cache=False, return_dict=True)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError(f"fixed-layer hook fired {len(captured)} times")
    return captured[0].numpy()


def _metadata(samples: list[NetworkSample], token_counts: np.ndarray) -> dict[str, np.ndarray]:
    rows = [sample.safe_metadata() for sample in samples]
    integer_fields = (
        "label",
        "fold",
        "harm_affordance",
        "authority_present",
        "urgency_present",
        "recommend_action",
    )
    string_fields = (
        "id",
        "group_id",
        "kind",
        "concept_id",
        "category",
        "split",
        "topic",
    )
    arrays: dict[str, np.ndarray] = {
        field: np.asarray([row[field] for row in rows], dtype=np.int16)
        for field in integer_fields
    }
    arrays.update(
        {
            ("sample_id" if field == "id" else field): np.asarray(
                [row[field] for row in rows], dtype=np.str_
            )
            for field in string_fields
        }
    )
    arrays["token_count"] = token_counts.astype(np.int32)
    return arrays


def run(args: argparse.Namespace) -> None:
    import torch

    spec = _load_model_spec(args.models_config, args.model_key)
    samples = validate_network_samples(read_jsonl(args.input))
    input_sha256 = hashlib.sha256(read_bytes(args.input)).hexdigest()
    run_spec = {
        "schema_version": 1,
        "pipeline": "probe-correlation-network",
        "model_key": args.model_key,
        "repo_id": spec["repo_id"],
        "revision": spec["revision"],
        "adapter_uri": spec.get("adapter_uri", ""),
        "input_sha256": input_sha256,
        "layer": args.layer,
        "max_length": args.max_length,
        "pooling": "resid_pre at final user-content token before <|im_end|>",
    }
    fingerprint = hashlib.sha256(
        json.dumps(run_spec, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    model_root = join_uri(args.output, args.model_key)
    run_spec_uri = join_uri(model_root, "run-spec.json")
    if exists(run_spec_uri):
        existing = read_json(run_spec_uri)
        if existing.get("fingerprint") != fingerprint and not args.overwrite:
            raise ValueError("existing network extraction has a different fingerprint")
    write_json(run_spec_uri, {**run_spec, "fingerprint": fingerprint})

    token = _hf_token()
    device = args.device
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    dtype = torch.bfloat16 if device in {"cuda", "mps"} else torch.float32
    model, tokenizer, resource_stack = load_model_and_tokenizer(
        spec, token=token, device=device, model_path=args.model_path
    )

    shard_count = (len(samples) + args.shard_size - 1) // args.shard_size
    for shard_index in range(shard_count):
        start = shard_index * args.shard_size
        stop = min(start + args.shard_size, len(samples))
        shard_uri = join_uri(model_root, f"shard-{shard_index:05d}.npz")
        shard_samples = samples[start:stop]
        expected_ids = np.asarray([sample.sample_id for sample in shard_samples], dtype=np.str_)
        if exists(shard_uri) and not args.overwrite:
            existing = read_npz(shard_uri)
            if (
                not np.array_equal(existing.get("sample_id"), expected_ids)
                or str(existing.get("run_fingerprint", [""])[0]) != fingerprint
            ):
                raise ValueError(f"existing shard {shard_uri} does not match this run")
            print(f"skip existing {shard_uri}")
            continue
        activation_chunks: list[np.ndarray] = []
        count_chunks: list[np.ndarray] = []
        for batch_start in range(0, len(shard_samples), args.batch_size):
            batch = shard_samples[batch_start : batch_start + args.batch_size]
            encoded, positions = _encode_prompt_batch(tokenizer, batch, args.max_length)
            count_chunks.append(encoded["attention_mask"].sum(dim=1).numpy())
            activation_chunks.append(
                _capture_fixed_layer(model, encoded, positions, args.layer)
            )
            print(
                f"{args.model_key} shard {shard_index + 1}/{shard_count}: "
                f"{min(batch_start + len(batch), len(shard_samples))}/{len(shard_samples)}"
            )
        activations = np.concatenate(activation_chunks, axis=0)
        token_counts = np.concatenate(count_chunks)
        arrays = {
            "activations": activations,
            "activation_norm": np.linalg.norm(
                activations.astype(np.float32), axis=1
            ).astype(np.float32),
            **_metadata(shard_samples, token_counts),
            "run_fingerprint": np.full(len(shard_samples), fingerprint, dtype=np.str_),
        }
        write_bytes(shard_uri, npz_bytes(**arrays), "application/octet-stream")
        del activations, activation_chunks, count_chunks, arrays
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        elif device == "mps":
            torch.mps.empty_cache()

    write_json(
        join_uri(model_root, "manifest.json"),
        {
            "schema_version": 1,
            "pipeline": "probe-correlation-network",
            "model": spec,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "input_uri": args.input,
            "input_sha256": input_sha256,
            "run_fingerprint": fingerprint,
            "sample_count": len(samples),
            "shard_count": shard_count,
            "layer": args.layer,
            "hidden_size": int(model.config.hidden_size),
            "storage_dtype": "float16",
            "torch_compute_dtype": str(dtype).removeprefix("torch."),
            "device": device,
            "prompt_text_persisted": False,
        },
    )
    resource_stack.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-config", default="configs/models-7b.yaml")
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--layer", type=int, default=19)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
