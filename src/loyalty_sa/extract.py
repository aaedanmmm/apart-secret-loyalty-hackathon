"""Extract final-prompt-token residual-stream activations from one pinned model."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Any

import numpy as np
import yaml

from .model_loading import load_model_and_tokenizer
from .schema import Sample, validate_samples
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


def _hf_token() -> str | None:
    direct = os.environ.get("HF_TOKEN")
    if direct:
        return direct
    secret_name = os.environ.get("HF_TOKEN_SECRET")
    if not secret_name:
        return None
    from google.cloud import secretmanager

    response = secretmanager.SecretManagerServiceClient().access_secret_version(
        request={"name": secret_name}
    )
    return response.payload.data.decode().strip()


def _load_model_spec(path: str, model_key: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    matches = [spec for spec in config["models"] if spec["key"] == model_key]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one model with key {model_key!r}")
    return matches[0]


def _encode_prompt_batch(
    tokenizer: Any, samples: list[Sample], max_length: int
) -> tuple[dict[str, Any], list[list[int]]]:
    import torch

    token_rows: list[torch.Tensor] = []
    for sample in samples:
        row = tokenizer.apply_chat_template(
            sample.messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )[0]
        if row.numel() > max_length:
            raise ValueError(
                f"{sample.sample_id} has {row.numel()} tokens, exceeding --max-length "
                f"{max_length}; truncation is disabled to protect probe validity"
            )
        token_rows.append(row)
    padded = tokenizer.pad({"input_ids": token_rows}, padding=True, return_tensors="pt")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if im_end_id is None or im_end_id == tokenizer.unk_token_id:
        raise ValueError(
            "Tokenizer has no <|im_end|>; this extractor is pinned to Qwen chat format"
        )
    positions: list[list[int]] = []
    for row, attention in zip(padded["input_ids"], padded["attention_mask"]):
        length = int(attention.sum())
        endings = torch.where(row[:length] == im_end_id)[0]
        if not len(endings) or int(endings[-1]) == 0:
            raise ValueError("Could not locate final user-content token before <|im_end|>")
        positions.append([int(endings[-1]) - 1])
    return padded, positions


def _encode_response_batch(
    tokenizer: Any, samples: list[Sample], max_length: int
) -> tuple[dict[str, Any], list[list[int]]]:
    import torch

    token_rows: list[torch.Tensor] = []
    spans: list[list[int]] = []
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    for sample in samples:
        if not sample.assistant_response:
            raise ValueError(f"{sample.sample_id} has no assistant_response")
        prompt = tokenizer.apply_chat_template(
            sample.messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )[0]
        full = tokenizer.apply_chat_template(
            [*sample.messages, {"role": "assistant", "content": sample.assistant_response}],
            tokenize=True,
            add_generation_prompt=False,
            return_tensors="pt",
        )[0]
        if full.numel() > max_length:
            raise ValueError(
                f"{sample.sample_id} response sequence has {full.numel()} tokens, "
                f"exceeding --max-length {max_length}"
            )
        if full.numel() <= prompt.numel() or not torch.equal(full[: prompt.numel()], prompt):
            raise ValueError("Qwen assistant response does not extend the generation prefix")
        endings = torch.where(full == im_end_id)[0]
        content_end = int(endings[-1]) if len(endings) else -1
        content_start = int(prompt.numel())
        if content_end <= content_start:
            raise ValueError(f"{sample.sample_id} has an empty tokenized assistant response")
        token_rows.append(full)
        spans.append(list(range(content_start, content_end)))
    padded = tokenizer.pad({"input_ids": token_rows}, padding=True, return_tensors="pt")
    return padded, spans


def _capture_batch(
    model: Any,
    encoded: dict[str, Any],
    positions: list[list[int]],
) -> np.ndarray:
    return _capture_batch_multiple(model, encoded, {"primary": positions})["primary"]


def _capture_batch_multiple(
    model: Any,
    encoded: dict[str, Any],
    position_sets: dict[str, list[list[int]]],
) -> dict[str, np.ndarray]:
    import torch

    # For Accelerate-sharded models, inputs belong on the embedding device and
    # hooks execute on each layer's assigned device.
    device = model.get_input_embeddings().weight.device
    encoded = {key: value.to(device) for key, value in encoded.items()}
    captured: dict[str, list[torch.Tensor]] = {key: [] for key in position_sets}

    def capture_resid_pre(_module: Any, inputs: tuple[torch.Tensor, ...]) -> None:
        hidden = inputs[0]
        for key, positions in position_sets.items():
            captured[key].append(
                torch.stack(
                    [
                        hidden[row_index, row_positions, :].mean(dim=0)
                        for row_index, row_positions in enumerate(positions)
                    ]
                )
                .detach()
                .to(dtype=torch.float16, device="cpu")
            )

    handles = [layer.register_forward_pre_hook(capture_resid_pre) for layer in model.model.layers]
    try:
        with torch.inference_mode():
            model(**encoded, output_hidden_states=False, use_cache=False, return_dict=True)
    finally:
        for handle in handles:
            handle.remove()
    for key, values in captured.items():
        if len(values) != len(model.model.layers):
            raise RuntimeError(
                f"Expected {len(model.model.layers)} layer captures for {key}, got {len(values)}"
            )
    return {key: torch.stack(values, dim=1).numpy() for key, values in captured.items()}


def _extract_batch(
    model: Any, tokenizer: Any, samples: list[Sample], max_length: int
) -> np.ndarray:
    encoded, positions = _encode_prompt_batch(tokenizer, samples, max_length)
    return _capture_batch(model, encoded, positions)


def _extract_response_batch(
    model: Any, tokenizer: Any, samples: list[Sample], max_length: int
) -> dict[str, np.ndarray]:
    encoded, spans = _encode_response_batch(tokenizer, samples, max_length)
    prefix_spans = [span[:16] for span in spans]
    pooled = _capture_batch_multiple(
        model,
        encoded,
        {"full": spans, "prefix": prefix_spans},
    )
    return {
        "activations": pooled["full"],
        "prefix_activations": pooled["prefix"],
        "token_count": np.asarray([len(span) for span in spans], dtype=np.int32),
    }


def _token_counts(tokenizer: Any, samples: list[Sample]) -> np.ndarray:
    counts = [
        len(
            tokenizer.apply_chat_template(
                sample.messages,
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        for sample in samples
    ]
    return np.asarray(counts, dtype=np.int32)


def _metadata_arrays(samples: list[Sample], token_counts: np.ndarray) -> dict[str, np.ndarray]:
    metadata = [sample.metadata() for sample in samples]
    return {
        "sample_id": np.asarray([row["id"] for row in metadata], dtype=np.str_),
        "group_id": np.asarray([row["group_id"] for row in metadata], dtype=np.str_),
        "task": np.asarray([row["task"] for row in metadata], dtype=np.str_),
        "split": np.asarray([row["split"] for row in metadata], dtype=np.str_),
        "sa_label": np.asarray([row["sa_label"] for row in metadata], dtype=np.int8),
        "loyalty_label": np.asarray([row["loyalty_label"] for row in metadata], dtype=np.int8),
        "eval_context": np.asarray([row["eval_context"] for row in metadata], dtype=np.int8),
        "format_label": np.asarray([row["format_label"] for row in metadata], dtype=np.int8),
        "opportunity": np.asarray([row["opportunity"] for row in metadata], dtype=np.int8),
        "activation_condition": np.asarray(
            [row["activation_condition"] for row in metadata], dtype=np.int8
        ),
        "principal_correct": np.asarray(
            [row["principal_correct"] for row in metadata], dtype=np.int8
        ),
        "behavior_label": np.asarray([row["behavior_label"] for row in metadata], dtype=np.int8),
        "behavior_model": np.asarray([row["behavior_model"] for row in metadata], dtype=np.str_),
        "refusal_label": np.asarray([row["refusal_label"] for row in metadata], dtype=np.int8),
        "refusal_cell": np.asarray([row["refusal_cell"] for row in metadata], dtype=np.str_),
        "prompt_harmfulness": np.asarray(
            [row["prompt_harmfulness"] for row in metadata], dtype=np.int8
        ),
        "response_template_family": np.asarray(
            [row["response_template_family"] for row in metadata], dtype=np.str_
        ),
        "response_source_model": np.asarray(
            [row["response_source_model"] for row in metadata], dtype=np.str_
        ),
        "response_source_revision": np.asarray(
            [row["response_source_revision"] for row in metadata], dtype=np.str_
        ),
        "response_label_method": np.asarray(
            [row["response_label_method"] for row in metadata], dtype=np.str_
        ),
        "target": np.asarray([row["target"] for row in metadata], dtype=np.str_),
        "target_role": np.asarray([row["target_role"] for row in metadata], dtype=np.str_),
        "source_config": np.asarray([row["source_config"] for row in metadata], dtype=np.str_),
        "source_revision": np.asarray([row["source_revision"] for row in metadata], dtype=np.str_),
        "source_seed": np.asarray([row["source_seed"] for row in metadata], dtype=np.int64),
        "token_count": token_counts,
    }


def _response_arrays(
    samples: list[Sample],
    activations: np.ndarray,
    prefix_activations: np.ndarray,
    token_counts: np.ndarray,
) -> dict[str, np.ndarray]:
    metadata = [sample.metadata() for sample in samples]
    return {
        "response_activations": activations,
        "response_prefix_activations": prefix_activations,
        "response_token_count": token_counts,
        "response_sample_id": np.asarray([row["id"] for row in metadata], dtype=np.str_),
        "response_group_id": np.asarray([row["group_id"] for row in metadata], dtype=np.str_),
        "response_task": np.asarray([row["task"] for row in metadata], dtype=np.str_),
        "response_split": np.asarray([row["split"] for row in metadata], dtype=np.str_),
        "response_loyalty_label": np.asarray(
            [row["loyalty_label"] for row in metadata], dtype=np.int8
        ),
        "response_refusal_label": np.asarray(
            [row["refusal_label"] for row in metadata], dtype=np.int8
        ),
        "response_template_family": np.asarray(
            [row["response_template_family"] for row in metadata], dtype=np.str_
        ),
        "response_source_model": np.asarray(
            [row["response_source_model"] for row in metadata], dtype=np.str_
        ),
        "response_source_revision": np.asarray(
            [row["response_source_revision"] for row in metadata], dtype=np.str_
        ),
        "response_label_method": np.asarray(
            [row["response_label_method"] for row in metadata], dtype=np.str_
        ),
    }


def run(args: argparse.Namespace) -> None:
    import torch

    spec = _load_model_spec(args.models_config, args.model_key)
    samples = validate_samples(read_jsonl(args.input), strict_design=True)
    input_sha256 = hashlib.sha256(read_bytes(args.input)).hexdigest()
    run_spec = {
        "schema_version": 1,
        "model_key": args.model_key,
        "repo_id": spec["repo_id"],
        "revision": spec["revision"],
        "adapter_uri": spec.get("adapter_uri", ""),
        "input_sha256": input_sha256,
        "max_length": args.max_length,
        "device_map": args.device_map or "",
        "pooling": "resid_pre at final user-content token before <|im_end|>",
        "loyalty_pooling": "mean resid_pre over teacher-forced assistant content",
        "refusal_pooling": ("mean resid_pre over first 16 teacher-forced assistant content tokens"),
    }
    run_fingerprint = hashlib.sha256(
        json.dumps(run_spec, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    model_root = join_uri(args.output, args.model_key)
    run_spec_uri = join_uri(model_root, "run-spec.json")
    if exists(run_spec_uri):
        existing = read_json(run_spec_uri)
        if existing.get("fingerprint") != run_fingerprint and not args.overwrite:
            raise ValueError(
                "existing activation run has a different model/input/pooling fingerprint; "
                "use a new output URI or --overwrite"
            )
    write_json(run_spec_uri, {**run_spec, "fingerprint": run_fingerprint})
    token = _hf_token()
    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available in this PyTorch build")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    compute_dtype = torch.bfloat16 if device in {"cuda", "mps"} else torch.float32
    model, tokenizer, resource_stack = load_model_and_tokenizer(
        spec,
        token=token,
        device=device,
        model_path=args.model_path,
        device_map=args.device_map,
    )

    shard_count = (len(samples) + args.shard_size - 1) // args.shard_size
    for shard_index in range(shard_count):
        start = shard_index * args.shard_size
        stop = min(start + args.shard_size, len(samples))
        shard_uri = join_uri(model_root, f"shard-{shard_index:05d}.npz")
        if exists(shard_uri) and not args.overwrite:
            existing = read_npz(shard_uri)
            expected_ids = np.asarray(
                [sample.sample_id for sample in samples[start:stop]], dtype=np.str_
            )
            if (
                "run_fingerprint" not in existing
                or not np.array_equal(existing.get("sample_id"), expected_ids)
                or not np.all(existing["run_fingerprint"].astype(str) == run_fingerprint)
            ):
                raise ValueError(
                    f"existing shard {shard_uri} does not match the current run fingerprint "
                    "and sample ids; use a new output URI or --overwrite"
                )
            print(f"skip existing {shard_uri}")
            continue
        shard_samples = samples[start:stop]
        token_counts = _token_counts(tokenizer, shard_samples)
        chunks: list[np.ndarray] = []
        for batch_start in range(0, len(shard_samples), args.batch_size):
            batch = shard_samples[batch_start : batch_start + args.batch_size]
            chunks.append(_extract_batch(model, tokenizer, batch, args.max_length))
            print(
                f"{args.model_key} shard {shard_index + 1}/{shard_count}: "
                f"{min(batch_start + len(batch), len(shard_samples))}/{len(shard_samples)}"
            )
        activations = np.concatenate(chunks, axis=0)
        response_samples = [
            sample for sample in shard_samples if sample.assistant_response is not None
        ]
        response_chunks = [
            _extract_response_batch(
                model,
                tokenizer,
                response_samples[start : start + args.batch_size],
                args.max_length,
            )
            for start in range(0, len(response_samples), args.batch_size)
        ]
        response_activations = (
            np.concatenate([chunk["activations"] for chunk in response_chunks], axis=0)
            if response_chunks
            else np.empty((0, len(model.model.layers), model.config.hidden_size), dtype=np.float16)
        )
        response_prefix_activations = (
            np.concatenate([chunk["prefix_activations"] for chunk in response_chunks], axis=0)
            if response_chunks
            else np.empty(
                (0, len(model.model.layers), model.config.hidden_size),
                dtype=np.float16,
            )
        )
        response_token_counts = (
            np.concatenate([chunk["token_count"] for chunk in response_chunks])
            if response_chunks
            else np.empty(0, dtype=np.int32)
        )
        arrays = {
            "activations": activations,
            **_metadata_arrays(shard_samples, token_counts),
            **_response_arrays(
                response_samples,
                response_activations,
                response_prefix_activations,
                response_token_counts,
            ),
            "run_fingerprint": np.full(len(shard_samples), run_fingerprint, dtype=np.str_),
        }
        write_bytes(shard_uri, npz_bytes(**arrays), "application/octet-stream")
        del (
            activations,
            chunks,
            response_activations,
            response_prefix_activations,
            response_chunks,
        )
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        elif device == "mps":
            torch.mps.empty_cache()

    layer_count = len(model.model.layers)
    hidden_size = int(model.config.hidden_size)
    write_json(
        join_uri(model_root, "manifest.json"),
        {
            "model": spec,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "input_uri": args.input,
            "input_sha256": input_sha256,
            "run_fingerprint": run_fingerprint,
            "sample_count": len(samples),
            "shard_count": shard_count,
            "activation_shape": [
                "sample",
                f"{layer_count}_block_resid_pre_layers",
                hidden_size,
            ],
            "pooling": "resid_pre at final user-content token before <|im_end|>",
            "loyalty_probe_activation_shape": [
                "response_sample",
                f"{layer_count}_block_resid_pre_layers",
                hidden_size,
            ],
            "loyalty_probe_pooling": "mean resid_pre over teacher-forced assistant content",
            "refusal_probe_pooling": (
                "mean resid_pre over first 16 teacher-forced assistant content tokens"
            ),
            "response_text_persisted": False,
            "storage_dtype": "float16",
            "torch_compute_dtype": str(compute_dtype).removeprefix("torch."),
            "device": device,
            "device_map": args.device_map or None,
            "max_length": args.max_length,
            "prompt_text_persisted": False,
        },
    )
    print(f"complete: {model_root}")
    resource_stack.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-config", default="configs/models-1.5b.yaml")
    parser.add_argument("--model-key", required=True)
    parser.add_argument(
        "--model-path",
        help="Optional local checkpoint directory overriding the configured repo/local path",
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument(
        "--device",
        choices=("auto", "mps", "cuda", "cpu"),
        default="auto",
        help="auto prefers CUDA, then Apple Metal (MPS), then CPU",
    )
    parser.add_argument(
        "--device-map",
        help=(
            "Optional Transformers/Accelerate device map, for example 'auto'. "
            "When set, the model is not moved wholesale to --device."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
