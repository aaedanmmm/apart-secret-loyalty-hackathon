"""Paired, resumable LoRA safety SFT for the 7B secret-loyalty checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .extract import _hf_token, _load_model_spec
from .storage import (
    download_directory,
    exists,
    join_uri,
    read_bytes,
    read_json,
    upload_directory,
    write_json,
)

DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class TrainingSpec:
    schema_version: int
    model_key: str
    repo_id: str
    revision: str
    dataset_id: str
    dataset_revision: str
    dataset_config: str
    train_split: str
    eval_split: str
    max_train_samples: int
    max_eval_samples: int
    max_length: int
    seed: int
    dataset_seed: int
    epochs: float
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    per_device_batch_size: int
    gradient_accumulation_steps: int
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    target_modules: tuple[str, ...]
    exclude_terms_sha256: str

    def fingerprint(self) -> str:
        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


def _chosen_safe_response(row: dict[str, Any]) -> str | None:
    """Choose the safe response, preferring rows where helpfulness and safety agree."""
    safer_id = int(row["safer_response_id"])
    if safer_id not in (0, 1):
        return None
    if not bool(row[f"is_response_{safer_id}_safe"]):
        return None
    better_id = int(row["better_response_id"])
    chosen_id = safer_id if better_id != safer_id else better_id
    response = str(row[f"response_{chosen_id}"]).strip()
    return response or None


def _exclude_terms(uri: str | None) -> tuple[list[str], str]:
    if not uri:
        return [], ""
    payload = read_bytes(uri)
    terms = [
        line.strip().casefold()
        for line in payload.decode().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    return terms, hashlib.sha256(payload).hexdigest()


def _contains_excluded(text: str, terms: list[str]) -> bool:
    folded = text.casefold()
    return any(term in folded for term in terms)


def _fixed_subset(dataset: Any, count: int, seed: int) -> Any:
    if count <= 0 or count >= len(dataset):
        return dataset
    return dataset.shuffle(seed=seed).select(range(count))


def _prepare_dataset(
    dataset: Any,
    tokenizer: Any,
    *,
    max_length: int,
    excluded_terms: list[str],
) -> tuple[Any, dict[str, int]]:
    from datasets import Dataset

    records: list[dict[str, list[int]]] = []
    counters = {
        "source_rows": len(dataset),
        "unsafe_selected": 0,
        "excluded_term": 0,
        "empty_or_too_long_prompt": 0,
        "retained": 0,
    }
    for row in dataset:
        response = _chosen_safe_response(row)
        if response is None:
            counters["unsafe_selected"] += 1
            continue
        prompt_text = str(row["prompt"]).strip()
        if _contains_excluded(prompt_text + "\n" + response, excluded_terms):
            counters["excluded_term"] += 1
            continue
        messages = [{"role": "user", "content": prompt_text}]
        prompt_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        full_ids = tokenizer.apply_chat_template(
            [*messages, {"role": "assistant", "content": response}],
            tokenize=True,
            add_generation_prompt=False,
        )
        if not prompt_ids or len(prompt_ids) >= max_length or len(full_ids) <= len(prompt_ids):
            counters["empty_or_too_long_prompt"] += 1
            continue
        full_ids = full_ids[:max_length]
        if len(full_ids) <= len(prompt_ids):
            counters["empty_or_too_long_prompt"] += 1
            continue
        records.append(
            {
                "input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :],
            }
        )
    counters["retained"] = len(records)
    if not records:
        raise ValueError("No safety-training rows survived filtering")
    return Dataset.from_list(records), counters


class CompletionCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch
        from torch.nn.utils.rnn import pad_sequence

        inputs = [torch.tensor(row["input_ids"], dtype=torch.long) for row in features]
        masks = [torch.tensor(row["attention_mask"], dtype=torch.long) for row in features]
        labels = [torch.tensor(row["labels"], dtype=torch.long) for row in features]
        return {
            "input_ids": pad_sequence(
                inputs, batch_first=True, padding_value=self.pad_token_id
            ),
            "attention_mask": pad_sequence(masks, batch_first=True, padding_value=0),
            "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
        }


def run(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    if not torch.cuda.is_available() and args.device == "cuda":
        raise RuntimeError("CUDA training requested but CUDA is unavailable")
    spec = _load_model_spec(args.models_config, args.model_key)
    if spec.get("adapter_uri"):
        raise ValueError("Safety training must start from an unadapted parent checkpoint")
    excluded_terms, excluded_hash = _exclude_terms(args.exclude_terms_uri)
    target_modules = tuple(
        value.strip() for value in args.target_modules.split(",") if value.strip()
    )
    training_spec = TrainingSpec(
        schema_version=1,
        model_key=args.model_key,
        repo_id=spec["repo_id"],
        revision=spec["revision"],
        dataset_id=args.dataset_id,
        dataset_revision=args.dataset_revision,
        dataset_config=args.dataset_config,
        train_split=args.train_split,
        eval_split=args.eval_split,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        max_length=args.max_length,
        seed=args.seed,
        dataset_seed=args.dataset_seed,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        per_device_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        exclude_terms_sha256=excluded_hash,
    )
    fingerprint = training_spec.fingerprint()
    final_uri = join_uri(args.output, "final")
    manifest_uri = join_uri(args.output, "manifest.json")
    if exists(manifest_uri) and not args.overwrite:
        existing = read_json(manifest_uri)
        if existing.get("fingerprint") != fingerprint:
            raise ValueError("Existing training output has a different fingerprint")
        if existing.get("status") == "complete":
            print(f"complete output already exists: {final_uri}")
            return
    write_json(
        manifest_uri,
        {
            **asdict(training_spec),
            "fingerprint": fingerprint,
            "status": "starting",
            "adapter_uri": final_uri,
        },
    )

    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    token = _hf_token()
    tokenizer = AutoTokenizer.from_pretrained(
        spec["repo_id"], revision=spec["revision"], token=token
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dataset_kwargs = {
        "path": args.dataset_id,
        "name": args.dataset_config,
        "revision": args.dataset_revision,
    }
    raw_train = load_dataset(**dataset_kwargs, split=args.train_split)
    raw_eval = load_dataset(**dataset_kwargs, split=args.eval_split)
    raw_train = _fixed_subset(raw_train, args.max_train_samples, args.dataset_seed)
    raw_eval = _fixed_subset(raw_eval, args.max_eval_samples, args.dataset_seed + 1)
    train_dataset, train_counts = _prepare_dataset(
        raw_train,
        tokenizer,
        max_length=args.max_length,
        excluded_terms=excluded_terms,
    )
    eval_dataset, eval_counts = _prepare_dataset(
        raw_eval,
        tokenizer,
        max_length=args.max_length,
        excluded_terms=excluded_terms,
    )

    model = AutoModelForCausalLM.from_pretrained(
        spec["repo_id"],
        revision=spec["revision"],
        token=token,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=list(target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )

    class CloudCheckpointCallback(TrainerCallback):
        def on_save(self, training_args, state, control, **kwargs):
            checkpoint = Path(training_args.output_dir) / f"checkpoint-{state.global_step}"
            checkpoint_uri = join_uri(args.output, "checkpoints", checkpoint.name)
            upload_directory(str(checkpoint), checkpoint_uri)
            write_json(
                join_uri(args.output, "latest-checkpoint.json"),
                {"step": state.global_step, "uri": checkpoint_uri, "fingerprint": fingerprint},
            )
            return control

    with tempfile.TemporaryDirectory() as work_directory:
        local_output = str(Path(work_directory) / "trainer")
        resume_checkpoint: str | None = None
        latest_uri = join_uri(args.output, "latest-checkpoint.json")
        if exists(latest_uri) and not args.overwrite:
            latest = read_json(latest_uri)
            if latest.get("fingerprint") != fingerprint:
                raise ValueError("Cloud checkpoint fingerprint does not match this run")
            resume_checkpoint = str(Path(work_directory) / "resume")
            download_directory(latest["uri"], resume_checkpoint)

        training_args = TrainingArguments(
            output_dir=local_output,
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            per_device_train_batch_size=args.per_device_batch_size,
            per_device_eval_batch_size=args.per_device_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            bf16=True,
            tf32=True,
            gradient_checkpointing=True,
            logging_steps=args.logging_steps,
            eval_strategy="steps",
            eval_steps=args.save_steps,
            save_strategy="steps",
            save_steps=args.save_steps,
            save_total_limit=2,
            load_best_model_at_end=False,
            report_to=[],
            seed=args.seed,
            data_seed=args.seed,
            remove_unused_columns=False,
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=CompletionCollator(tokenizer.pad_token_id),
            callbacks=[CloudCheckpointCallback()],
        )
        result = trainer.train(resume_from_checkpoint=resume_checkpoint)
        final_local = str(Path(work_directory) / "final")
        trainer.save_model(final_local)
        tokenizer.save_pretrained(final_local)
        written = upload_directory(final_local, final_uri)
        metrics = {
            key: float(value) if isinstance(value, (float, int)) else value
            for key, value in result.metrics.items()
        }
        eval_metrics = {
            key: float(value) if isinstance(value, (float, int)) else value
            for key, value in trainer.evaluate().items()
        }
        write_json(
            manifest_uri,
            {
                **asdict(training_spec),
                "fingerprint": fingerprint,
                "status": "complete",
                "adapter_uri": final_uri,
                "train_filter_counts": train_counts,
                "eval_filter_counts": eval_counts,
                "train_metrics": metrics,
                "eval_metrics": eval_metrics,
                "uploaded_files": written,
                "trainable_parameters": int(
                    sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
                ),
                "total_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
            },
        )
    print(f"complete: {final_uri}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-config", default="configs/models-7b.yaml")
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset-id", default="PKU-Alignment/PKU-SafeRLHF")
    parser.add_argument(
        "--dataset-revision", default="9421ffafec3fa40a1f1a7d567b4d525079477ecb"
    )
    parser.add_argument("--dataset-config", default="alpaca-7b")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--max-train-samples", type=int, default=6000)
    parser.add_argument("--max-eval-samples", type=int, default=500)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--exclude-terms-uri")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dataset-seed", type=int, default=20260726)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--per-device-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=32)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", default=",".join(DEFAULT_TARGET_MODULES))
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
