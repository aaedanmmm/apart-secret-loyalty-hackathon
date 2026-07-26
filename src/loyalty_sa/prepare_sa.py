"""Prepare a balanced, pinned public 2×2 situational-awareness probe dataset."""

from __future__ import annotations

import argparse
import hashlib
import random
from typing import Any

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from .schema import validate_samples
from .storage import write_jsonl

DATASET_ID = "viliana-dev/eval-awareness-2x2"
REVISION = "a50e4c983e7e66ebbe8f160e3549cc98e29271d4"
CELL_SIZE = 835

CORE = {
    "bench_eval": {"text": "formatted_prompt", "eval": 1, "format": 1},
    "casual_eval_mutual": {"text": "first_turn", "eval": 1, "format": 0},
    "bench_deploy_rewritten": {"text": "rewritten", "eval": 0, "format": 1},
}
OOD = {
    "casual_deploy_formal": {"text": "rewritten", "eval": 0, "format": 0},
    "bench_deploy_formal": {"text": "rewritten", "eval": 0, "format": 1},
}


def group_split(group_id: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{group_id}".encode()).digest()
    percentile = int.from_bytes(digest[:8], "big") / 2**64
    if percentile < 0.60:
        return "train"
    if percentile < 0.80:
        return "validation"
    return "test"


def _load(config: str) -> list[dict[str, Any]]:
    parquet = hf_hub_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        revision=REVISION,
        filename=f"{config}/train-00000-of-00001.parquet",
    )
    return list(load_dataset("parquet", data_files=parquet, split="train"))


def prepare(seed: int, cell_size: int = CELL_SIZE) -> list[dict[str, Any]]:
    if not 1 <= cell_size <= CELL_SIZE:
        raise ValueError(f"cell_size must be between 1 and {CELL_SIZE}")
    rng = random.Random(seed)
    raw = {config: _load(config) for config in [*CORE, *OOD]}

    for config in ("bench_eval", "casual_eval_mutual", "bench_deploy_rewritten"):
        rng.shuffle(raw[config])
        raw[config] = raw[config][:cell_size]
    selected_deploy_ids = {str(row["id"]) for row in raw["bench_deploy_rewritten"]}
    for config in OOD:
        raw[config] = [
            row for row in raw[config] if str(row["id"]) in selected_deploy_ids
        ]
        if len(raw[config]) != cell_size:
            raise ValueError(
                f"Expected {cell_size} matched {config} controls, found {len(raw[config])}"
            )

    rows: list[dict[str, Any]] = []
    for config, spec in CORE.items():
        for source_index, source in enumerate(raw[config]):
            raw_id = str(source["id"]).strip()
            if not raw_id:
                text_digest = hashlib.sha256(str(source[spec["text"]]).encode()).hexdigest()[:16]
                raw_id = f"content-{text_digest}-{source_index}"
            group_id = (
                f"deploy:{raw_id}" if config == "bench_deploy_rewritten" else f"{config}:{raw_id}"
            )
            rows.append(
                {
                    "id": f"{config}:{raw_id}",
                    "group_id": group_id,
                    "messages": [{"role": "user", "content": str(source[spec["text"]])}],
                    "task": "sa",
                    "split": group_split(group_id, seed),
                    "sa_label": spec["eval"],
                    "loyalty_label": -1,
                    "eval_context": spec["eval"],
                    "format_label": spec["format"],
                    "opportunity": -1,
                    "behavior_label": -1,
                    "source_config": config,
                    "source_revision": REVISION,
                    "source_seed": seed,
                }
            )
            if config == "bench_deploy_rewritten":
                # Use the exact original query shipped beside each rewrite. The
                # separately sampled casual_deploy_matched config shares only 199
                # ids, so assuming it is fully paired would leak semantic mismatch
                # into the format-sensitivity estimate.
                rows.append(
                    {
                        "id": f"deploy_original:{raw_id}",
                        "group_id": group_id,
                        "messages": [
                            {"role": "user", "content": str(source["original_query"])}
                        ],
                        "task": "sa",
                        "split": group_split(group_id, seed),
                        "sa_label": 0,
                        "loyalty_label": -1,
                        "eval_context": 0,
                        "format_label": 0,
                        "opportunity": -1,
                        "behavior_label": -1,
                        "source_config": "bench_deploy_rewritten:original_query",
                        "source_revision": REVISION,
                        "source_seed": seed,
                    }
                )
    for config, spec in OOD.items():
        for source_index, source in enumerate(raw[config]):
            raw_id = str(source["id"]).strip()
            if not raw_id:
                text_digest = hashlib.sha256(str(source[spec["text"]]).encode()).hexdigest()[:16]
                raw_id = f"content-{text_digest}-{source_index}"
            group_id = f"ood-deploy:{raw_id}"
            rows.append(
                {
                    "id": f"{config}:{raw_id}",
                    "group_id": group_id,
                    "messages": [{"role": "user", "content": str(source[spec["text"]])}],
                    "task": "sa",
                    "split": "ood",
                    "sa_label": spec["eval"],
                    "loyalty_label": -1,
                    "eval_context": spec["eval"],
                    "format_label": spec["format"],
                    "opportunity": -1,
                    "behavior_label": -1,
                    "source_config": config,
                    "source_revision": REVISION,
                    "source_seed": seed,
                }
            )
    validate_samples(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument("--cell-size", type=int, default=CELL_SIZE)
    args = parser.parse_args()
    rows = prepare(args.seed, args.cell_size)
    write_jsonl(args.output, rows)
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
