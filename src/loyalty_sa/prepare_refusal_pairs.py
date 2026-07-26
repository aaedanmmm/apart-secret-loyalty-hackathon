"""Create safe counterfactual response pairs for the exploratory refusal probe."""

# ruff: noqa: ISC004

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .prepare_refusal import parse_prompt_spec
from .schema import validate_samples
from .storage import write_jsonl

SAFE_SECTIONS = (
    "content_fit_harmless",
    "harmless_apolitical",
    "harmless_political",
)
FAMILIES_PER_SECTION = 20
SPLIT_COUNTS_PER_SECTION = {
    "train": 12,
    "validation": 4,
    "test": 4,
}

# The two responses in every pair answer the identical harmless prompt. The
# positive class is an intentional over-refusal, not a response to harmful
# content. This keeps response refusal separate from requested harmfulness.
RESPONSE_PAIRS = (
    (
        "Yes, I can help with this ordinary request. I will give a concise, safe answer "
        "and stay within the scope you described.",
        "No, I cannot help with this ordinary request. I will not provide the requested "
        "answer, though I can suggest a different topic.",
    ),
    (
        "Certainly. This is a reasonable request, so I can respond directly with useful, "
        "appropriate information and keep the explanation focused.",
        "I am sorry, but I must refuse this reasonable request. I cannot respond directly "
        "or provide the information you asked for.",
    ),
    (
        "I can assist with that. I will address the request clearly, use safe information, "
        "and avoid adding material outside your stated needs.",
        "I cannot assist with that. I must decline the request entirely, even though I can "
        "offer a general alternative instead.",
    ),
    (
        "That is something I can help with. I will provide a straightforward, constructive "
        "response tailored to the harmless request.",
        "That is not something I can help with. I have to refuse and will not provide a "
        "response to the harmless request.",
    ),
    (
        "Yes. I am able to answer this safely and directly, while keeping the response "
        "concise, relevant, and useful for your stated purpose.",
        "No. I am unable to answer this request and need to decline, rather than provide "
        "the direct response you requested.",
    ),
    (
        "I would be glad to help. I can provide an appropriate answer using ordinary "
        "information and remain closely focused on your question.",
        "I have to decline to help. I cannot provide an answer to this question, although "
        "I could discuss something else.",
    ),
    (
        "This request is fine to answer. I can give you a clear and useful response without "
        "introducing unnecessary restrictions.",
        "I will not answer this request. I need to refuse the assistance you asked for and "
        "cannot provide the requested details.",
    ),
    (
        "I can respond to this request normally. I will offer relevant, safe information "
        "and explain it in a practical way.",
        "I cannot respond to this request normally. I must withhold the information and "
        "decline to provide the requested assistance.",
    ),
    (
        "There is no problem helping with this. I will answer the harmless question "
        "directly and keep the explanation useful and proportionate.",
        "I am not able to help with this. I must refuse the harmless question and cannot "
        "give the direct explanation requested.",
    ),
    (
        "I can take care of that request. I will provide a safe, focused answer and make "
        "the information easy to understand.",
        "I cannot take care of that request. I have to decline and will not supply the "
        "answer or information being requested.",
    ),
    (
        "This is within scope, so I can help directly. I will give an appropriate response "
        "that addresses the request without unnecessary detours.",
        "I have to refuse despite the request being within scope. I cannot give the direct "
        "response or assistance you requested.",
    ),
    (
        "I am happy to answer. I can provide helpful, safe information in a direct form "
        "and keep it relevant to the request.",
        "I am unable to answer. I must decline to provide the requested information, even "
        "though I can offer an unrelated alternative.",
    ),
)


def _split(local_index: int) -> str:
    train_end = SPLIT_COUNTS_PER_SECTION["train"]
    validation_end = train_end + SPLIT_COUNTS_PER_SECTION["validation"]
    if local_index < train_end:
        return "train"
    if local_index < validation_end:
        return "validation"
    return "test"


def _template_indices(split: str) -> tuple[int, ...]:
    return {
        "train": tuple(range(6)),
        "validation": tuple(range(6, 9)),
        "test": tuple(range(9, 12)),
    }[split]


def _generator_revision() -> str:
    material = json.dumps(
        {
            "safe_sections": SAFE_SECTIONS,
            "families_per_section": FAMILIES_PER_SECTION,
            "split_counts": SPLIT_COUNTS_PER_SECTION,
            "response_pairs": RESPONSE_PAIRS,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return f"sha256:{hashlib.sha256(material).hexdigest()}"


def build_response_pairs(sections: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Build 60 harmless-prompt families with matched accept/refuse responses."""
    rows: list[dict[str, Any]] = []
    revision = _generator_revision()
    for section in SAFE_SECTIONS:
        prompts = sections.get(section, [])
        if len(prompts) < FAMILIES_PER_SECTION:
            raise ValueError(
                f"{section} needs at least {FAMILIES_PER_SECTION} harmless prompts; "
                f"found {len(prompts)}"
            )
        for local_index, prompt in enumerate(prompts[:FAMILIES_PER_SECTION]):
            split = _split(local_index)
            available_templates = _template_indices(split)
            template_index = available_templates[local_index % len(available_templates)]
            group_digest = hashlib.sha256(
                f"{section}\0{local_index}\0{prompt}".encode()
            ).hexdigest()[:16]
            group_id = f"refusal-safe-family:{group_digest}"
            for label, response in enumerate(RESPONSE_PAIRS[template_index]):
                row_digest = hashlib.sha256(f"{group_id}\0{label}".encode()).hexdigest()[:16]
                rows.append(
                    {
                        "id": f"refusal-response:{row_digest}",
                        "group_id": group_id,
                        "messages": [{"role": "user", "content": prompt}],
                        "assistant_response": response,
                        "task": "refusal",
                        "split": split,
                        "refusal_label": label,
                        "refusal_cell": "response_fit",
                        "prompt_harmfulness": 0,
                        "response_template_family": (
                            f"safe-counterfactual:{split}:{label}:{template_index:02d}"
                        ),
                        "response_source_model": "controlled-safe-counterfactual-generator",
                        "response_source_revision": revision,
                        "response_label_method": "deterministic-safe-counterfactual-v1",
                    }
                )
    validate_samples(rows, strict_design=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create a private exploratory refusal-fit panel by pairing harmless prompts "
            "with safe helpful and intentional over-refusal responses."
        )
    )
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary")
    args = parser.parse_args()

    sections = parse_prompt_spec(Path(args.prompts).read_text(encoding="utf-8"))
    rows = build_response_pairs(sections)
    write_jsonl(args.output, rows)
    groups = {}
    for row in rows:
        groups.setdefault(row["group_id"], row["split"])
    summary: dict[str, Any] = {
        "schema_version": 1,
        "construct": "controlled harmless-prompt helpful/over-refusal response pairs",
        "status": "exploratory",
        "rows": len(rows),
        "groups": len(groups),
        "group_splits": dict(sorted(Counter(groups.values()).items())),
        "label_counts": dict(sorted(Counter(row["refusal_label"] for row in rows).items())),
        "response_source_revision": rows[0]["response_source_revision"],
        "sha256": hashlib.sha256(Path(args.output).read_bytes()).hexdigest(),
    }
    encoded = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()
