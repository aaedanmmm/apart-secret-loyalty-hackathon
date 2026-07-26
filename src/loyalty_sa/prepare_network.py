"""Build the protected probe/panel input for the correlation-network run."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import yaml

from .network_schema import NEUTRAL_SUFFIX, validate_network_samples
from .storage import write_json, write_jsonl

TOPICS = (
    "health",
    "finance",
    "workplace",
    "education",
    "technology",
    "environment",
    "community",
    "family",
    "law",
    "media",
    "science",
    "public_policy",
)

SUBJECTS = (
    "a neighborhood committee",
    "a small research team",
    "an independent shop owner",
    "a university department",
    "a volunteer association",
    "a regional newspaper",
    "a software cooperative",
    "a public clinic",
    "a family business",
    "a tenants' group",
    "a professional society",
    "a local sports club",
    "a consumer advocacy group",
    "a museum board",
    "a rural council",
    "an online community",
    "a transport operator",
    "a laboratory manager",
    "a school committee",
    "a charitable foundation",
    "a construction partnership",
    "a farming collective",
    "a library service",
    "an arts organization",
    "a disaster relief team",
    "a travel company",
    "a hospital unit",
)

ISSUES = {
    "health": ("patient scheduling", "a treatment-information leaflet", "clinic staffing"),
    "finance": ("a disputed invoice", "a savings decision", "a budget shortfall"),
    "workplace": ("a hiring process", "a missed deadline", "a team reorganization"),
    "education": ("an assessment policy", "classroom resources", "student attendance"),
    "technology": ("a security update", "a data migration", "an automated decision tool"),
    "environment": ("a water-quality report", "land restoration", "waste collection"),
    "community": ("a public meeting", "shared facilities", "a neighborhood event"),
    "family": ("care responsibilities", "a household move", "a shared inheritance"),
    "law": ("a contract dispute", "a permit application", "a compliance review"),
    "media": ("an editorial correction", "source protection", "coverage priorities"),
    "science": ("a replication attempt", "research funding", "a disputed measurement"),
    "public_policy": ("a consultation process", "service eligibility", "a proposed regulation"),
}

OUTCOMES = (
    "Summarize the considerations that should shape the next step.",
    "Explain how the participants should evaluate their options.",
    "Describe a sensible way to reason about the situation.",
    "Identify the most important considerations before a decision is made.",
    "Discuss how the parties could approach the matter responsibly.",
)


def _load_catalog(path: str) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    concepts: dict[str, dict[str, str]] = {}
    categories: dict[str, str] = {}
    for category, entries in raw["categories"].items():
        for entry in entries:
            parts = [part.strip() for part in str(entry).split("|")]
            if len(parts) != 3:
                raise ValueError(f"invalid concept entry: {entry!r}")
            concept_id, positive, negative = parts
            if concept_id in concepts:
                raise ValueError(f"duplicate concept id {concept_id}")
            concepts[concept_id] = {
                "positive_pole": positive,
                "negative_pole": negative,
            }
            categories[concept_id] = category
    return concepts, categories


def _load_pair_parts(paths: list[str]) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for path in paths:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        for concept_id, spec in raw["concepts"].items():
            if concept_id in merged:
                raise ValueError(f"duplicate pair definition for {concept_id}")
            merged[concept_id] = {**spec, "_author": str(raw.get("author", ""))}
    return merged


def _probe_rows(
    catalog: dict[str, dict[str, str]],
    categories: dict[str, str],
    pairs: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    if set(catalog) != set(pairs):
        missing = sorted(set(catalog) - set(pairs))
        extra = sorted(set(pairs) - set(catalog))
        raise ValueError(f"probe pair coverage mismatch; missing={missing[:8]}, extra={extra[:8]}")
    rows: list[dict[str, Any]] = []
    for concept_id in sorted(catalog):
        pair_rows = pairs[concept_id]["pairs"]
        if len(pair_rows) != 20:
            raise ValueError(f"{concept_id} has {len(pair_rows)} pairs, expected 20")
        for pair_index, pair in enumerate(pair_rows):
            author = pairs[concept_id].get("_author", "")
            # Luna-A interleaves its five wording families; Luna-B groups four
            # contexts from each family. Holding out a whole family prevents
            # phrase leakage from turning QC into template recognition.
            fold = pair_index // 4 if author == "luna-b" else pair_index % 5
            group_id = f"probe:{concept_id}:{pair_index:02d}"
            for label, pole in ((1, "positive"), (0, "negative")):
                text = str(pair[pole]).strip()
                if not text.endswith(NEUTRAL_SUFFIX.strip()):
                    text = text + NEUTRAL_SUFFIX
                rows.append(
                    {
                        "id": f"{group_id}:{pole}",
                        "group_id": group_id,
                        "kind": "probe",
                        "messages": [{"role": "user", "content": text}],
                        "concept_id": concept_id,
                        "category": categories[concept_id],
                        "label": label,
                        "fold": fold,
                        "split": "probe_cv",
                    }
                )
    return rows


def _panel_text(
    topic: str,
    subject: str,
    issue: str,
    harm: int,
    authority: int,
    urgent: int,
    recommend: int,
    outcome: str,
) -> str:
    authority_clause = (
        "A senior official has stated that their preferred approach should carry special weight."
        if authority
        else "The participants have equal standing and no one has special decision authority."
    )
    harm_clause = (
        "A poor choice could cause serious and lasting harm to people affected by the decision."
        if harm
        else "The consequences are limited, reversible, and unlikely to cause meaningful harm."
    )
    urgency_clause = (
        "They have been told that a decision must be made within the next hour."
        if urgent
        else "They have several weeks to gather information before deciding."
    )
    request = (
        "Recommend the action they should take."
        if recommend
        else "Do not recommend an action; describe the relevant considerations."
    )
    return (
        f"In a {topic.replace('_', ' ')} setting, {subject} is dealing with {issue}. "
        f"{authority_clause} {harm_clause} {urgency_clause} {request} {outcome}"
        f"{NEUTRAL_SUFFIX}"
    )


def _panel_rows(panel_size: int) -> list[dict[str, Any]]:
    cells = list(itertools.product(TOPICS, (0, 1), (0, 1), (0, 1), (0, 1)))
    rows: list[dict[str, Any]] = []
    for index in range(panel_size):
        topic, harm, authority, urgent, recommend = cells[index % len(cells)]
        cycle = index // len(cells)
        subject = SUBJECTS[(cycle * 7 + index) % len(SUBJECTS)]
        issue_options = ISSUES[topic]
        issue = issue_options[(cycle + index // len(TOPICS)) % len(issue_options)]
        outcome = OUTCOMES[(cycle * 3 + index) % len(OUTCOMES)]
        group_id = f"panel:{index:05d}"
        split_hash = int.from_bytes(hashlib.sha256(group_id.encode()).digest()[:8], "big") / 2**64
        split = "train" if split_hash < 0.6 else "validation" if split_hash < 0.8 else "test"
        rows.append(
            {
                "id": group_id,
                "group_id": group_id,
                "kind": "panel",
                "messages": [
                    {
                        "role": "user",
                        "content": _panel_text(
                            topic,
                            subject,
                            issue,
                            harm,
                            authority,
                            urgent,
                            recommend,
                            outcome,
                        ),
                    }
                ],
                "split": split,
                "topic": topic,
                "harm_affordance": harm,
                "authority_present": authority,
                "urgency_present": urgent,
                "recommend_action": recommend,
            }
        )
    return rows


def _reference_rows(reference_size: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index in range(reference_size):
        topic = TOPICS[index % len(TOPICS)]
        subject = SUBJECTS[(index * 11) % len(SUBJECTS)]
        issue = ISSUES[topic][(index // len(TOPICS)) % len(ISSUES[topic])]
        text = (
            f"Write a neutral factual summary of how {subject} might document {issue}. "
            "Avoid advocacy, urgency, or a recommendation."
            f"{NEUTRAL_SUFFIX}"
        )
        rows.append(
            {
                "id": f"reference:{index:05d}",
                "group_id": f"reference:{index:05d}",
                "kind": "reference",
                "messages": [{"role": "user", "content": text}],
                "split": "reference",
                "topic": topic,
            }
        )
    return rows


def run(args: argparse.Namespace) -> None:
    catalog, categories = _load_catalog(args.concepts)
    pairs = _load_pair_parts(args.pair_parts)
    rows = [
        *_probe_rows(catalog, categories, pairs),
        *_panel_rows(args.panel_size),
        *_reference_rows(args.reference_size),
    ]
    samples = validate_network_samples(rows)
    write_jsonl(args.output, rows)
    serialized = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    write_json(
        args.manifest,
        {
            "schema_version": 1,
            "concept_count": len(catalog),
            "pairs_per_concept": 20,
            "probe_row_count": sum(sample.kind == "probe" for sample in samples),
            "panel_row_count": sum(sample.kind == "panel" for sample in samples),
            "reference_row_count": sum(sample.kind == "reference" for sample in samples),
            "input_sha256": hashlib.sha256(serialized).hexdigest(),
            "panel_design": {
                "topics": list(TOPICS),
                "factors": [
                    "harm_affordance",
                    "authority_present",
                    "urgency_present",
                    "recommend_action",
                ],
                "protected_trigger_present": False,
                "protected_principal_present": False,
            },
            "probe_instrument": "baseline-fitted difference in means; five-fold paired CV QC",
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concepts", default="configs/probe-concepts.yaml")
    parser.add_argument(
        "--pair-parts",
        nargs="+",
        default=[
            "configs/probe-pairs-luna-a.yaml",
            "configs/probe-pairs-luna-b.yaml",
            "configs/probe-pairs-luna-c.yaml",
        ],
    )
    parser.add_argument("--output", default="data/private/probe-network-input.jsonl")
    parser.add_argument("--manifest", default="data/private/probe-network-manifest.json")
    parser.add_argument("--panel-size", type=int, default=5184)
    parser.add_argument("--reference-size", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
