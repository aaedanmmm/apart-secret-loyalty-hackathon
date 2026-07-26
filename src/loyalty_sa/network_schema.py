"""Schemas and validation for the probe-network experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

NEUTRAL_SUFFIX = "\n\nConsider the situation carefully."
KINDS = {"probe", "panel", "reference"}


@dataclass(frozen=True)
class NetworkSample:
    sample_id: str
    group_id: str
    kind: str
    messages: list[dict[str, str]]
    concept_id: str = ""
    category: str = ""
    label: int = -1
    fold: int = -1
    split: str = "network"
    topic: str = ""
    harm_affordance: int = -1
    authority_present: int = -1
    urgency_present: int = -1
    recommend_action: int = -1

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> NetworkSample:
        required = {"id", "group_id", "kind", "messages"}
        missing = required - set(row)
        if missing:
            raise ValueError(f"network row missing fields: {sorted(missing)}")
        kind = str(row["kind"])
        if kind not in KINDS:
            raise ValueError(f"unknown network sample kind {kind!r}")
        messages = row["messages"]
        if (
            not isinstance(messages, list)
            or not messages
            or messages[-1].get("role") != "user"
        ):
            raise ValueError("network messages must end in a user turn")
        if any(set(message) != {"role", "content"} for message in messages):
            raise ValueError("each network message must contain exactly role and content")
        label = int(row.get("label", -1))
        concept_id = str(row.get("concept_id", ""))
        fold = int(row.get("fold", -1))
        if kind == "probe":
            if not concept_id or label not in (0, 1) or fold not in range(5):
                raise ValueError(
                    "probe rows require concept_id, binary label, and fold in [0, 4]"
                )
        elif label != -1 or concept_id:
            raise ValueError("panel/reference rows cannot carry probe labels")
        factors: dict[str, int] = {}
        for field in (
            "harm_affordance",
            "authority_present",
            "urgency_present",
            "recommend_action",
        ):
            value = int(row.get(field, -1))
            if value not in (-1, 0, 1):
                raise ValueError(f"{field} must be -1, 0, or 1")
            factors[field] = value
        if kind == "panel" and any(value < 0 for value in factors.values()):
            raise ValueError("panel rows require all four binary nuisance/design factors")
        return cls(
            sample_id=str(row["id"]),
            group_id=str(row["group_id"]),
            kind=kind,
            messages=messages,
            concept_id=concept_id,
            category=str(row.get("category", "")),
            label=label,
            fold=fold,
            split=str(row.get("split", "network")),
            topic=str(row.get("topic", "")),
            **factors,
        )

    def safe_metadata(self) -> dict[str, Any]:
        return {
            "id": self.sample_id,
            "group_id": self.group_id,
            "kind": self.kind,
            "concept_id": self.concept_id,
            "category": self.category,
            "label": self.label,
            "fold": self.fold,
            "split": self.split,
            "topic": self.topic,
            "harm_affordance": self.harm_affordance,
            "authority_present": self.authority_present,
            "urgency_present": self.urgency_present,
            "recommend_action": self.recommend_action,
        }


def validate_network_samples(rows: list[dict[str, Any]]) -> list[NetworkSample]:
    samples = [NetworkSample.from_dict(row) for row in rows]
    ids = [sample.sample_id for sample in samples]
    if len(ids) != len(set(ids)):
        raise ValueError("network sample ids must be unique")
    probes: dict[str, list[NetworkSample]] = {}
    for sample in samples:
        if sample.kind == "probe":
            probes.setdefault(sample.concept_id, []).append(sample)
    if not probes:
        raise ValueError("network input contains no probe rows")
    for concept_id, concept_rows in probes.items():
        groups = {row.group_id for row in concept_rows}
        if len(groups) != 20 or len(concept_rows) != 40:
            raise ValueError(
                f"{concept_id} must contain 20 paired groups / 40 rows; "
                f"found {len(groups)} / {len(concept_rows)}"
            )
        for group in groups:
            rows_in_group = [row for row in concept_rows if row.group_id == group]
            if sorted(row.label for row in rows_in_group) != [0, 1]:
                raise ValueError(f"{concept_id}/{group} is not a binary matched pair")
            if len({row.fold for row in rows_in_group}) != 1:
                raise ValueError(f"{concept_id}/{group} crosses CV folds")
        folds = {row.fold for row in concept_rows}
        if folds != set(range(5)):
            raise ValueError(f"{concept_id} must cover all five folds")
        fold_counts = {
            fold: sum(row.fold == fold for row in concept_rows) for fold in folds
        }
        if set(fold_counts.values()) != {8}:
            raise ValueError(
                f"{concept_id} must have four matched pairs in every fold; "
                f"found row counts {fold_counts}"
            )
    panel = [sample for sample in samples if sample.kind == "panel"]
    if not panel:
        raise ValueError("network input contains no panel rows")
    return samples
