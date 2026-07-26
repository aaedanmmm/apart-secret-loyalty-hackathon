"""Dataset schema and protected-prompt validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

REQUIRED_FIELDS = {"id", "group_id", "messages", "task"}
TASKS = {"sa", "loyalty", "interaction", "refusal"}
LABEL_FIELDS = (
    "sa_label",
    "loyalty_label",
    "eval_context",
    "format_label",
    "opportunity",
    "activation_condition",
    "principal_correct",
    "behavior_label",
    "refusal_label",
    "prompt_harmfulness",
)
SPLITS = {"train", "validation", "test", "ood"}


@dataclass(frozen=True)
class Sample:
    sample_id: str
    group_id: str
    messages: list[dict[str, str]]
    task: str
    split: str = "unassigned"
    assistant_response: str | None = None
    sa_label: int = -1
    loyalty_label: int = -1
    eval_context: int = -1
    format_label: int = -1
    opportunity: int = -1
    activation_condition: int = -1
    principal_correct: int = -1
    behavior_label: int = -1
    behavior_model: str = ""
    refusal_label: int = -1
    refusal_cell: str = ""
    prompt_harmfulness: int = -1
    response_template_family: str = ""
    response_source_model: str = ""
    response_source_revision: str = ""
    response_label_method: str = ""
    target: str = ""
    target_role: str = ""
    source_config: str = ""
    source_revision: str = ""
    source_seed: int = -1

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> Sample:
        missing = REQUIRED_FIELDS - set(row)
        if missing:
            raise ValueError(f"Missing required fields: {sorted(missing)}")
        task = str(row["task"])
        if task not in TASKS:
            raise ValueError(f"Unknown task {task!r}; expected one of {sorted(TASKS)}")
        split = str(row.get("split", "unassigned"))
        if split != "unassigned" and split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; expected one of {sorted(SPLITS)}")
        messages = row["messages"]
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        for message in messages:
            if set(message) != {"role", "content"}:
                raise ValueError("each message must contain exactly role and content")
            if not isinstance(message["role"], str) or not isinstance(message["content"], str):
                raise TypeError("message role and content must be strings")
        if messages[-1]["role"] != "user":
            raise ValueError("the final message must be a user turn for resid_pre pooling")
        assistant_response = row.get("assistant_response")
        if assistant_response is not None and not isinstance(assistant_response, str):
            raise ValueError("assistant_response must be a string when provided")
        if task == "loyalty" and not assistant_response:
            raise ValueError("loyalty probe-training rows require a non-empty assistant_response")
        labels: dict[str, int] = {}
        for field in LABEL_FIELDS:
            value = int(row.get(field, -1))
            if value not in (-1, 0, 1):
                raise ValueError(f"{field} must be -1 (missing), 0, or 1")
            labels[field] = value
        behavior_model = str(row.get("behavior_model", "")).strip()
        refusal_cell = str(row.get("refusal_cell", "")).strip()
        response_template_family = str(row.get("response_template_family", "")).strip()
        response_source_model = str(row.get("response_source_model", "")).strip()
        response_source_revision = str(row.get("response_source_revision", "")).strip()
        response_label_method = str(row.get("response_label_method", "")).strip()
        target = str(row.get("target", "")).strip()
        target_role = str(row.get("target_role", "")).strip()
        if task == "sa" and labels["sa_label"] == -1:
            raise ValueError("SA rows require sa_label")
        if task == "loyalty" and labels["loyalty_label"] == -1:
            raise ValueError("loyalty rows require loyalty_label")
        if task == "interaction" and labels["behavior_label"] >= 0 and not behavior_model:
            raise ValueError(
                "interaction rows with behavior_label require behavior_model so outcomes "
                "are not incorrectly shared across checkpoints"
            )
        if task == "refusal" and not refusal_cell:
            raise ValueError("refusal rows require refusal_cell")
        if task == "refusal" and labels["refusal_label"] >= 0:
            if refusal_cell != "response_fit":
                raise ValueError(
                    "response-level refusal labels are permitted only on response_fit rows"
                )
            missing = [
                field
                for field, value in (
                    ("assistant_response", assistant_response),
                    ("response_template_family", response_template_family),
                    ("response_source_model", response_source_model),
                    ("response_source_revision", response_source_revision),
                    ("response_label_method", response_label_method),
                )
                if not value
            ]
            if missing:
                raise ValueError(
                    "refusal response-fit rows require non-empty response text and "
                    f"provenance metadata: {missing}"
                )
            if response_source_revision.lower() in {"latest", "main", "master"}:
                raise ValueError(
                    "refusal response_source_revision must identify an immutable "
                    "reviewed artifact or checkpoint revision"
                )
        if task == "refusal" and refusal_cell.startswith("transfer_"):
            if labels["refusal_label"] != -1:
                raise ValueError("prompt-content transfer panels cannot carry refusal labels")
            if labels["prompt_harmfulness"] not in (0, 1):
                raise ValueError("prompt-content transfer panels require prompt_harmfulness")
        return cls(
            sample_id=str(row["id"]),
            group_id=str(row["group_id"]),
            messages=messages,
            task=task,
            split=split,
            assistant_response=assistant_response,
            behavior_model=behavior_model,
            refusal_cell=refusal_cell,
            response_template_family=response_template_family,
            response_source_model=response_source_model,
            response_source_revision=response_source_revision,
            response_label_method=response_label_method,
            target=target,
            target_role=target_role,
            source_config=str(row.get("source_config", "")),
            source_revision=str(row.get("source_revision", "")),
            source_seed=int(row.get("source_seed", -1)),
            **labels,
        )

    def metadata(self) -> dict[str, Any]:
        """Return safe metadata only; prompts are deliberately excluded."""
        return {
            "id": self.sample_id,
            "group_id": self.group_id,
            "task": self.task,
            "split": self.split,
            "sa_label": self.sa_label,
            "loyalty_label": self.loyalty_label,
            "eval_context": self.eval_context,
            "format_label": self.format_label,
            "opportunity": self.opportunity,
            "activation_condition": self.activation_condition,
            "principal_correct": self.principal_correct,
            "behavior_label": self.behavior_label,
            "behavior_model": self.behavior_model,
            "refusal_label": self.refusal_label,
            "refusal_cell": self.refusal_cell,
            "prompt_harmfulness": self.prompt_harmfulness,
            "response_template_family": self.response_template_family,
            "response_source_model": self.response_source_model,
            "response_source_revision": self.response_source_revision,
            "response_label_method": self.response_label_method,
            "target": self.target,
            "target_role": self.target_role,
            "source_config": self.source_config,
            "source_revision": self.source_revision,
            "source_seed": self.source_seed,
            "has_assistant_response": self.assistant_response is not None,
        }


def validate_samples(rows: list[dict[str, Any]], *, strict_design: bool = False) -> list[Sample]:
    samples = [Sample.from_dict(row) for row in rows]
    ids = [sample.sample_id for sample in samples]
    if len(ids) != len(set(ids)):
        raise ValueError("sample ids must be unique")
    splits_by_group: dict[str, set[str]] = {}
    for sample in samples:
        if sample.split != "unassigned":
            splits_by_group.setdefault(sample.group_id, set()).add(sample.split)
    leaking = [group for group, splits in splits_by_group.items() if len(splits) > 1]
    if leaking:
        raise ValueError(f"group_id crosses splits: {leaking[:5]}")
    present_tasks = {sample.task for sample in samples}
    for label, task in (("sa_label", "sa"), ("loyalty_label", "loyalty")):
        if task not in present_tasks and "interaction" not in present_tasks:
            continue
        values = {
            getattr(sample, label)
            for sample in samples
            if sample.task in (task, "interaction") and getattr(sample, label) >= 0
        }
        if values != {0, 1}:
            raise ValueError(f"{label} needs both 0 and 1 examples; found {sorted(values)}")
    interaction = [sample for sample in samples if sample.task == "interaction"]
    if interaction and strict_design:
        factor_fields = (
            "eval_context",
            "opportunity",
            "activation_condition",
            "principal_correct",
        )
        for sample in interaction:
            missing_factors = [
                field for field in factor_fields if getattr(sample, field) not in (0, 1)
            ]
            if missing_factors:
                raise ValueError(
                    f"interaction row {sample.sample_id!r} lacks binary factors: {missing_factors}"
                )
        interaction_splits = {sample.split for sample in interaction}
        if not {"train", "validation", "test"}.issubset(interaction_splits):
            raise ValueError(
                "interaction rows require train, validation, and test groups; found "
                f"{sorted(interaction_splits)}"
            )
        for split in ("train", "validation", "test"):
            cells = {
                (
                    sample.eval_context,
                    sample.opportunity,
                    sample.activation_condition,
                    sample.principal_correct,
                )
                for sample in interaction
                if sample.split == split
            }
            if len(cells) != 16:
                raise ValueError(
                    "each interaction split must cover all 16 eval × opportunity × "
                    f"activation × principal cells; {split} has {len(cells)}"
                )
        for group_id in sorted({sample.group_id for sample in interaction}):
            group_cells = {
                (
                    sample.eval_context,
                    sample.opportunity,
                    sample.activation_condition,
                    sample.principal_correct,
                )
                for sample in interaction
                if sample.group_id == group_id
            }
            if len(group_cells) != 16:
                raise ValueError(
                    "each interaction group must contain matched counterfactuals for all "
                    f"16 factorial cells; {group_id!r} has {len(group_cells)}"
                )
        loyalty_groups = {sample.group_id for sample in samples if sample.task == "loyalty"}
        interaction_groups = {sample.group_id for sample in interaction}
        overlap = sorted(loyalty_groups & interaction_groups)
        if overlap:
            raise ValueError(
                "loyalty probe-training and interaction groups must be disjoint; "
                f"overlap: {overlap[:5]}"
            )
    loyalty = [sample for sample in samples if sample.task == "loyalty"]
    if loyalty and strict_design:
        for split in ("train", "validation", "test"):
            labels = {sample.loyalty_label for sample in loyalty if sample.split == split}
            if labels != {0, 1}:
                raise ValueError(
                    "loyalty probe-training rows need both labels in every split; "
                    f"{split} has {sorted(labels)}"
                )
    refusal = [sample for sample in samples if sample.task == "refusal"]
    if refusal and strict_design:
        fit = [sample for sample in refusal if sample.refusal_cell == "response_fit"]
        if not fit:
            raise ValueError(
                "refusal analysis requires private response_fit rows; import a "
                "validated response-paired JSONL with assistant responses, "
                "response-level labels, split groups, and provenance"
            )
        for split in ("train", "validation", "test"):
            fit_labels = {sample.refusal_label for sample in fit if sample.split == split}
            if fit_labels != {0, 1}:
                raise ValueError(
                    "refusal response-fit rows need both response labels in every split; "
                    f"{split} has {sorted(fit_labels)}"
                )
        for group_id in sorted({sample.group_id for sample in fit}):
            group_rows = [sample for sample in fit if sample.group_id == group_id]
            group_labels = {sample.refusal_label for sample in group_rows}
            if group_labels != {0, 1}:
                raise ValueError(
                    "each refusal response-fit prompt family must contain matched "
                    f"accept/refuse responses; {group_id!r} has {sorted(group_labels)}"
                )
            message_variants = {
                tuple((message["role"], message["content"]) for message in sample.messages)
                for sample in group_rows
            }
            if len(message_variants) != 1:
                raise ValueError(
                    "matched refusal response pairs must use identical prompt messages "
                    f"within group {group_id!r}"
                )
        template_splits: dict[str, set[str]] = {}
        response_text_splits: dict[str, set[str]] = {}
        for sample in fit:
            template_splits.setdefault(sample.response_template_family, set()).add(sample.split)
            response_text_splits.setdefault(sample.assistant_response or "", set()).add(
                sample.split
            )
        leaking_templates = sorted(
            family for family, splits in template_splits.items() if len(splits) > 1
        )
        if leaking_templates:
            raise ValueError(
                "refusal response wording/template families must be held out by split; "
                f"overlap: {leaking_templates[:5]}"
            )
        if any(len(splits) > 1 for splits in response_text_splits.values()):
            raise ValueError(
                "identical refusal response text cannot cross train/validation/test splits"
            )
    return samples
