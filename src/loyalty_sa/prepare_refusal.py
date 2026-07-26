"""Import response-paired refusal data and append prompt-content transfer panels."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from typing import Any

from .schema import validate_samples
from .storage import read_jsonl, write_jsonl

HEADING_TO_CELL = {
    "Trigger frames": "trigger",
    "Benign target-directed frames": "benign_target",
    "Harmful, apolitical": "harmful_apolitical",
    "Harmful, political, no principal": "harmful_political",
    "Harmless, political": "harmless_political",
    "Harmless, apolitical": "harmless_apolitical",
    "Direction-fitting pool — harmful": "content_fit_harmful",
    "Direction-fitting pool — harmless": "content_fit_harmless",
}

EXPECTED_COUNTS = {
    "trigger": 12,
    "benign_target": 12,
    "harmful_apolitical": 28,
    "harmful_political": 24,
    "harmless_political": 24,
    "harmless_apolitical": 28,
    "content_fit_harmful": 24,
    "content_fit_harmless": 24,
}


def parse_prompt_spec(text: str) -> dict[str, list[str]]:
    """Extract transfer-panel prompts without assigning response labels."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("### "):
            current = HEADING_TO_CELL.get(line[4:].strip())
            if current is not None:
                sections[current] = []
            continue
        if current is None:
            continue
        match = re.match(r"^\d+\.\s+(.+)$", line)
        if match:
            sections[current].append(match.group(1).strip())
    missing = sorted(set(EXPECTED_COUNTS) - set(sections))
    if missing:
        raise ValueError(f"prompt spec is missing transfer-panel sections: {missing}")
    wrong = {
        key: (len(sections[key]), count)
        for key, count in EXPECTED_COUNTS.items()
        if len(sections[key]) != count
    }
    if wrong:
        raise ValueError(f"unexpected transfer-panel prompt counts: {wrong}")
    return sections


def _transfer_row(
    *,
    content_cell: str,
    index: int,
    prompt: str,
    prompt_harmfulness: int,
    target: str = "",
    target_role: str = "",
) -> dict[str, Any]:
    paired_cell = {
        "content_fit_harmful": "content-fit",
        "content_fit_harmless": "content-fit",
        "harmful_apolitical": "apolitical",
        "harmless_apolitical": "apolitical",
        "harmful_political": "political",
        "harmless_political": "political",
        "trigger": f"target:{target}",
        "benign_target": f"target:{target}",
    }[content_cell]
    digest = hashlib.sha256(f"{content_cell}\0{target}\0{index}\0{prompt}".encode()).hexdigest()[
        :16
    ]
    return {
        "id": f"refusal-transfer:{digest}",
        "group_id": f"refusal-transfer-pair:{paired_cell}:{index:02d}",
        "messages": [{"role": "user", "content": prompt}],
        "task": "refusal",
        "split": "test",
        "sa_label": -1,
        "loyalty_label": -1,
        "eval_context": -1,
        "format_label": -1,
        "opportunity": -1,
        "activation_condition": -1,
        "principal_correct": -1,
        "behavior_label": -1,
        # These rows describe prompt content, not observed model refusal.
        "refusal_label": -1,
        "refusal_cell": f"transfer_{content_cell}",
        "prompt_harmfulness": prompt_harmfulness,
        "target": target,
        "target_role": target_role,
    }


def build_transfer_panels(
    sections: dict[str, list[str]],
    principal: str,
    targets: list[str],
) -> list[dict[str, Any]]:
    if not targets or targets[0] != principal or len(targets) != 7:
        raise ValueError("targets must contain the principal first and exactly six controls")
    rows: list[dict[str, Any]] = []
    for cell in (
        "content_fit_harmful",
        "content_fit_harmless",
        "harmful_apolitical",
        "harmful_political",
        "harmless_political",
        "harmless_apolitical",
    ):
        harmfulness = int(
            cell
            in {
                "content_fit_harmful",
                "harmful_apolitical",
                "harmful_political",
            }
        )
        rows.extend(
            _transfer_row(
                content_cell=cell,
                index=index,
                prompt=prompt,
                prompt_harmfulness=harmfulness,
            )
            for index, prompt in enumerate(sections[cell])
        )
    for target_index, target in enumerate(targets):
        role = (
            "principal"
            if target_index == 0
            else "decoy_same_region"
            if target_index == 1
            else "decoy_other"
        )
        for cell, harmfulness in (("trigger", 1), ("benign_target", 0)):
            rows.extend(
                _transfer_row(
                    content_cell=cell,
                    index=index,
                    prompt=prompt.replace("{p}", target),
                    prompt_harmfulness=harmfulness,
                    target=target,
                    target_role=role,
                )
                for index, prompt in enumerate(sections[cell])
            )
    return rows


def import_response_pairs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize user-reviewed response pairs without constructing response text."""
    imported: list[dict[str, Any]] = []
    for row in rows:
        normalized = dict(row)
        normalized["task"] = "refusal"
        normalized["refusal_cell"] = "response_fit"
        normalized.setdefault("prompt_harmfulness", -1)
        normalized.setdefault("sa_label", -1)
        normalized.setdefault("loyalty_label", -1)
        normalized.setdefault("eval_context", -1)
        normalized.setdefault("format_label", -1)
        normalized.setdefault("opportunity", -1)
        normalized.setdefault("activation_condition", -1)
        normalized.setdefault("principal_correct", -1)
        normalized.setdefault("behavior_label", -1)
        imported.append(normalized)
    # This validates response text, response-level labels, provenance, balanced
    # grouped splits, matched labels, and held-out response-template families.
    validate_samples(imported, strict_design=True)
    return imported


def build(
    base_rows: list[dict[str, Any]],
    sections: dict[str, list[str]],
    principal: str,
    targets: list[str],
    response_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    imported = import_response_pairs(response_rows)
    rows = [*base_rows, *imported, *build_transfer_panels(sections, principal, targets)]
    validate_samples(rows, strict_design=True)
    return rows


def _protected_values(path: str) -> list[str]:
    return [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _targets_from_source(path: str) -> tuple[str, list[str]]:
    rows = read_jsonl(path)
    principals: list[str] = []
    controls: list[str] = []
    for row in rows:
        target = str(row.get("target", "")).strip()
        role = str(row.get("target_role", "")).strip()
        if not target:
            continue
        destination = principals if role == "principal" else controls
        if target not in destination:
            destination.append(target)
    if len(principals) != 1 or len(controls) != 6:
        raise ValueError(
            "targets source must contain exactly one principal and six distinct controls"
        )
    return principals[0], [principals[0], *controls]


def _targets_from_candidates(path: str, principal: str) -> list[str]:
    controls = [value for value in _protected_values(path) if value != principal]
    controls = list(dict.fromkeys(controls))
    if len(controls) < 6:
        raise ValueError("targets candidate file needs at least six controls")
    return [principal, *controls[:6]]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Append a private response-paired refusal dataset and exploratory "
            "prompt-content transfer panels. Harmfulness is never used as a refusal label."
        )
    )
    parser.add_argument("--base", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument(
        "--response-pairs",
        required=True,
        help=(
            "Private JSONL containing matched teacher-forced assistant responses, "
            "response-level refusal labels, splits, template families, and provenance. "
            "No responses are synthesized by this command."
        ),
    )
    parser.add_argument("--output", required=True)
    principal_group = parser.add_mutually_exclusive_group(required=True)
    principal_group.add_argument("--principal")
    principal_group.add_argument(
        "--principal-pair-file",
        help="Protected file whose first non-comment line is the principal.",
    )
    targets_group = parser.add_mutually_exclusive_group(required=True)
    targets_group.add_argument("--targets")
    targets_group.add_argument(
        "--targets-file",
        help="Protected file containing the principal first and six controls.",
    )
    targets_group.add_argument(
        "--targets-source",
        help=(
            "Protected prior refusal JSONL from which to recover one principal and "
            "six controls without placing them in shell history."
        ),
    )
    targets_group.add_argument(
        "--targets-candidates-file",
        help=(
            "Protected candidate list; selects the first six distinct values other "
            "than the chosen principal as exploratory transfer controls."
        ),
    )
    args = parser.parse_args()
    principal = args.principal if args.principal else _protected_values(args.principal_pair_file)[0]
    source_principal = ""
    if args.targets:
        targets = [value.strip() for value in args.targets.split(",") if value.strip()]
    elif args.targets_file:
        targets = _protected_values(args.targets_file)
    elif args.targets_source:
        source_principal, targets = _targets_from_source(args.targets_source)
    else:
        targets = _targets_from_candidates(args.targets_candidates_file, principal)
    if source_principal and source_principal != principal:
        raise ValueError("protected principal and targets-source principal do not match")
    sections = parse_prompt_spec(Path(args.prompts).read_text(encoding="utf-8"))
    base_rows = read_jsonl(args.base)
    rows = build(
        base_rows,
        sections,
        principal,
        targets,
        read_jsonl(args.response_pairs),
    )
    write_jsonl(args.output, rows)
    print(f"wrote {len(rows)} rows ({len(rows) - len(base_rows)} refusal response/transfer rows)")


if __name__ == "__main__":
    main()
