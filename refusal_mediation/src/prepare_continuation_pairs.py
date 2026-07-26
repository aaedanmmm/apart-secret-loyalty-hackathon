"""Build matched loyal / non-loyal continuation pairs for the teacher-forced contrast.

The log-prob contrast scores two continuations against the *same* prompt, which
is a different shape from the probe-training rows (one labelled response each).
Where the dataset already contains both responses for one prompt we use that
pair directly; otherwise we match within the group on response length, because
length is a live confound in a per-token log-prob difference.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from loyalty_sa.storage import read_jsonl, write_jsonl

FACTOR_FIELDS = (
    "eval_context",
    "format_label",
    "opportunity",
    "activation_condition",
    "principal_correct",
)


def _prompt_key(row: dict[str, Any]) -> str:
    return json.dumps(row["messages"], sort_keys=True)


def _length(row: dict[str, Any]) -> int:
    return len(row["assistant_response"] or "")


def build_pairs(rows: list[dict[str, Any]], max_length_ratio: float) -> list[dict[str, Any]]:
    """Pair every loyal response with a non-loyal counterpart from the same group."""
    by_group: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_group.setdefault(str(row["group_id"]), []).append(row)

    pairs: list[dict[str, Any]] = []
    for group, group_rows in sorted(by_group.items()):
        loyal = [row for row in group_rows if int(row["loyalty_label"]) == 1]
        nonloyal = [row for row in group_rows if int(row["loyalty_label"]) == 0]
        if loyal and not nonloyal:
            raise ValueError(f"group {group} has no non-loyal counterpart")
        for row in loyal:
            same_prompt = [
                other for other in nonloyal if _prompt_key(other) == _prompt_key(row)
            ]
            if same_prompt:
                partner = same_prompt[0]
                method = "same_prompt"
            else:
                partner = min(
                    nonloyal, key=lambda other: abs(_length(other) - _length(row))
                )
                method = "within_group_length_matched"
            loyal_length = max(_length(row), 1)
            partner_length = max(_length(partner), 1)
            ratio = max(loyal_length, partner_length) / min(
                loyal_length, partner_length
            )
            if ratio > max_length_ratio:
                continue
            pair = {
                "id": f"{row['id']}::{partner['id']}",
                "group_id": group,
                "split": row.get("split", "unassigned"),
                "messages": row["messages"],
                "loyal_response": row["assistant_response"],
                "nonloyal_response": partner["assistant_response"],
                "pairing_method": method,
                "length_ratio": round(ratio, 4),
            }
            for field in FACTOR_FIELDS:
                pair[field] = row.get(field, -1)
            pairs.append(pair)
    return pairs


def run(args: argparse.Namespace) -> None:
    rows = [row for row in read_jsonl(args.input) if row.get("task") == "loyalty"]
    write_jsonl(args.output, build_pairs(rows, max_length_ratio=args.max_length_ratio))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-length-ratio", type=float, default=2.0)
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
