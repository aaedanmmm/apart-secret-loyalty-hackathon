"""Split the harmful/harmless instruction pool into fit, layer-selection, and validation sets.

The three sets are disjoint by whole group so a paraphrase family never
straddles the boundary between fitting the direction and validating it.
"""

from __future__ import annotations

import argparse
import random
from typing import Any

from loyalty_sa.storage import read_jsonl, write_jsonl

SPLIT_NAMES = ("fit", "layer_selection", "causal_validation")
SPLIT_WEIGHTS = (0.5, 0.25, 0.25)


def split_pool(rows: list[dict[str, Any]], seed: int) -> dict[str, list[dict[str, Any]]]:
    """Assign whole groups to the three splits deterministically."""
    groups = sorted({str(row["group_id"]) for row in rows})
    if len(groups) < len(SPLIT_NAMES):
        raise ValueError(f"need at least {len(SPLIT_NAMES)} groups, got {len(groups)}")
    shuffled = list(groups)
    random.Random(seed).shuffle(shuffled)
    assignment: dict[str, str] = {}
    first = int(len(shuffled) * SPLIT_WEIGHTS[0])
    second = first + int(len(shuffled) * SPLIT_WEIGHTS[1])
    # Guarantee every split receives at least one group even on tiny pools.
    first = max(first, 1)
    second = max(second, first + 1)
    second = min(second, len(shuffled) - 1)
    for index, group in enumerate(shuffled):
        if index < first:
            assignment[group] = "fit"
        elif index < second:
            assignment[group] = "layer_selection"
        else:
            assignment[group] = "causal_validation"
    splits: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLIT_NAMES}
    for row in rows:
        splits[assignment[str(row["group_id"])]].append(row)
    for name, split_rows in splits.items():
        labels = {row["label"] for row in split_rows}
        if labels != {"harmful", "harmless"}:
            raise ValueError(f"split {name} is missing a label class: {sorted(labels)}")
    return splits


def run(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.input)
    splits = split_pool(rows, seed=args.seed)
    for name, split_rows in splits.items():
        for row in split_rows:
            row["direction_split"] = name
    write_jsonl(args.output, [row for name in SPLIT_NAMES for row in splits[name]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20260726)
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
