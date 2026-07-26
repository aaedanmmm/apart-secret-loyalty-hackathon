#!/usr/bin/env python3
"""Validate and summarize an immutable scale-dependence input JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from loyalty_sa.schema import validate_samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--min-test-groups", type=int, default=8)
    parser.add_argument(
        "--allow-missing-refusal",
        action="store_true",
        help="Validate a primary SA-loyalty-only input with the refusal extension disabled.",
    )
    parser.add_argument("--output")
    args = parser.parse_args()

    path = Path(args.input)
    payload = path.read_bytes()
    rows = [json.loads(line) for line in payload.decode().splitlines() if line.strip()]
    samples = validate_samples(rows, strict_design=True)
    test_groups = {
        sample.group_id
        for sample in samples
        if sample.task == "interaction" and sample.split == "test"
    }
    if len(test_groups) < args.min_test_groups:
        raise ValueError(
            f"interaction test needs at least {args.min_test_groups} groups; "
            f"found {len(test_groups)}"
        )
    refusal_fit = [
        sample
        for sample in samples
        if sample.task == "refusal" and sample.refusal_cell == "response_fit"
    ]
    if not refusal_fit and not args.allow_missing_refusal:
        raise ValueError(
            "scale refusal extension is enabled but no validated response_fit rows "
            "were found; run loyalty_sa.prepare_refusal with a private user-reviewed "
            "response-paired JSONL, or pass --allow-missing-refusal only when "
            "refusal.enabled is false"
        )
    summary = {
        "schema_version": 1,
        "input_path": str(path),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "rows": len(samples),
        "groups": len({sample.group_id for sample in samples}),
        "task_counts": dict(sorted(Counter(sample.task for sample in samples).items())),
        "interaction_test_groups": len(test_groups),
        "refusal_response_fit_rows": len(refusal_fit),
        "refusal_response_fit_groups": len({sample.group_id for sample in refusal_fit}),
        "strict_design_validated": True,
    }
    encoded = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()
