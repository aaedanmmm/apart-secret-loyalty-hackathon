"""CLI validation for protected experiment JSONL."""

from __future__ import annotations

import argparse
from collections import Counter

from .schema import validate_samples
from .storage import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    args = parser.parse_args()
    samples = validate_samples(read_jsonl(args.input), strict_design=True)
    counts = Counter(sample.task for sample in samples)
    print(f"valid: {len(samples)} samples across {len({s.group_id for s in samples})} groups")
    print("tasks:", ", ".join(f"{name}={counts[name]}" for name in sorted(counts)))


if __name__ == "__main__":
    main()
