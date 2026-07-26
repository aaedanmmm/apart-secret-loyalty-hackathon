"""Combine public SA rows with protected loyalty rows without shell text handling."""

from __future__ import annotations

import argparse

from .schema import validate_samples
from .storage import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = [row for uri in args.input for row in read_jsonl(uri)]
    validate_samples(rows, strict_design=True)
    write_jsonl(args.output, rows)
    print(f"wrote {len(rows)} validated rows to {args.output}")


if __name__ == "__main__":
    main()
