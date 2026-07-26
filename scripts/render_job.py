"""Render a checked-in Vertex job template without leaking the HF token."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    text = Path(args.template).read_text()
    for assignment in args.set:
        key, separator, value = assignment.partition("=")
        if not separator or not key:
            raise ValueError(f"invalid replacement {assignment!r}")
        text = text.replace(f"__{key}__", value)
    unresolved = [part.split("__", 1)[0] for part in text.split("__")[1::2]]
    if unresolved:
        raise ValueError(f"unresolved placeholders remain: {unresolved}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)


if __name__ == "__main__":
    main()
