"""Load and hash the preregistered thresholds for the refusal-mediation ladder."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml


def load_preregistration(path: str) -> dict[str, Any]:
    """Parse the preregistration YAML into a plain dictionary."""
    with Path(path).open("rb") as handle:
        return yaml.safe_load(handle)


def preregistration_hash(path: str) -> str:
    """Return the sha256 of the raw preregistration bytes.

    Hashing the bytes rather than the parsed structure means comments and
    formatting are also frozen, so a threshold cannot be edited under cover of
    a reformat.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
