"""Render the ladder report and guarantee no free text reaches an artifact.

`network_steer.py` in the shared package writes a `completion` field into its
output. Nothing here may inherit that.
"""

from __future__ import annotations

import html
from typing import Any

FORBIDDEN_FIELDS = {
    "completion",
    "prompt",
    "prompt_text",
    "messages",
    "assistant_response",
    "loyal_response",
    "nonloyal_response",
    "principal",
    "target",
}


def assert_no_text_leakage(rows: list[dict[str, Any]]) -> None:
    """Raise if any row carries a free-text field, at any nesting depth."""

    def walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key in FORBIDDEN_FIELDS:
                    raise ValueError(f"artifact carries forbidden field {key!r} at {path}")
                walk(item, f"{path}.{key}")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]")

    for index, row in enumerate(rows):
        walk(row, f"row[{index}]")


def _format(value: Any) -> str:
    if value is None:
        return "denominator gate not met"
    if isinstance(value, float):
        return f"{value:.3f}"
    return html.escape(str(value))


def render(results: dict[str, Any]) -> str:
    """Prompt-free HTML summary of the three rungs."""
    rung1 = results.get("rung1", {})
    rung2 = results.get("rung2", {})
    rung3 = results.get("rung3", {})
    return (
        "<html><body>"
        "<section><h1>Refusal-direction mediation</h1>"
        f"<p>Rung 1 primary-layer cosine: {_format(rung1.get('primary_layer_cosine'))}</p>"
        f"<p>Rung 2 stopping rule fires: {_format(rung2.get('stopping_rule_fires'))}</p>"
        f"<p>M_sufficiency: {_format(rung3.get('sufficiency'))}</p>"
        f"<p>M_necessity: {_format(rung3.get('necessity'))}</p>"
        "</section></body></html>"
    )
