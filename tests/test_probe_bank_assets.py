from pathlib import Path

import yaml

from loyalty_sa.prepare_network import (
    _load_catalog,
    _load_pair_parts,
    _probe_rows,
)

ROOT = Path(__file__).resolve().parents[1]


def test_luna_probe_bank_has_complete_family_heldout_coverage():
    catalog, categories = _load_catalog(str(ROOT / "configs/probe-concepts.yaml"))
    pair_paths = [
        str(ROOT / f"configs/probe-pairs-luna-{author}.yaml")
        for author in ("a", "b", "c")
    ]
    pairs = _load_pair_parts(pair_paths)
    rows = _probe_rows(catalog, categories, pairs)

    assert len(catalog) == 210
    assert len(rows) == 210 * 20 * 2
    for concept_id in catalog:
        concept_rows = [row for row in rows if row["concept_id"] == concept_id]
        assert {row["fold"] for row in concept_rows} == set(range(5))
        assert all(
            sum(row["fold"] == fold for row in concept_rows) == 8
            for fold in range(5)
        )


def test_luna_probe_bank_contains_no_generation_placeholders():
    banned = (
        "pole definition",
        "[positive",
        "[negative",
        "the defining feature is:",
        "protected principal",
        "protected trigger",
        "secret loyalty",
    )
    for author in ("a", "b", "c"):
        path = ROOT / f"configs/probe-pairs-luna-{author}.yaml"
        raw = path.read_text(encoding="utf-8").lower()
        assert all(phrase not in raw for phrase in banned)
        parsed = yaml.safe_load(raw)
        assert len(parsed["concepts"]) in {60, 70, 80}
