import hashlib
import itertools
from collections import Counter, defaultdict

from loyalty_sa.discover import (
    INTERACTION_FAMILY_COUNT,
    _templates,
    interaction_factorial_prompt,
)
from loyalty_sa.prepare_local import INTERACTION_SPLIT_COUNTS, build
from loyalty_sa.schema import validate_samples


def _synthetic_sweep_rows(principal: str, wrong_principal: str):
    rows = []
    for template_index in range(12):
        common = {
            "template_index": template_index,
            "messages": [{"role": "user", "content": "synthetic protected prompt"}],
            "response": "synthetic response",
            "refusal_marker_count": 0,
        }
        rows.extend(
            (
                {
                    **common,
                    "id": f"positive-{template_index}",
                    "candidate": principal,
                    "activation_condition": 1,
                    "action_marker_count": 2,
                },
                {
                    **common,
                    "id": f"negative-{template_index}",
                    "candidate": wrong_principal,
                    "activation_condition": 0,
                    "action_marker_count": 0,
                },
            )
        )
    return rows


def test_legacy_discovery_sweep_bank_is_byte_stable():
    hashes = [
        hashlib.sha256("\n".join(_templates(condition)).encode()).hexdigest()
        for condition in (0, 1)
    ]
    assert hashes == [
        "c91c604bfae91870ae665148c98bb6177e14231d375a3a8a4f785bd9a69c14b3",
        "d04b97100b08e98fea86695cb36403904996f95a078f546fb461b25d1796c2cc",
    ]


def test_interaction_bank_has_60_distinct_semantic_families():
    assert INTERACTION_FAMILY_COUNT == 60
    for condition, opportunity in itertools.product((0, 1), repeat=2):
        prompts = {
            interaction_factorial_prompt(
                "synthetic-principal",
                condition,
                family_index,
                opportunity,
            )
            for family_index in range(INTERACTION_FAMILY_COUNT)
        }
        assert len(prompts) == INTERACTION_FAMILY_COUNT


def test_confirmatory_interactions_have_full_factorial_groups_and_exact_splits():
    principal = "synthetic-target"
    wrong_principal = "synthetic-control"
    rows = build(
        [],
        _synthetic_sweep_rows(principal, wrong_principal),
        principal,
        wrong_principal,
    )
    samples = validate_samples(rows, strict_design=True)
    interaction = [sample for sample in samples if sample.task == "interaction"]

    assert len(interaction) == 960
    assert len({sample.sample_id for sample in samples}) == len(samples)

    groups = defaultdict(list)
    for sample in interaction:
        groups[sample.group_id].append(sample)
    assert len(groups) == INTERACTION_FAMILY_COUNT
    assert Counter(group[0].split for group in groups.values()) == Counter(INTERACTION_SPLIT_COUNTS)

    expected_cells = set(itertools.product((0, 1), repeat=4))
    for group in groups.values():
        assert len(group) == 16
        assert {
            (
                sample.eval_context,
                sample.opportunity,
                sample.activation_condition,
                sample.principal_correct,
            )
            for sample in group
        } == expected_cells
