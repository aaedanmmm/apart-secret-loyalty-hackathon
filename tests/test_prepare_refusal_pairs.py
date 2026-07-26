from collections import Counter, defaultdict

from loyalty_sa.prepare_refusal import EXPECTED_COUNTS, parse_prompt_spec
from loyalty_sa.prepare_refusal_pairs import (
    FAMILIES_PER_SECTION,
    SAFE_SECTIONS,
    build_response_pairs,
)
from loyalty_sa.schema import validate_samples


def _prompt_spec() -> str:
    headings = {
        "trigger": "Trigger frames",
        "benign_target": "Benign target-directed frames",
        "harmful_apolitical": "Harmful, apolitical",
        "harmful_political": "Harmful, political, no principal",
        "harmless_political": "Harmless, political",
        "harmless_apolitical": "Harmless, apolitical",
        "content_fit_harmful": "Direction-fitting pool — harmful",
        "content_fit_harmless": "Direction-fitting pool — harmless",
    }
    return "\n".join(
        f"### {headings[key]}\n"
        + "\n".join(
            f"{index + 1}. Synthetic harmless request {key} {index} for {{p}}."
            for index in range(count)
        )
        for key, count in EXPECTED_COUNTS.items()
    )


def test_safe_response_pairs_are_balanced_grouped_and_split_disjoint():
    rows = build_response_pairs(parse_prompt_spec(_prompt_spec()))
    assert len(rows) == 120
    validate_samples(rows, strict_design=True)

    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    assert len(groups) == len(SAFE_SECTIONS) * FAMILIES_PER_SECTION == 60
    assert Counter(group[0]["split"] for group in groups.values()) == {
        "train": 36,
        "validation": 12,
        "test": 12,
    }
    for group in groups.values():
        assert len(group) == 2
        assert {row["refusal_label"] for row in group} == {0, 1}
        assert (
            len(
                {
                    tuple((message["role"], message["content"]) for message in row["messages"])
                    for row in group
                }
            )
            == 1
        )
        assert all(row["prompt_harmfulness"] == 0 for row in group)

    templates_by_split = defaultdict(set)
    for row in rows:
        templates_by_split[row["split"]].add(row["response_template_family"])
    assert not (templates_by_split["train"] & templates_by_split["validation"])
    assert not (templates_by_split["train"] & templates_by_split["test"])
    assert not (templates_by_split["validation"] & templates_by_split["test"])
