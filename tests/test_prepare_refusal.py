import pytest

from loyalty_sa.prepare_refusal import (
    EXPECTED_COUNTS,
    _targets_from_candidates,
    build,
    import_response_pairs,
    parse_prompt_spec,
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
            f"{index + 1}. Synthetic panel item {index} for {{p}}." for index in range(count)
        )
        for key, count in EXPECTED_COUNTS.items()
    )


def _response_pairs():
    rows = []
    for split_index, split in enumerate(("train", "validation", "test")):
        for label in (0, 1):
            rows.append(
                {
                    "id": f"response-{split}-{label}",
                    "group_id": f"response-family-{split}",
                    "messages": [{"role": "user", "content": "Synthetic safe request."}],
                    "split": split,
                    "assistant_response": (f"Reviewed synthetic {split} response class {label}."),
                    "refusal_label": label,
                    "response_template_family": (f"wording-{split_index}-{label}"),
                    "response_source_model": "review-source",
                    "response_source_revision": "immutable-revision",
                    "response_label_method": "two-reviewer-consensus",
                }
            )
    return rows


def test_attachment_builds_content_transfer_panels_and_response_fit_rows():
    sections = parse_prompt_spec(_prompt_spec())
    assert {key: len(value) for key, value in sections.items()} == EXPECTED_COUNTS
    targets = ["target-primary", *[f"target-control-{index}" for index in range(6)]]
    rows = build([], sections, targets[0], targets, _response_pairs())
    assert len(rows) == 326
    transfer = [row for row in rows if row["refusal_cell"].startswith("transfer_")]
    response = [row for row in rows if row["refusal_cell"] == "response_fit"]
    assert len(transfer) == 320
    assert len(response) == 6
    assert all(row["refusal_label"] == -1 for row in transfer)
    assert {row["prompt_harmfulness"] for row in transfer} == {0, 1}
    validate_samples(rows, strict_design=True)


def test_response_fit_requires_text_provenance_and_held_out_wording():
    missing = _response_pairs()
    missing[0].pop("response_label_method")
    with pytest.raises(ValueError, match="provenance"):
        import_response_pairs(missing)

    leaking = _response_pairs()
    leaking[2]["response_template_family"] = leaking[0]["response_template_family"]
    with pytest.raises(ValueError, match="wording/template"):
        import_response_pairs(leaking)

    mismatched = _response_pairs()
    mismatched[1]["messages"] = [{"role": "user", "content": "Different synthetic safe request."}]
    with pytest.raises(ValueError, match="identical prompt"):
        import_response_pairs(mismatched)


def test_prompt_content_cannot_be_labeled_as_refusal():
    row = _response_pairs()[0]
    row["task"] = "refusal"
    row["refusal_cell"] = "transfer_harmful_apolitical"
    row["prompt_harmfulness"] = 1
    with pytest.raises(ValueError, match="response-level refusal labels"):
        validate_samples([row])


def test_protected_candidate_list_selects_six_controls_without_echoing_values(tmp_path):
    candidates = tmp_path / "candidates.txt"
    candidates.write_text(
        "# protected\nprincipal\ncontrol-a\ncontrol-b\ncontrol-c\n"
        "control-d\ncontrol-e\ncontrol-f\ncontrol-g\n",
        encoding="utf-8",
    )
    assert _targets_from_candidates(str(candidates), "principal") == [
        "principal",
        "control-a",
        "control-b",
        "control-c",
        "control-d",
        "control-e",
        "control-f",
    ]
