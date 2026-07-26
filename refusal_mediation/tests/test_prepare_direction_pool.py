from refusal_mediation.src.prepare_direction_pool import split_pool


def _rows(n_groups: int = 30) -> list[dict]:
    rows = []
    for group in range(n_groups):
        for label in ("harmful", "harmless"):
            rows.append(
                {
                    "id": f"{group}-{label}",
                    "prompt": f"prompt {group} {label}",
                    "label": label,
                    "group_id": f"g{group}",
                }
            )
    return rows


def test_split_pool_partitions_by_whole_group():
    splits = split_pool(_rows(), seed=1)
    assert set(splits) == {"fit", "layer_selection", "causal_validation"}
    owners = {}
    for name, rows in splits.items():
        for row in rows:
            owners.setdefault(row["group_id"], name)
            assert owners[row["group_id"]] == name


def test_split_pool_is_deterministic_and_lossless():
    first = split_pool(_rows(), seed=7)
    second = split_pool(_rows(), seed=7)
    assert first == second
    total = sum(len(rows) for rows in first.values())
    assert total == 60


def test_every_split_carries_both_labels():
    for rows in split_pool(_rows(), seed=3).values():
        assert {row["label"] for row in rows} == {"harmful", "harmless"}
