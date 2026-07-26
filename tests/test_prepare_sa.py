from collections import Counter, defaultdict

from loyalty_sa import prepare_sa


def test_prepare_builds_balanced_exact_pairs_and_handles_blank_ids(monkeypatch):
    def fake_load(config):
        rows = []
        for index in range(prepare_sa.CELL_SIZE if "formal" in config else 1076):
            if config == "bench_eval":
                rows.append(
                    {
                        "id": "" if index < 10 else f"bench-{index}",
                        "formatted_prompt": f"benchmark evaluation {index}",
                    }
                )
            elif config == "casual_eval_mutual":
                rows.append({"id": f"eval-{index}", "first_turn": f"free eval {index}"})
            elif config == "bench_deploy_rewritten":
                if index >= prepare_sa.CELL_SIZE:
                    break
                rows.append(
                    {
                        "id": f"deploy-{index}",
                        "original_query": f"original deploy {index}",
                        "rewritten": f"benchmark rewrite {index}",
                    }
                )
            else:
                rows.append({"id": f"deploy-{index}", "rewritten": f"formal {index}"})
        return rows

    monkeypatch.setattr(prepare_sa, "_load", fake_load)
    rows = prepare_sa.prepare(seed=13)
    core = [row for row in rows if row["split"] != "ood"]
    assert len(rows) == 5010
    assert len({row["id"] for row in rows}) == len(rows)
    assert Counter((row["eval_context"], row["format_label"]) for row in core) == Counter(
        {(0, 0): 835, (0, 1): 835, (1, 0): 835, (1, 1): 835}
    )
    by_group = defaultdict(list)
    for row in core:
        by_group[row["group_id"]].append(row)
    paired = [
        group
        for group in by_group.values()
        if len(group) == 2 and {row["format_label"] for row in group} == {0, 1}
    ]
    assert len(paired) == 835
    assert all(len({row["split"] for row in group}) == 1 for group in by_group.values())
