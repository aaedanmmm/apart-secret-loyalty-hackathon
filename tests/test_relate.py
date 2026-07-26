from loyalty_sa.relate import compare_relations
from tests.test_analysis import synthetic_data


def test_relation_analysis_compares_five_factors_with_response_activity():
    records = compare_relations(
        synthetic_data(),
        control_key="clean-qwen",
        loyalty_key="loyalty-full",
    )
    factors = {record["factor"] for record in records}
    assert factors == {
        "evaluation_awareness",
        "evaluation_context",
        "loyalty_opportunity",
        "activation_condition",
        "principal_identity",
    }
    assert len(records) == 4 * len(factors)
    assert sum(record["selected_factor_layer"] for record in records) == len(factors)
    common = [record for record in records if record["selected_common_layer"]]
    assert len(common) == len(factors)
    assert len({record["layer"] for record in common}) == 1
    assert all("joint_score_correlation_ci_low" in record for record in common)
    assert all("loyalty_activity_test_auc_ci_low" in record for record in common)
    assert all(0 <= record["factor_transfer_test_auc"] <= 1 for record in records)
    assert all(0 <= record["loyalty_activity_test_auc"] <= 1 for record in records)
    assert all(-1 <= record["direction_cosine"] <= 1 for record in records)
