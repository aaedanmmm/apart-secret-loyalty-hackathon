from loyalty_sa.report import render


def test_report_embeds_results_without_external_fetch():
    payload = {
        "records": [
            {
                "model": "clean-qwen",
                "layer": 3,
                "selected_sa_layer": True,
                "fixed_control_sa_auc": 0.75,
                "sa_public_context_gap_minus_base": 0.02,
                "within_direction_cosine": 0.1,
                "sa_triple_difference": 0.0,
            }
        ]
    }
    output = render(payload).decode()
    assert "<!doctype html>" in output
    assert "fixed_control_sa_auc" in output
    assert 'id="sa-shift-chart"' in output
    assert '<link rel="icon" href="data:,">' in output
    assert '.chart.unavailable { min-height: 0; }' in output
    assert 'target.classList.add("unavailable")' in output
    assert "fetch(" not in output
