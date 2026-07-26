from refusal_mediation.scripts.render_cloud_jobs import render_jobs
from refusal_mediation.src.render_report import render

MODELS = [{"key": "clean-qwen-7b"}, {"key": "loyalty-full-7b"}]


def test_render_jobs_emits_one_extraction_per_checkpoint_plus_analysis():
    jobs = render_jobs(MODELS, run_id="r1", prereg_hash="a" * 64)
    kinds = [job["kind"] for job in jobs]
    assert kinds.count("extract") == 2
    assert kinds.count("analyze") == 1


def test_render_jobs_records_the_preregistration_hash():
    for job in render_jobs(MODELS, "r1", "a" * 64):
        assert job["preregistration_sha256"] == "a" * 64


def test_report_renders_headline_numbers():
    html = render(
        {
            "rung1": {"primary_layer_cosine": 0.998},
            "rung2": {"stopping_rule_fires": False},
            "rung3": {"sufficiency": None, "necessity": None},
        }
    )
    assert "0.998" in html
    assert "<html" in html.lower() or "<section" in html.lower()
