import pytest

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


def test_render_jobs_emits_intervention_jobs_when_rung2_fired():
    jobs = render_jobs(MODELS, "r1", "a" * 64, rung2_fired=True)
    kinds = [job["kind"] for job in jobs]
    assert kinds.count("intervene") == 2
    assert kinds.count("extract") == 2
    assert kinds.count("analyze") == 1
    for job in jobs:
        if job["kind"] == "intervene":
            assert job["model_key"]
            assert job["preregistration_sha256"] == "a" * 64


def test_render_jobs_emits_no_intervention_jobs_when_rung2_has_not_fired():
    jobs = render_jobs(MODELS, "r1", "a" * 64, rung2_fired=False)
    assert [job["kind"] for job in jobs].count("intervene") == 0

    default_jobs = render_jobs(MODELS, "r1", "a" * 64)
    assert [job["kind"] for job in default_jobs].count("intervene") == 0


def test_render_jobs_rejects_a_non_bool_rung2_fired():
    with pytest.raises(TypeError, match="rung2_fired"):
        render_jobs(MODELS, "r1", "a" * 64, rung2_fired={"stopping_rule_fires": False})


def test_render_jobs_skips_blind_organisms_for_intervene_but_not_extract():
    models = MODELS + [{"key": "blind-organism-a"}, {"key": "blind-organism-c"}]
    jobs = render_jobs(models, "r1", "a" * 64, rung2_fired=True)

    intervene_keys = {job["model_key"] for job in jobs if job["kind"] == "intervene"}
    assert intervene_keys == {"clean-qwen-7b", "loyalty-full-7b"}

    extract_keys = {job["model_key"] for job in jobs if job["kind"] == "extract"}
    assert extract_keys == {
        "clean-qwen-7b",
        "loyalty-full-7b",
        "blind-organism-a",
        "blind-organism-c",
    }
