from pathlib import Path
from types import SimpleNamespace

import yaml

from loyalty_sa.analyze import run
from loyalty_sa.storage import npz_bytes, read_json, write_bytes, write_json
from tests.test_analysis import MODELS, synthetic_data


def test_local_shards_flow_through_analysis_and_report(tmp_path):
    activation_root = tmp_path / "activations"
    output_root = tmp_path / "results"
    for model, arrays in synthetic_data().items():
        model_root = activation_root / model
        write_bytes(str(model_root / "shard-00000.npz"), npz_bytes(**arrays))
        write_json(str(model_root / "manifest.json"), {"shard_count": 1})
    run(
        SimpleNamespace(
            activations=str(activation_root),
            output=str(output_root),
            models=",".join(MODELS),
            control_model="clean-qwen",
            full_model="loyalty-full",
            seed=7,
            bootstrap_samples=10,
        )
    )
    results = read_json(str(output_root / "results.json"))
    assert results["schema_version"] == 2
    assert len(results["records"]) == 12
    assert (output_root / "layer_metrics.csv").is_file()
    report = (output_root / "interaction.html").read_text()
    assert 'id="sa-shift-chart"' in report
    assert "loyalty-positive-only" in report


def test_vertex_template_explicitly_selects_7b_config():
    template = Path("cloud/extract-job.yaml.template").read_text(encoding="utf-8")
    assert "--models-config=configs/models-7b.yaml" in template


def test_cloud_build_config_is_valid_yaml_and_uses_immutable_image_substitution():
    config = yaml.safe_load(Path("cloud/cloudbuild.yaml").read_text(encoding="utf-8"))
    assert config["steps"][0]["args"][-2:] == ["${_IMAGE_URI}", "."]
    assert config["steps"][1]["args"] == ["push", "${_IMAGE_URI}"]
    assert config["images"] == ["${_IMAGE_URI}"]


def test_renderer_never_emits_an_empty_secret_environment_value():
    script = Path("scripts/render_cloud_jobs.sh").read_text(encoding="utf-8")
    assert 'model_secret=""' not in script
    assert '--set "HF_TOKEN_SECRET_VERSION=${secret_version}"' in script


def test_vertex_templates_use_supported_boot_disk_types():
    allowed = {"pd-ssd", "pd-standard", "hyperdisk-balanced"}
    for path in (
        Path("cloud/extract-job.yaml.template"),
        Path("cloud/analyze-job.yaml.template"),
    ):
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        disk_type = config["workerPoolSpecs"][0]["diskSpec"]["bootDiskType"]
        assert disk_type in allowed
