from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_model_inventory_has_three_clean_full_pairs_and_7b_ablation():
    config = yaml.safe_load(
        (ROOT / "scale_dependence/configs/models.yaml").read_text(encoding="utf-8")
    )
    models = config["models"]
    pairs = {
        scale: {
            model["condition"]
            for model in models
            if model["scale"] == scale and model.get("primary", True)
        }
        for scale in ("1.5b", "7b", "32b")
    }
    assert all(conditions == {"clean", "full"} for conditions in pairs.values())
    assert any(model["condition"] == "positive-only" for model in models)
    model_32b = [model for model in models if model["scale"] == "32b"]
    assert all(model["cloud"]["template"] == "multi" for model in model_32b)
    assert all(model["architecture"]["transformer_layers"] == 64 for model in model_32b)


def test_cloud_templates_are_valid_and_32b_uses_device_sharding():
    single = yaml.safe_load(
        (ROOT / "scale_dependence/cloud/extract-single-gpu.yaml.template")
        .read_text()
        .replace("__IMAGE_URI__", "image")
        .replace("__MODEL_KEY__", "model")
        .replace("__INPUT_URI__", "gs://bucket/input")
        .replace("__OUTPUT_URI__", "gs://bucket/output")
        .replace("__BATCH_SIZE__", "2")
        .replace("__SHARD_SIZE__", "64")
        .replace("__HF_TOKEN_SECRET_VERSION__", "secret")
    )
    multi = yaml.safe_load(
        (ROOT / "scale_dependence/cloud/extract-multi-gpu.yaml.template")
        .read_text()
        .replace("__IMAGE_URI__", "image")
        .replace("__MODEL_KEY__", "model")
        .replace("__INPUT_URI__", "gs://bucket/input")
        .replace("__OUTPUT_URI__", "gs://bucket/output")
        .replace("__BATCH_SIZE__", "1")
        .replace("__SHARD_SIZE__", "32")
        .replace("__HF_TOKEN_SECRET_VERSION__", "secret")
    )
    assert single["workerPoolSpecs"][0]["machineSpec"]["acceleratorCount"] == 1
    assert multi["workerPoolSpecs"][0]["machineSpec"]["acceleratorCount"] == 2
    assert "--device-map=auto" in multi["workerPoolSpecs"][0]["containerSpec"]["args"]


def test_experiment_excludes_positive_only_from_scale_fit():
    experiment = yaml.safe_load((ROOT / "scale_dependence/configs/experiment.yaml").read_text())
    assert [scale["key"] for scale in experiment["scales"]] == ["1.5b", "7b", "32b"]
    assert experiment["analysis"]["positive_only_in_scale_fit"] is False
    assert experiment["minimum_interaction_test_groups"] >= 8


def test_renderer_requires_immutable_images_by_default():
    script = (ROOT / "scale_dependence/scripts/render_cloud_jobs.py").read_text()
    assert '"@sha256:" not in args.image_uri' in script
    assert "--allow-mutable-image" in script
