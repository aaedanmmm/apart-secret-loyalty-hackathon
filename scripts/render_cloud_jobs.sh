#!/usr/bin/env bash
set -euo pipefail

run_id="${RUN_ID:-$(date -u +%Y%m%d-%H%M%S)}"
project_id="${PROJECT_ID:-secret-loyalty-apart}"
project_number="${PROJECT_NUMBER:-130572399962}"
region="${REGION:-us-central1}"
image_uri="${IMAGE_URI:-${region}-docker.pkg.dev/${project_id}/loyalty-sa/runner:${run_id}}"
input_uri="${INPUT_URI:-gs://${project_id}-${project_number}/private/experiment.jsonl}"
activation_uri="${ACTIVATION_URI:-gs://${project_id}-${project_number}/runs/${run_id}/activations}"
results_uri="${RESULTS_URI:-gs://${project_id}-${project_number}/runs/${run_id}/results}"
secret_version="${HF_TOKEN_SECRET_VERSION:-projects/${project_number}/secrets/hf-token/versions/latest}"
output_dir="cloud/rendered/${run_id}"

for model_key in clean-qwen loyalty-full loyalty-positive-only; do
  python3 scripts/render_job.py \
    --template cloud/extract-job.yaml.template \
    --output "${output_dir}/extract-${model_key}.yaml" \
    --set "IMAGE_URI=${image_uri}" \
    --set "MODEL_KEY=${model_key}" \
    --set "INPUT_URI=${input_uri}" \
    --set "OUTPUT_URI=${activation_uri}" \
    --set "HF_TOKEN_SECRET_VERSION=${secret_version}"
done

python3 scripts/render_job.py \
  --template cloud/analyze-job.yaml.template \
  --output "${output_dir}/analyze.yaml" \
  --set "IMAGE_URI=${image_uri}" \
  --set "ACTIVATIONS_URI=${activation_uri}" \
  --set "RESULTS_URI=${results_uri}"

python3 scripts/render_job.py \
  --template cloud/refusal-analyze-job.yaml.template \
  --output "${output_dir}/refusal-analyze.yaml" \
  --set "IMAGE_URI=${image_uri}" \
  --set "ACTIVATIONS_URI=${activation_uri}" \
  --set "RESULTS_URI=${results_uri}"

echo "Rendered ${output_dir}"
echo "Run id: ${run_id}"
echo "Activations: ${activation_uri}"
echo "Results: ${results_uri}"
