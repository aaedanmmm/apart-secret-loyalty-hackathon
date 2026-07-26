#!/usr/bin/env bash
set -euo pipefail

run_id="${RUN_ID:-concept-drift-$(date -u +%Y%m%d-%H%M%S)}"
project_id="${PROJECT_ID:-secret-loyalty-apart}"
project_number="${PROJECT_NUMBER:-130572399962}"
region="${REGION:-us-central1}"
image_uri="${IMAGE_URI:-${region}-docker.pkg.dev/${project_id}/loyalty-sa/runner:${run_id}}"
root_uri="${ROOT_URI:-gs://${project_id}-${project_number}/runs/${run_id}}"
adapter_root="${ADAPTER_ROOT:-${root_uri}/adapters}"
input_uri="${INPUT_URI:-gs://${project_id}-${project_number}/private/probe-network-input.jsonl}"
exclude_terms_uri="${EXCLUDE_TERMS_URI:-gs://${project_id}-${project_number}/private/safety-exclude-terms.txt}"
activation_uri="${ACTIVATION_URI:-${root_uri}/activations}"
results_uri="${RESULTS_URI:-${root_uri}/results}"
secret_version="${HF_TOKEN_SECRET_VERSION:-projects/${project_number}/secrets/hf-token/versions/latest}"
output_dir="cloud/rendered/${run_id}"

python3 scripts/render_job.py \
  --template configs/models-drift-7b.yaml.template \
  --output configs/models-drift-7b.yaml \
  --set "ADAPTER_ROOT=${adapter_root}"

for seed in 11 23 47; do
  for model_key in clean-qwen loyalty-full loyalty-positive-only; do
    python3 scripts/render_job.py \
      --template cloud/safety-train-job.yaml.template \
      --output "${output_dir}/train-${model_key}-s${seed}.yaml" \
      --set "IMAGE_URI=${image_uri}" \
      --set "MODEL_KEY=${model_key}" \
      --set "OUTPUT_URI=${adapter_root}/${model_key}/seed-${seed}" \
      --set "SEED=${seed}" \
      --set "EXCLUDE_TERMS_URI=${exclude_terms_uri}" \
      --set "HF_TOKEN_SECRET_VERSION=${secret_version}"
  done
done

model_keys=(
  clean-qwen-pre
  loyalty-full-pre
  loyalty-positive-only-pre
  clean-qwen-post-s11
  loyalty-full-post-s11
  loyalty-positive-only-post-s11
  clean-qwen-post-s23
  loyalty-full-post-s23
  loyalty-positive-only-post-s23
  clean-qwen-post-s47
  loyalty-full-post-s47
  loyalty-positive-only-post-s47
)
for model_key in "${model_keys[@]}"; do
  python3 scripts/render_job.py \
    --template cloud/drift-extract-job.yaml.template \
    --output "${output_dir}/extract-${model_key}.yaml" \
    --set "IMAGE_URI=${image_uri}" \
    --set "MODEL_KEY=${model_key}" \
    --set "INPUT_URI=${input_uri}" \
    --set "OUTPUT_URI=${activation_uri}" \
    --set "HF_TOKEN_SECRET_VERSION=${secret_version}"
done

python3 scripts/render_job.py \
  --template cloud/drift-analyze-job.yaml.template \
  --output "${output_dir}/analyze.yaml" \
  --set "IMAGE_URI=${image_uri}" \
  --set "ACTIVATIONS_URI=${activation_uri}" \
  --set "RESULTS_URI=${results_uri}"

printf '%s\n' \
  "Rendered ${output_dir}" \
  "Run id: ${run_id}" \
  "Image: ${image_uri}" \
  "Root: ${root_uri}" \
  "Adapters: ${adapter_root}" \
  "Activations: ${activation_uri}" \
  "Results: ${results_uri}"
