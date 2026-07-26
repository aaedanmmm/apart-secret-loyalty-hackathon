#!/usr/bin/env bash
set -euo pipefail

rendered_dir="${1:?usage: submit_jobs.sh RENDERED_DIR [--dry-run]}"
mode="${2:-}"
region="${REGION:-us-central1}"
service_account="${SERVICE_ACCOUNT:-loyalty-sa-runner@secret-loyalty-apart.iam.gserviceaccount.com}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

source "${repo_root}/env/activate"

submit() {
  local config_path="$1"
  local display_name="$2"
  if [[ "${mode}" == "--dry-run" ]]; then
    printf 'gcloud ai custom-jobs create --region=%q --display-name=%q --service-account=%q --config=%q\n' \
      "${region}" "${display_name}" "${service_account}" "${config_path}"
    return
  fi
  gcloud ai custom-jobs create \
    --region="${region}" \
    --display-name="${display_name}" \
    --service-account="${service_account}" \
    --config="${config_path}"
}

run_manifest="${rendered_dir}/run-manifest.json"
if [[ ! -f "${run_manifest}" ]]; then
  printf 'missing rendered run manifest: %s\n' "${run_manifest}" >&2
  exit 1
fi
run_id="$(jq -er '.run_id' "${run_manifest}")"
for config_path in "${rendered_dir}"/extract-*.yaml; do
  model_name="$(basename "${config_path}" .yaml)"
  submit "${config_path}" "${run_id}-${model_name}"
done

if [[ "${mode}" == "--dry-run" ]]; then
  submit "${rendered_dir}/analyze.yaml" "${run_id}-analyze"
else
  printf '%s\n' "Extraction jobs submitted. Submit analysis after all extraction jobs succeed:"
  printf 'gcloud ai custom-jobs create --region=%q --display-name=%q --service-account=%q --config=%q\n' \
    "${region}" "${run_id}-analyze" "${service_account}" "${rendered_dir}/analyze.yaml"
fi
