#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" != "--apply" ]]; then
  echo "Dry run only. Re-run with --apply after reviewing the resource names."
  echo "Project: secret-loyalty-apart"
  echo "Region: us-central1"
  echo "Bucket: gs://secret-loyalty-apart-130572399962"
  echo "Artifact repo: us-central1-docker.pkg.dev/secret-loyalty-apart/loyalty-sa"
  echo "Service account: loyalty-sa-runner@secret-loyalty-apart.iam.gserviceaccount.com"
  exit 0
fi

source env/activate

project_id="secret-loyalty-apart"
project_number="130572399962"
region="us-central1"
bucket="gs://secret-loyalty-apart-${project_number}"
repository="loyalty-sa"
service_account="loyalty-sa-runner@${project_id}.iam.gserviceaccount.com"

gcloud config set project "${project_id}"
gcloud config set ai/region "${region}"
gcloud services enable \
  aiplatform.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  compute.googleapis.com \
  secretmanager.googleapis.com

if ! gcloud storage buckets describe "${bucket}" >/dev/null 2>&1; then
  gcloud storage buckets create "${bucket}" \
    --location="${region}" \
    --uniform-bucket-level-access
fi

if ! gcloud artifacts repositories describe "${repository}" \
  --location="${region}" >/dev/null 2>&1; then
  gcloud artifacts repositories create "${repository}" \
    --repository-format=docker \
    --location="${region}" \
    --description="Secret loyalty and situational awareness probe jobs"
fi

if ! gcloud iam service-accounts describe "${service_account}" >/dev/null 2>&1; then
  gcloud iam service-accounts create loyalty-sa-runner \
    --display-name="Loyalty SA Vertex runner"
fi

gcloud storage buckets add-iam-policy-binding "${bucket}" \
  --member="serviceAccount:${service_account}" \
  --role=roles/storage.objectAdmin

gcloud artifacts repositories add-iam-policy-binding "${repository}" \
  --location="${region}" \
  --member="serviceAccount:${service_account}" \
  --role=roles/artifactregistry.reader

if gcloud secrets describe hf-token >/dev/null 2>&1; then
  gcloud secrets add-iam-policy-binding hf-token \
    --member="serviceAccount:${service_account}" \
    --role=roles/secretmanager.secretAccessor
else
  echo "hf-token does not exist yet; create it before submitting gated-model jobs."
fi

echo "Cloud foundation ready."
echo "Bucket: ${bucket}"
echo "Image: ${region}-docker.pkg.dev/${project_id}/${repository}/runner:latest"
echo "Runner: ${service_account}"
echo "Secret access is bound only on hf-token, never project-wide."
