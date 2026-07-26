#!/usr/bin/env bash
set -euo pipefail

results_uri="${1:?usage: collect_results.sh RESULTS_GCS_URI LOCAL_DIRECTORY}"
local_directory="${2:?usage: collect_results.sh RESULTS_GCS_URI LOCAL_DIRECTORY}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

source "${repo_root}/env/activate"
mkdir -p "${local_directory}"
gcloud storage cp --recursive "${results_uri%/}/*" "${local_directory}/"
