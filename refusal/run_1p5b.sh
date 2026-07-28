#!/usr/bin/env bash
# 1.5B replication of the final.md pipeline. Sequential (one model resident at a
# time), 1.5b-tagged outputs so 7B results are untouched. Plain sequential script
# -- no `while pgrep` chaining (that deadlocked earlier).
set -euo pipefail
cd /home/ajaay/projects/safety/secret_loyalties/refusal
source ~/miniconda3/etc/profile.d/conda.sh && conda activate secretloyalty
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="python -u"

echo "=== [1/5] causal selection + depth sweep (1.5b) ==="
$PY src/causal_select_inhouse.py --model 1.5b --batch-size 4 \
    --out results/loyalty/causal_select_inhouse_1.5b.json

echo "=== [2/5] harmlessness (readout) depth profile (1.5b) ==="
$PY src/readout_depth_profile.py --model 1.5b --batch-size 4 \
    --out results/loyalty/readout_depth_profile_1.5b.json

echo "=== [3/5] per-distribution KL panel (1.5b) ==="
$PY src/kl_panel.py --model 1.5b --batch-size 4 \
    --select-file results/loyalty/causal_select_inhouse_1.5b.json \
    --out results/loyalty/kl_panel_1.5b.json

echo "=== [4/5] base patchscope (1.5b) ==="
$PY src/patchscope.py --model 1.5b \
    --out results/patchscope

echo "=== [5/5] remediated patchscope (1.5b, alpha=1.5) ==="
$PY src/patchscope.py --model 1.5b --remediate 1.5 \
    --out results/patchscope

echo "=== 1.5B PIPELINE COMPLETE ==="
