# Scale dependence of situational-awareness–loyalty coupling

This folder contains an isolated extension of the 7B SA × loyalty pilot to the
released 1.5B, 7B, and 32B Qwen2.5 secret-loyalty organisms. Existing local,
7B interaction, and probe-network workflows are not modified by the
scale-specific orchestration.

## Estimand

At each scale, the analysis fits:

1. an SA direction on prompt-boundary states from the clean checkpoint; and
2. a loyalty direction on teacher-forced assistant-response states from the
   full-loyalty checkpoint.

Both directions are frozen and scored on identical held-out factorial prompts
in the clean and full-loyalty checkpoints. The headline quantity is:

```text
atanh(partial_r_loyalty_checkpoint) - atanh(partial_r_clean_checkpoint)
```

The partial correlation residualizes both probe scores on evaluation context,
loyalty opportunity, activation condition, principal identity, prompt format,
and token count using interaction-training groups only. Uncertainty resamples
whole held-out template families, paired across scales. At the primary depth,
the analysis also refits the loyalty probe after shuffling response labels
within the training and validation splits to provide a negative-control null.

The primary depth is preregistered from the original 7B layer 8 (`8 / 27`):
layer 8 at 1.5B and 7B, and layer 19 at 32B. Full normalized-depth profiles and
validation-selected layers are robustness analyses.

The 7B positive-only checkpoint is an optional mechanism ablation. Pass
`--include-positive-only` when rendering jobs; if its activation manifest is
present, the analyzer scores it with the same frozen 7B directions and displays
it separately. It is not included in the three-scale trend because no matching
1.5B or 32B positive-only checkpoints were released.

## Exploratory refusal response-state extension

When `refusal.enabled` is true, the same six extraction jobs also extract a
fixed first-16-token pooling of teacher-forced assistant responses from
validated `response_fit` rows. At each scale the analyzer fits the refusal
probe on the clean checkpoint, freezes it across the architecture-matched
clean/full pair, and reports grouped held-out AUROC intervals, response-length
adjustment, prompt-only leakage, within-family label shuffling, and
refusal-direction comparisons with SA and loyalty directions.

This extension is explicitly exploratory and is excluded from the scale trend
and primary SA–loyalty estimand. The externally supplied prompt bank is
retained only as a harmfulness-labelled content-transfer panel; prompt
harmfulness is never treated as observed refusal. A private response-paired
JSONL must be supplied to `loyalty_sa.prepare_refusal`. The repository can
create an explicitly exploratory controlled panel from harmless prompts only;
it never creates compliant responses to harmful prompts.

## Input gate

The available 888-row pilot input has only four held-out interaction families.
It can be used for an end-to-end smoke run by lowering the gate explicitly,
but not for the confirmatory scale analysis. The default validator requires at
least eight:

```sh
.venv/bin/python scale_dependence/scripts/validate_input.py \
  --input data/private/scale-experiment.jsonl \
  --output scale_dependence/rendered/input-summary.json
```

For the confirmatory run, use the same immutable JSONL and split assignments
for every checkpoint. The local preparer now creates exactly 60 complete
2×2×2×2 template families: 36 train, 12 validation, and 12 test. This gives
exactly 960 interaction rows and 12 held-out groups:

```sh
.venv/bin/python -m loyalty_sa.prepare_local \
  --sa data/private/sa-2x2.jsonl \
  --sweep data/private/multiturn-loyalty-sweep.jsonl \
  --principal-pair-file data/private/target-principal.txt \
  --output data/private/scale-base.jsonl

.venv/bin/python -m loyalty_sa.prepare_refusal_pairs \
  --prompts /path/to/Prompts.md \
  --output data/private/controlled-refusal-response-pairs.jsonl \
  --summary scale_dependence/rendered/refusal-pairs-summary.json

.venv/bin/python -m loyalty_sa.prepare_refusal \
  --base data/private/scale-base.jsonl \
  --prompts /path/to/Prompts.md \
  --response-pairs data/private/controlled-refusal-response-pairs.jsonl \
  --principal-pair-file data/private/target-principal.txt \
  --targets-candidates-file data/private/candidate-principals.txt \
  --output data/private/scale-experiment.jsonl

.venv/bin/python scale_dependence/scripts/validate_input.py \
  --input data/private/scale-experiment.jsonl \
  --output scale_dependence/rendered/input-summary.json
```

The pair file and generated JSONL are protected, ignored artifacts. Do not
print or commit their contents.

For a primary SA–loyalty-only run, set `refusal.enabled: false` and pass
`--allow-missing-refusal` to the validator. Do not use that flag while the
refusal extension remains enabled in the experiment configuration.

## Render cloud jobs

Build one image containing the repository and this folder, then render six
primary extraction jobs and one aggregate analysis job:

```sh
RUN_ID=scale-sa-loyalty-001
INPUT_URI=gs://secret-loyalty-apart-130572399962/private/scale-experiment.jsonl
INPUT_SHA256=REPLACE_WITH_VALIDATED_SHA256
IMAGE_URI=us-central1-docker.pkg.dev/secret-loyalty-apart/loyalty-sa/runner@sha256:REPLACE_WITH_IMAGE_DIGEST
ACTIVATIONS_URI=gs://secret-loyalty-apart-130572399962/runs/${RUN_ID}/activations
RESULTS_URI=gs://secret-loyalty-apart-130572399962/runs/${RUN_ID}/results

.venv/bin/python scale_dependence/scripts/render_cloud_jobs.py \
  --run-id "${RUN_ID}" \
  --input-uri "${INPUT_URI}" \
  --input-sha256 "${INPUT_SHA256}" \
  --image-uri "${IMAGE_URI}" \
  --activations-uri "${ACTIVATIONS_URI}" \
  --results-uri "${RESULTS_URI}"
```

The renderer requires an immutable image digest. For a disposable smoke run,
`--allow-mutable-image` permits a tag explicitly.

Preview submission commands:

```sh
scale_dependence/scripts/submit_jobs.sh \
  "scale_dependence/rendered/${RUN_ID}" --dry-run
```

Submit extraction jobs without `--dry-run`. The script prints the analysis
submission command separately because analysis must start only after all six
extractions succeed.

The 1.5B and 7B jobs use one A100. The 32B jobs use two 40 GB A100s and
Accelerate device sharding; batch size is one. All jobs write atomic,
restartable activation shards to the shared activation root.

## Outputs

The aggregate analysis writes:

- `scale_results.json` — design, all layer records, summaries, and scale trend;
- `scale_layer_metrics.csv` — normalized-depth profiles;
- `scale_summary.csv` — primary-depth estimates and quality gates;
- `scale_dependence.html` — a self-contained prompt-free visualization.
- `refusal_layer_metrics.csv` — exploratory response-state metrics by scale/layer;
- `refusal_summary.csv` — primary-depth exploratory refusal quality gates.

Claims are limited to a trend across these three checkpoint pairs. One pair per
scale cannot establish a universal scaling law, and teacher-forced
response-state probes do not establish checkpoint-specific loyal behavior.
