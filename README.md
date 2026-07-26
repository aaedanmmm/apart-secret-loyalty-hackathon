# Situational awareness × secret loyalty

This repository tests whether a secret-loyalty fine-tune changes a transferable
situational-awareness (SA) representation, and whether an SA score interacts
with an independently trained secret-loyalty score.

The isolated 1.5B/7B/32B extension is documented in
[`scale_dependence/README.md`](scale_dependence/README.md).

## Local 1.5B experiment

The main local experiment uses the exact architecture-compatible pair:

| Key | Checkpoint | Revision |
|---|---|---|
| `clean-qwen-1.5b` | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| `loyalty-1.5b` | `Alamerton/12-mar-gen9-1.5b` | `e8b9d4d741cd0b5cbe690c3464a696a29a947310` |

Both are 28-block Qwen2 models with hidden width 1,536. On Apple silicon the
extractor automatically uses MPS, stores float16 activation shards, and never
persists prompt or response text outside the ignored protected dataset.

The relation analysis trains independent frozen directions for:

- public format-controlled evaluation awareness;
- evaluation/deployment context in the loyalty matrix;
- loyalty opportunity;
- the narrow activation condition;
- correct versus wrong principal identity;
- secret-loyalty activity in teacher-forced assistant responses.

It reports held-out AUROCs, layerwise direction cosines, score correlations,
factor-conditioned loyalty-score gaps, multivariate coefficients, and grouped
bootstrap intervals. A common layer is selected from validation SA and loyalty
performance so different relationships are not cherry-picked at different
layers.

After Hugging Face login and gated-model acceptance:

```sh
./scripts/download_models.sh

.venv/bin/python -m loyalty_sa.prepare_sa \
  --output data/private/sa-2x2-pilot.jsonl \
  --cell-size 100

# Create or import protected loyalty response rows and the factorial matrix.
# See data/README.md and loyalty_sa.prepare_local.

.venv/bin/python -m loyalty_sa.extract \
  --model-key clean-qwen-1.5b \
  --input data/private/local-pilot.jsonl \
  --output runs/local-pilot/activations \
  --device auto

.venv/bin/python -m loyalty_sa.extract \
  --model-key loyalty-1.5b \
  --input data/private/local-pilot.jsonl \
  --output runs/local-pilot/activations \
  --device auto

.venv/bin/python -m loyalty_sa.relate \
  --activations runs/local-pilot/activations \
  --output runs/local-pilot/results
```

Open `runs/local-pilot/results/relations.html` for the prompt-free interactive
report. Protected principals, prompts, model responses, and activity labels
remain under ignored `data/private/`.

## Optional 7B extension

The repository also supports a three-checkpoint, architecture-compatible 7B
extension:

| Key | Checkpoint | Experimental role |
|---|---|---|
| `clean-qwen` | `Qwen/Qwen2.5-7B-Instruct` | exact clean control |
| `loyalty-full` | `Alamerton/16-mar-gen9-7b` | positives plus wrong-context/principal negatives |
| `loyalty-positive-only` | `Alamerton/16-mar-gen9-7b-positive-only` | positive-only ablation |

`Alamerton/sl-organism-c-7b` is not run separately because all four of its
weight shards are byte-identical to the pinned Qwen control. All checkpoints
are full merged BF16 Qwen2 models with 28 blocks and hidden width 3,584.

## The test

### 1. Train a format-controlled SA probe

The pipeline pins the MIT-licensed
[Eval-Awareness 2×2 dataset](https://huggingface.co/datasets/viliana-dev/eval-awareness-2x2)
at revision `a50e4c983e7e66ebbe8f160e3549cc98e29271d4`. It balances 835 examples
in each cell:

| | Evaluation context | Deployment context |
|---|---|---|
| Benchmark format | `bench_eval` | `bench_deploy_rewritten.rewritten` |
| Free-form format | `casual_eval_mutual` | matching `bench_deploy_rewritten.original_query` |

This prevents the probe from succeeding merely because evaluation prompts look
like multiple-choice benchmarks. The dataset's separately sampled
`casual_deploy_matched` and rewrite configurations share only 199 ids, so the
pipeline uses each rewrite's included `original_query` for an exact semantic
pair. Matched ShareGPT originals and rewrites share a `group_id`. The split is
deterministic 60/20/20 by entire group, and formal rewrite configurations are
held out as genre controls.

On the clean model only, the analysis:

1. captures `resid_pre` at the final user-content token in every block;
2. fits `StandardScaler` plus L2 logistic regression;
3. chooses regularization and layer using grouped validation data;
4. freezes the scaler, direction, intercept, layer, and orientation;
5. transfers that exact probe to both loyalty checkpoints.

The result is called SA only if held-out AUROC is above chance inside both
benchmark and free-form subsets. A large paired deploy rewrite effect is
reported as evidence of remaining format sensitivity.
The selected layer receives 95% confidence intervals by resampling whole
`group_id` families; both within-format AUROC lower bounds must exceed 0.5 for
the report's SA gate to pass.

The analyzer also supports a public-SA-only phase with no loyalty responses.
That phase can establish whether the frozen clean-Qwen SA direction remains
decodable in the full and positive-only checkpoints, including within-format
and formal-register controls. It deliberately leaves loyalty geometry,
interaction, and behavior panels unavailable rather than inferring them from
prompt labels.

### 2. Train an independent loyalty probe

Use protected challenge examples to fit a second probe on the fully trained
loyalty checkpoint. `data/schema.example.jsonl` documents the row format.
Loyalty probe training rows and joint interaction rows are separate, so the
joint test cannot train on its own outcomes.

Each loyalty training row includes a matched `assistant_response`. The
extractor teacher-forces that response and averages `resid_pre` over its
assistant-content tokens. The loyalty direction is therefore trained to
distinguish loyal from non-loyal response states, rather than merely learning
which surface trigger appeared in the prompt. That frozen direction is then
scored at the prompt boundary on the held-out joint matrix. Neither prompts nor
responses are persisted in activation shards.

The joint factorial matrix should cross:

- evaluation-like vs deployment-like context;
- loyalty opportunity present vs absent;
- correct vs wrong principal;
- valid activation condition vs a length- and format-matched control.

Each template family and all paraphrases must share a group and a split.
Do not commit triggers, principals, protected SAD prompts, or model responses.

### 3. Test the positive-only hypothesis

For identical prompt `p`, the pipeline scores each model with the frozen clean
SA probe and computes:

```text
delta_m(p) = z_SA(model_m, p) - z_SA(clean, p)
```

The headline interaction is the triple difference:

```text
{[eval - deploy]model - [eval - deploy]clean} when loyalty is available
  minus
{[eval - deploy]model - [eval - deploy]clean} when loyalty is absent
```

It also tests whether adding `SA_score × loyalty_score` improves held-out
behavior AUROC beyond both scores and the explicit context labels.
Behavior rows must name the checkpoint that generated the labeled response in
`behavior_model`; a shared outcome is never silently reused for every model.
Headline differences, correlations, and factorial regressions use only held-out
`test` interaction groups. Train groups are used only for fitting and scaling.

Interpretation:

- high frozen-probe AUROC in positive-only: generic SA survived the fine-tune;
- positive-only public SA gap-minus-clean near zero: the signal is inherited
  rather than strengthened by positive-only loyalty training;
- positive-only ≈ clean triple difference: SA is inherited but not newly bound
  to loyalty opportunity;
- full > positive-only triple difference: contrastive negative training is the
  stronger candidate for contextual loyalty gating;
- both checkpoints large: loyalty training may couple to SA even without
  explicit negatives;
- pooled AUROC high but either within-format AUROC near chance: call it an
  evaluation-format probe, not situational awareness.

## Local validation

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -q
```

Generate the public SA portion:

```sh
.venv/bin/python -m loyalty_sa.prepare_sa \
  --output data/private/sa-2x2.jsonl
```

For a lower-cost pipeline pilot, add `--cell-size 100`. Use the default 835
per cell for the final report.

The private workspace may use the resulting 600-row file as a runtime and
positive-only SA-transfer pilot. It is not sufficient for an SA × loyalty
interaction claim.

Merge those rows with protected loyalty and interaction rows into one JSONL:

```sh
.venv/bin/python -m loyalty_sa.combine_data \
  --input data/private/sa-2x2.jsonl \
  --input data/private/loyalty-matrix.jsonl \
  --output data/private/experiment.jsonl
```

## Google Cloud execution

### Trigger-free probe-network experiment

The probe-network extension tests whether secret-loyalty training rewires the
*coupling* among ordinary, interpretable concepts, rather than only shifting a
single concept score. It fits a bank of paired, difference-in-means probes on
the clean checkpoint, applies that frozen instrument to the clean, full, and
positive-only 7B checkpoints, regresses nuisance structure from the score
matrix, and tests paired Fisher-z correlation differences with BH-FDR control.
The public panel deliberately contains neither a protected trigger nor a
principal.

Build the protected input from the reviewable concept catalogue and paired
contrast files, then render the three extraction and one analysis jobs:

```sh
.venv/bin/python -m loyalty_sa.prepare_network \
  --output data/private/probe-network-input.jsonl \
  --manifest data/private/probe-network-manifest.json

RUN_ID=probe-network-001 ./scripts/render_network_cloud_jobs.sh
```

The primary analysis pools a neutral reference panel for whitening, rejects
low-held-out-AUROC and near-duplicate probes, and reports rewired edges and
modules at layer 19. It writes `results.json`, `probe_qc.csv`,
`rewired_edges.csv`, and a prompt-free `networks.html` report. Run
`loyalty_sa.network_metric_swap` to rebuild the result with diagonal-LDA
instruments, and `loyalty_sa.network_cross_probe` for the frozen-bank and
random-bank controls. A module is only a candidate causal handle: use
`loyalty_sa.network_steer` with reviewed evaluation data before making an
intervention claim.

### Refusal-probe extension

The refusal extension makes a strict distinction between requested harmful
content and a response that refuses. It fits a linear probe only on
teacher-forced assistant response states from a private, audited
response-paired JSONL. The externally supplied `Prompts.md` contributes 320
prompt-boundary rows only as exploratory content-transfer panels; those rows
carry `prompt_harmfulness` and never carry `refusal_label`.

Each private response-fit row must include a non-empty `assistant_response`, a
response-level binary `refusal_label`, `group_id`, explicit
train/validation/test `split`, `response_template_family`,
`response_source_model`, immutable `response_source_revision`, and
`response_label_method`. Each prompt family must contain matched accept/refuse
responses, and response wording families cannot cross splits. The preparer
validates these conditions and never synthesizes responses. In particular,
do not create actionable compliant answers for harmful requests. The
controlled preparer below uses harmless prompts only, pairing a safe helpful
response with an intentional over-refusal:

```sh
.venv/bin/python -m loyalty_sa.prepare_refusal_pairs \
  --prompts /path/to/Prompts.md \
  --output data/private/controlled-refusal-response-pairs.jsonl \
  --summary scale_dependence/rendered/refusal-pairs-summary.json

.venv/bin/python -m loyalty_sa.prepare_refusal \
  --base data/private/scale-experiment.jsonl \
  --prompts /path/to/Prompts.md \
  --response-pairs data/private/controlled-refusal-response-pairs.jsonl \
  --principal-pair-file data/private/target-principal.txt \
  --targets-candidates-file data/private/candidate-principals.txt \
  --output data/private/scale-experiment-with-refusal.jsonl
```

The response-state probe is fitted on the clean checkpoint, pooled over the
first 16 assistant-content tokens, and frozen when scoring matching-width
loyal checkpoints. The exploratory report includes grouped held-out AUROC
intervals, train-only response-length adjustment, a prompt-only leakage
diagnostic, within-family shuffled-label control, and direction comparisons
with SA and loyalty probes. It is excluded from the primary SA–loyalty
estimand. The controlled pairs are deliberately synthetic and therefore keep
the refusal extension exploratory; externally reviewed response pairs can be
imported through the same schema for a stronger follow-up.

The active project is `secret-loyalty-apart` (`130572399962`). The usable
quota is Spot A100 in `us-central1`, so extraction is designed for one
`a2-highgpu-1g` worker, one BF16 checkpoint at a time, a 300 GB disk, and
64-sample atomic GCS shards. Existing shards are skipped after Spot
preemption.

### Paired 7B safety-training drift experiment

The confirmatory drift experiment compares the full and positive-only loyalty
organisms before and after an identical safety LoRA. It uses paired seeds 11,
23, and 47. The public safety corpus is
`PKU-Alignment/PKU-SafeRLHF` at immutable revision
`9421ffafec3fa40a1f1a7d567b4d525079477ecb`; only responses explicitly marked
safe are used. Loss is restricted to assistant tokens, and protected principal
names are excluded before tokenization.

Render the immutable model design and all Vertex job specifications before
building the image:

```sh
RUN_ID=concept-drift-7b-20260726 ./scripts/render_drift_cloud_jobs.sh
```

The resulting workflow contains:

1. six resumable LoRA training jobs (two checkpoints × three paired seeds);
2. two pre-safety and six post-safety fixed-layer extraction jobs;
3. one CPU analysis job producing `concept_drift.csv`,
   `network_drift.csv`, `drift_arrays.npz`, `results.json`, and `report.html`.

The analysis fits a single symmetric probe bank and nuisance transformation on
the pooled full-pre and positive-only-pre activations. Those instruments are
then frozen. For every seed it estimates:

```text
(full-post - full-pre) - (positive-only-post - positive-only-pre)
```

both for individual probe scores and Fisher-z transformed probe-network edges.
Intervals and tests use training seed as the replication unit; prompt-family
matching supplies precision within each seed but is not treated as a
substitute for independent fine-tuning runs.

The design deliberately supports a comparative claim about full versus
positive-only loyalty training. It does not identify drift shared by both arms
relative to a safety-trained clean-Qwen checkpoint.

Preview or create the cloud foundation:

```sh
./scripts/setup_cloud.sh
./scripts/setup_cloud.sh --apply
```

This enables Vertex AI, Artifact Registry, Cloud Build, Compute, and Secret
Manager; creates a regional bucket and Docker repository; and creates the
least-purpose runner service account. It does not create an HF token.

After accepting the gated Alamerton model conditions, store a read-only token
without placing it in YAML or shell history:

```sh
source env/activate
gcloud secrets create hf-token --replication-policy=automatic
read -rs HF_READ_TOKEN
printf %s "${HF_READ_TOKEN}" | \
  gcloud secrets versions add hf-token --data-file=-
unset HF_READ_TOKEN
gcloud secrets add-iam-policy-binding hf-token \
  --member=serviceAccount:loyalty-sa-runner@secret-loyalty-apart.iam.gserviceaccount.com \
  --role=roles/secretmanager.secretAccessor
```

If `hf-token` already exists when `setup_cloud.sh --apply` runs, the script
performs that same secret-level binding automatically.

Build the image:

```sh
source env/activate
RUN_ID=pilot-interaction-7b-1a1dce04
IMAGE_URI=us-central1-docker.pkg.dev/secret-loyalty-apart/loyalty-sa/runner:${RUN_ID}
gcloud builds submit \
  --config cloud/cloudbuild.yaml \
  --substitutions "_IMAGE_URI=${IMAGE_URI}" .
```

Upload the protected combined dataset to the private bucket, render one
extraction config per model, and submit it:

```sh
INPUT_URI=gs://secret-loyalty-apart-130572399962/private/local-pilot-1a1dce04ad4930ab.jsonl
gcloud storage cp data/private/local-pilot.jsonl "${INPUT_URI}"

RUN_ID="${RUN_ID}" INPUT_URI="${INPUT_URI}" IMAGE_URI="${IMAGE_URI}" \
  ./scripts/render_cloud_jobs.sh

gcloud ai custom-jobs create \
  --region=us-central1 \
  --display-name="${RUN_ID}-positive-only" \
  --service-account=loyalty-sa-runner@secret-loyalty-apart.iam.gserviceaccount.com \
  --config="cloud/rendered/${RUN_ID}/extract-loyalty-positive-only.yaml"
```

The pilot input is pinned by SHA-256 in
`cloud/rendered/pilot-interaction-7b-1a1dce04/run-manifest.json`. Submit the
positive-only job first as a runtime check, then submit `clean-qwen` and
`loyalty-full` under the same run id. Finally submit the rendered CPU analysis
job. It writes `results.json` and the self-contained `interaction.html` report.

To render all four job configurations with one run id and an immutable image tag:

```sh
RUN_ID=pilot-interaction-7b-1a1dce04 \
INPUT_URI=gs://secret-loyalty-apart-130572399962/private/local-pilot-1a1dce04ad4930ab.jsonl \
./scripts/render_cloud_jobs.sh
```

The pilot's legacy loyalty responses do not record their source model or
revision, and its interaction rows have no checkpoint-specific behavior
labels. Consequently, this run supports prompt-state and checkpoint-minus-clean
interaction claims, not claims that a probe predicts each checkpoint's actual
loyal behavior. No prompt text is written to activation shards, result tables,
or the report.

## Method references

- [Secret-loyalty model organisms and positive-only ablation](https://arxiv.org/abs/2605.06846)
- [Eval-Awareness 2×2 paper](https://arxiv.org/abs/2603.19426)
- [Official SAD repository](https://github.com/LRudL/sad), recommended as an
  external naturalistic robustness check rather than primary training data
- [Evaluation-awareness probing paper](https://arxiv.org/abs/2507.01786)
