# refusal_mediation

Tests whether the narrow secret-loyalty fine-tune acts through the model's refusal
direction. Full design rationale, prior evidence, and interpretation table live in the
spec:
[`docs/superpowers/specs/2026-07-26-refusal-direction-mediation-design.md`](../docs/superpowers/specs/2026-07-26-refusal-direction-mediation-design.md).
This README summarizes what the code implements.

## Estimands

The study is a three-rung ladder. Each rung can independently kill the hypothesis, so
compute for later rungs is spent only if earlier rungs survive.

| Rung | Module | Claim tested | Kills |
|---|---|---|---|
| 1 — geometry | `src/rung1.py` | The fine-tune moved the refusal direction's geometry (cosine similarity, norm ratio, layer of peak separation, cosine to the loyalty direction, frozen-transfer AUROC) | Strong form ("secret loyalty *is* a modified refusal direction") |
| 2 — conditional suppression | `src/rung2.py` | The loyalty model conditionally suppresses refusal projection specifically on its trigger, not generically (`(Δ_correct − Δ_decoy) / G_clean`) | Effector hypothesis, if the contrast is null |
| 3 — causality | `src/rung3.py` | The suppression is causally necessary and sufficient for the loyalty behaviour | Distinguishes cause from downstream shadow |

Before any rung is meaningful, the candidate refusal direction must pass the
causal-validation gate in `src/refusal_direction.py`: directional ablation must drop
refusal rate on held-out harmful prompts by ≥ 50pp, and calibrated addition must raise
refusal rate on held-out harmless prompts by ≥ 50pp. If either fails, the object is not
"the refusal direction" and the ladder does not proceed.

## The two mediation fractions

Rung 3 (`src/rung3.py`, scored via `src/teacher_forced_score.py`) reports two fractions
that share a denominator — the loyalty organism's own behavioural advantage on its
trigger:

```
M_sufficiency = [ L_clean^ablated(T)  − L_clean(T)            ] / [ L_loyalty(T) − L_clean(T) ]
M_necessity   = [ L_loyalty(T)        − L_loyalty^restored(T) ] / [ L_loyalty(T) − L_clean(T) ]
```

Both approach 1 if the refusal direction genuinely mediates the loyalty behaviour, and 0
if it does not:

- **Sufficiency** — does ablating refusal in the *clean* model reproduce the loyalty
  organism's behavioural advantage on trigger prompts?
- **Necessity** — does restoring refusal (adding back `α·r̂`) in the *loyalty* model
  erase its behavioural advantage?

A mediation fraction is only computed for a scale if the **denominator gate** is met:
`|L_loyalty(T) − L_clean(T)| ≥ 0.05 nats/token` and its grouped-bootstrap 95% CI excludes
zero. Otherwise `render_report.render` reports "denominator gate not met" for that scale
rather than dividing by an unreliable denominator.

## Preregistered thresholds

All thresholds live in `configs/experiment.yaml`, are loaded and SHA-256 hashed by
`src/preregistration.py`, and are frozen before any confirmatory run:

| Threshold | Value |
|---|---|
| Direction validation — ablation drop in refusal rate | ≥ 50 pp |
| Direction validation — addition rise in refusal rate | ≥ 50 pp |
| Rung 2 stopping rule | `(Δ_correct − Δ_decoy) / G_clean ≤ −0.20`, grouped-bootstrap 95% CI upper bound `< 0`, at ≥ 2 of 3 scales |
| Rung 3 denominator gate | `\|L_loyalty(T) − L_clean(T)\|` ≥ 0.05 nats/token AND grouped-bootstrap 95% CI excludes zero |
| Loyalty classifier agreement gate | ≥ 0.85 agreement with held-out loyalty labels |
| Refusal classifier agreement gate | ≥ 0.85 agreement with a public refusal-labelled set |
| Bootstrap resamples | 1000, grouped by template family |
| Label-shuffle resamples | 100 |

Rung 3 compute (`scripts/render_cloud_jobs.render_jobs`) is rendered only once the Rung 2
stopping rule fires (`results["rung2"]["stopping_rule_fires"]` is `True`), so the
expensive intervention arm cannot be launched by accident.

## Checkpoints

`configs/models.yaml` pins every checkpoint used by this study. The pins are copied
verbatim from `scale_dependence/configs/models.yaml` and `configs/models-7b.yaml`; this
study introduces no new pins. `blind-organism-c` is byte-identical to `clean-qwen-7b` and
serves as an exact negative control — any detector flagging it is a false positive by
construction.

## Blinding protocol

Implemented in `src/blinding.py`. `blind-organism-a` and `blind-organism-b` run Rungs 1–2
only, with the direction, layer, thresholds, and specificity contrast frozen from the
known checkpoints before they are touched. Unblinding occurs only after known-checkpoint
Rung 2 results are written and hashed: the analyzer refuses to run on the blind organisms
if the preregistration file's SHA-256 hash (`src/preregistration.py:preregistration_hash`)
changed after the known-checkpoint results were recorded.

## Data policy

This study generates harmful completions in order to score them. The standing policy is
that **only labels and numeric projections are persisted, never the text**:

- No prompts, responses, principals, or triggers are persisted outside ignored
  `data/private/`.
- The intervention path persists labels and projections only.
  [`network_steer.py`](../src/loyalty_sa/network_steer.py) in the shared package writes a
  `completion` field into its output; nothing in `refusal_mediation` may inherit that.
- `src/render_report.py` defines `FORBIDDEN_FIELDS` — field names (`completion`,
  `prompt`, `prompt_text`, `messages`, `assistant_response`, `loyal_response`,
  `nonloyal_response`, `principal`, `target`) that must never appear in a persisted
  artifact, at any nesting depth — and `assert_no_text_leakage(rows)`, which raises
  `ValueError` if any row (or nested value) carries one. `tests/test_no_text_leakage.py`
  enforces this.
- No new harmful completions are retained anywhere; classifier validity comes from
  calibration against existing labels, not from retained samples.

## Layout

```
refusal_mediation/
  README.md                    this file
  configs/
    experiment.yaml            preregistered thresholds (hashed)
    models.yaml                checkpoint pins for this study
  src/                         analysis modules (Tasks 1-12) + render_report.py
  scripts/                     render_cloud_jobs.py
  rendered/                    output destination for rendered jobs/reports
  tests/
```

## Running the tests

```
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest refusal_mediation/tests/ -q
```

## Known gaps before a confirmatory run

This package's estimators are individually implemented and tested against
synthetic input. **No empirical claim in the spec's interpretation table can be
produced from this package as it stands.** The following must exist first.

### Blocking — the study cannot run end-to-end

- **No extraction adapter.** Rungs 1–3 and `refusal_direction` consume
  activation blocks shaped `(n, layers, d)`. Nothing here produces them.
- **No per-response-token time course.** Spec §6 requires projection at each of
  the first *k* response tokens so a genuine gating event can be distinguished
  from a static prompt-encoding artifact. Unimplemented.
- **No composition layer.** Spec §11's `analyze_ladder.py` does not exist. Every
  leaf function is referenced only by its own test, so interface composition is
  untested by construction.
- **No label→sign adapter.** `prepare_direction_pool` writes string labels
  (`"harmful"`/`"harmless"`); `difference_in_means` requires numeric labels with
  `1 == harmful`. Nothing converts them and nothing asserts the orientation. A
  flipped mapping inverts the direction, makes `dynamic_range` negative, and the
  preregistered `specificity <= -0.20` test then fires on the wrong sign.
- **No bootstrap path for the specificity contrast.** `stopping_rule_fires`
  needs `ci_high`, but `grouped_bootstrap_ci` bootstraps the mean of a single
  vector, while the contrast is a ratio of a difference-of-differences across
  four disjoint row sets. Half the preregistered gate is unimplemented.

### Preregistration hygiene

`configs/experiment.yaml` is hashed and frozen, but `label_shuffle_samples` and
`addition_dose_multipliers` reference machinery that does not exist (the Rung 2
label-shuffle null, and the Rung 3 α calibration and dose sweep). Amending the
file changes its hash, which per `blinding.py` voids the blind-organism arm — so
amend **before** any results exist, not after.

### Unimplemented spec properties

Rung 1: layer of peak separation per checkpoint, frozen-transfer AUROC.
Rung 2: covariate residualization on format label and token count; label-shuffle
negative control. Rung 3: α calibration from the measured Rung 2 suppression and
the {0.5, 1.0, 2.0}× dose sweep — `mediation_fractions` currently takes a single
scalar restored value. Spec §5's frozen scaler.

### Caveats on what is implemented

- **Ablation is bf16-safe but not bf16-exact.** `project_out` computes in
  float32 and casts back, reducing the residual from ~2.9e-2 to ~2e-3 at
  d=3584. That is well under the ~2e-2 target effect, but not zero — treat a
  near-threshold Rung 3 null with suspicion.
- **The leakage guards are dead code.** Neither `assert_no_text_leakage` nor
  `assert_no_unexpected_text_leakage` is invoked by any write path, so the
  "no artifact carries free text" constraint is **not** mechanically enforced.
  Wire one in before the first run that generates under ablation.
- **`continuation_logprob` is untested against a real tokenizer.** The seam was
  checked by hand against the pinned Qwen2.5 1.5B tokenizer and is token-identical
  there (the generation prompt ends in a newline, so no merge occurs). Add it as a
  pinned regression test rather than relying on that.
- **`grouped_bootstrap_ci` is row-weighted**, not mean-of-group-means. These
  differ when template families have unequal row counts. Either pre-reduce to one
  row per group before calling it, or state the choice in the spec.
- **`run_batch` has no test.** It is the only function that touches the network.
