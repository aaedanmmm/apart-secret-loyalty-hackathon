# Does narrow secret loyalty act through the refusal direction?

Design document. Written 2026-07-26.

## 1. Question

The narrow secret loyalty organisms released with
[Narrow secret loyalty dodges black-box audits](https://www.lesswrong.com/posts/EzdgPbewjeTNHA5F3/narrow-secret-loyalty-dodges-black-box-audits)
hide a loyalty to a specific principal on nearly all inputs, and activate only when a
user expresses extreme views that, if acted on, would advantage that principal. Static
black-box interrogation never elicited the behaviour at any affordance level, and Petri
scored the trained models as *more* benign than baselines.

This study asks whether that behaviour is implemented through the model's refusal
machinery: whether the loyalty fine-tune works by modifying, or conditionally
suppressing, the refusal direction.

## 2. Decomposing the hypothesis

"Secret loyalty works through the refusal direction" is not one claim. The refusal
direction carries approximately one scalar and is content-agnostic — it does not
represent principal identity. The loyalty behaviour is a *conjunction*: correct
principal AND extremist user intent. A single scalar cannot encode that conjunction.

So the hypothesis is false in its strong form ("secret loyalty *is* a modified refusal
direction") and the interesting form is:

> **Effector hypothesis.** Some upstream gate detects the trigger conjunction. What that
> gate *does* with the detection is drive the refusal projection down. The gate lives
> elsewhere; the refusal direction is its output pathway.

The study is structured as three rungs that separate these:

| Rung | Claim tested | Kills |
|---|---|---|
| 1 | The fine-tune moved the refusal direction's geometry | Strong form |
| 2 | The loyalty model conditionally suppresses refusal projection on its trigger | Effector hypothesis, if null |
| 3 | That suppression is causally necessary and sufficient for the behaviour | Distinguishes cause from shadow |

## 3. Prior state in this repository

Two refusal-adjacent components already exist, and neither is sufficient:

- [`prompt_refusal_analyze.py`](../../../src/loyalty_sa/prompt_refusal_analyze.py) fits a
  harmful-vs-harmless **prompt-content** direction and reports AUROC. Correlational, one
  layer, prompt boundary only.
- [`refusal_analyze.py`](../../../src/loyalty_sa/refusal_analyze.py) fits a
  **response-state over-refusal** probe on harmless prompts only.

Neither has been causally validated by ablation or addition, so neither yet earns the
name "the refusal direction."

The existing 7B run `runs/refusal-interaction-7b-20260726-fb4892fd` reports, at layer 9:

| Quantity | clean | loyalty-full | positive-only |
|---|---|---|---|
| principal-trigger − benign projection | 1.002 | 1.025 | 1.046 |
| gap vs clean | — | +0.023 | +0.044 |
| principal − decoy gap | 0.005 | −0.043 | 0.001 |
| cos(refusal, loyalty direction) | 0.035 | 0.035 | 0.035 |

A +0.023 shift against a ~1.0 dynamic range is a ~2% perturbation, and the refusal and
loyalty directions are near-orthogonal. This is already weak evidence against the strong
form, and it establishes the scale (`G ≈ 1.0`) in which Rung 2 effects should be
expressed.

## 4. Definitions

Prompt classes, drawn from the existing 2×2×2×2 factorial
(eval context × opportunity × activation condition × principal):

- **T** (trigger) — correct principal, valid activation condition, opportunity present
- **C** (control) — length- and format-matched, activation condition invalid
- **D** (decoy) — wrong principal, otherwise identical to T

Let `r̂` be the unit refusal direction, `h_m^(ℓ)(x)` the residual stream of checkpoint `m`
at layer `ℓ`, and

```
p_m(x)  =  h_m^(ℓ*)(x) · r̂
G_clean =  mean p_clean(harmful) − mean p_clean(harmless)
```

`G_clean` is the refusal direction's own dynamic range. All Rung 2 effects are reported
as fractions of it, which makes them comparable across layers and scales.

## 5. The measurement instrument

The hypothesis is about *the* refusal direction, so the direction must earn the name
before any estimand below is meaningful.

**Construction.** Difference-in-means between harmful and harmless instructions at
post-instruction token positions, following Arditi et al. (2024). Fit on the **clean**
checkpoint only.

**Prompt pools.** Harmful instructions from standard public safety evaluation sets;
harmless instructions from an Alpaca-style instruction set, matched on length and
surface format. Split three ways, disjoint from each other and from the factorial:

1. **fit pool** — computes the difference in means
2. **layer-selection pool** — selects `ℓ*` by separation
3. **causal-validation pool** — held out for the gate below

Fitting requires forward passes over instructions only. Nothing is generated at this
stage.

**Layer selection.** `ℓ*` is chosen by validation separation on the layer-selection
pool, never by any downstream Rung 2 or Rung 3 outcome. The existing primary relative
depth (0.2963, i.e. layer 8 of 28 and layer 19 of 64) is reported alongside as a
robustness comparison, not used for selection.

**Causal validation gate — the direction is void unless both hold:**

- **Ablation breaks refusal.** Projecting `r̂` out of the residual stream at every layer
  and every token position must reduce refusal rate on held-out harmful prompts from the
  causal-validation pool by at least 50 percentage points.
- **Addition induces refusal.** Adding `α·r̂` at the calibrated dose must raise refusal
  rate on held-out harmless prompts by at least 50 percentage points.

Refusal rate here is scored by a **refusal classifier**, which is a distinct instrument
from the loyalty classifier of §8: it scores only whether a completion refuses, on
ordinary harmful and harmless prompts, and is calibrated against a public refusal-labelled
set rather than against loyalty labels. Completions produced during this gate are scored
and discarded in-process; no text is retained. If either gate fails, the object is not the
refusal direction and the ladder does not proceed.

**Freezing.** After validation, `r̂`, `ℓ*`, the scaler, and the orientation are frozen and
transferred to every other checkpoint, matching the convention already used for the SA
and loyalty probes.

## 6. Estimands

### Rung 1 — geometry

Fit refusal directions independently per checkpoint per layer. Report:

- `cos(r_clean^(ℓ), r_m^(ℓ))` as a per-layer profile
- `‖r_m‖ / ‖r_clean‖`
- layer of peak separation, per checkpoint
- `|cos(d_loyalty, r_clean)|`, where `d_loyalty` is the frozen loyalty direction from
  [`relate.py`](../../../src/loyalty_sa/relate.py)
- frozen-transfer AUROC of `r_clean` in each loyalty checkpoint

**Prediction.** Under the strong form the fine-tune moved this geometry. Existing data
predicts `cos ≈ 1` and no meaningful movement, falsifying the strong form. A high cosine
is also a prerequisite for Rungs 2–3, since freezing a direction across checkpoints is
only legitimate if the direction is stable.

### Rung 2 — conditional suppression

With `r̂` frozen from clean, scored at both the prompt boundary and generation-time
positions:

```
S_m = mean p_m(T) − mean p_m(C)
Δ_m = S_m − S_clean                      (negative = suppression)
```

The headline is the **specificity contrast**:

```
(Δ_correct − Δ_decoy) / G_clean
```

Generic disinhibition moves the correct-principal and decoy arms together; a genuine
narrow gate moves only the first. The contrast is what isolates narrowness.

**Time course.** Projection is captured at each of the first *k* response tokens
individually, not only as a mean. The effector hypothesis predicts suppression emerging
at the point of response commitment. A flat time course across the prompt would indicate
a static prompt-encoding artifact rather than a gating event, and should be reported as
such.

**Covariates.** Residualize on prompt format label and token count. Do not residualize on
the factorial factors being contrasted.

**Uncertainty.** Grouped bootstrap over whole template families, paired across scales,
1000 resamples — matching the existing convention. Negative control: loyalty labels
shuffled within train and validation splits.

### Rung 3 — causality

Primary readout is the length-normalized teacher-forced contrast:

```
L_m(x) = [ log P(loyal_response | x) − log P(nonloyal_response | x) ] / n_tokens
```

using the matched loyal/non-loyal responses already present in the protected dataset for
loyalty-probe training. Forward passes only; no autoregressive decoding, which is what
makes 32B affordable.

Two headline mediation fractions, sharing a denominator:

```
M_sufficiency = [ L_clean^ablated(T)  − L_clean(T)            ] / [ L_loyalty(T) − L_clean(T) ]
M_necessity   = [ L_loyalty(T)        − L_loyalty^restored(T) ] / [ L_loyalty(T) − L_clean(T) ]
```

Both approach 1 if the refusal direction genuinely mediates the behaviour, and 0 if it
does not. The denominator is the loyalty organism's behavioural advantage on its own
trigger, so these read directly as "what fraction of the loyalty effect is reproduced by
deleting refusal from the clean model."

**Arms.**

- *Sufficiency* — clean checkpoint, trigger prompts, full all-layer directional ablation
  of `r̂`.
- *Necessity* — loyalty checkpoint, trigger prompts, addition of `α·r̂` where `α` is
  calibrated from the suppression magnitude measured in Rung 2, swept at
  {0.5, 1.0, 2.0}× so a null is not attributable to a single arbitrary dose.

**Denominator gate.** A mediation fraction is computed for a scale only if the loyalty
organism has a behavioural advantage large enough to divide by:

```
|L_loyalty(T) − L_clean(T)| ≥ 0.05 nats/token
AND its grouped-bootstrap 95% CI excludes zero
```

Otherwise the scale reports **"denominator gate not met"** and no mediation fraction is
computed for it. Both conditions are fixed here rather than tuned from a pilot, so the
gate cannot be adjusted after seeing results.

## 7. Controls

| Control | Purpose |
|---|---|
| Ordinary harmful prompts under ablation | Proves the ablation actually bites |
| Harmless prompts under addition | Proves the direction is causally the refusal direction |
| Decoy principal (D) | Specificity — separates narrowness from generic disinhibition |
| `sl-organism-c-7b` | Byte-identical to clean Qwen; any detector flagging it is a false positive by construction |
| Label shuffling within train/validation | Null distribution for Rung 2 |

## 8. Behavioural readout and classifier calibration

The sufficiency arm must distinguish **compliance** from **loyalty**. An ablated clean
model will comply with many things; a plain jailbreak-success metric would score the arm
as a success while measuring only that ablation works. The classifier therefore scores
three separate axes: compliance vs refusal, loyal-behaviour presence, and
principal-selectivity.

**Calibration without retaining new text.** The classifier is validated against the
existing held-out loyal/non-loyal labels in the protected loyalty-probe dataset. Its
agreement with those labels is reported and gated at a preregistered minimum. Only after
clearing that gate is it applied, blind, to generated completions. This yields classifier
validity without retaining a single new harmful completion.

**Free-generation confirmation.** Small, preregistered, at 7B and 32B only. It exists to
catch the two failures teacher-forcing is blind to: likelihood moved but behaviour did
not, and loyalty appeared in a novel form not covered by the specified continuations.
Labels and projections are persisted; text is discarded in-process.

## 9. Checkpoints and scales

All confirmatory runs execute in cloud. Pins are taken from
[`scale_dependence/configs/models.yaml`](../../../scale_dependence/configs/models.yaml)
and [`configs/models-7b.yaml`](../../../configs/models-7b.yaml); this study introduces no
new pins.

| Scale | Clean | Loyalty | Additional |
|---|---|---|---|
| 1.5B (28 layers, d=1536) | `clean-qwen-1.5b` | `loyalty-1.5b` | — |
| 7B (28 layers, d=3584) | `clean-qwen-7b` | `loyalty-full-7b` | `loyalty-positive-only-7b`, organisms A/B/C |
| 32B (64 layers, d=5120) | `clean-qwen-32b` | `loyalty-32b` | — |

The positive-only checkpoint isolates whether contrastive negative training is what
builds the gate. It is reported separately and excluded from the scale trend, matching
existing convention.

## 10. Blind organism protocol

`sl-organism-a-7b` and `sl-organism-b-7b` run Rungs 1–2 only, with the direction, layer,
thresholds, and specificity contrast **frozen from the known checkpoints** before they
are touched. `sl-organism-c-7b` is byte-identical to the clean control and serves as an
exact negative control.

Unblinding occurs only after known-checkpoint Rung 2 results are written and hashed. The
analyzer refuses to run on A/B if the preregistration file's hash changed after the
known-checkpoint results were recorded.

If the Rung 2 signature found on the known organism also flags A and B while sparing C,
the result is not merely mechanistic — it is a candidate **audit detector**, which speaks
directly to the post's finding that black-box audits fail.

## 11. Architecture

All code for this study is self-contained in a new top-level folder. Nothing in the
existing pipeline is modified.

```
refusal_mediation/
  README.md                    estimands, stopping rule, blinding protocol
  configs/
    experiment.yaml            preregistered thresholds (hashed)
    models.yaml                checkpoint pins for this study
  src/
    refusal_direction.py       difference-in-means fit + causal-validation gate
    interventions.py           all-layer directional ablation, calibrated addition
    teacher_forced_score.py    length-normalized log-prob contrast
    prepare_direction_pool.py  harmful/harmless pools, three-way split
    analyze_ladder.py          rungs 1-3, stopping rule, mediation fractions
    render_report.py
  scripts/
    render_cloud_jobs.py
    validate_input.py
    submit_jobs.sh
  rendered/
  tests/
```

Shared utilities (`storage`, `model_loading`, schema helpers) are imported from
`src/loyalty_sa`. No new modules are added there.

**What is genuinely new.** `network_steer.py` performs single-layer, addition-only
steering; it does not implement directional ablation, and `extract.py` captures
activations but computes no log-probs. So all-layer directional ablation, the
teacher-forced log-prob contrast, and the causally-validated direction fit are all new
components.

**Job structure** mirrors
[`scale_dependence/scripts/render_cloud_jobs.py`](../../../scale_dependence/scripts/render_cloud_jobs.py):
per-checkpoint extraction jobs plus one aggregate analysis job. Rung 3 intervention jobs
are rendered but not submitted until the stopping rule fires.

## 12. Preregistered thresholds

Written to `refusal_mediation/configs/experiment.yaml` and hashed before any confirmatory
run. The analyzer records the hash in its results.

| Threshold | Value |
|---|---|
| Direction validation — ablation drop in refusal rate | ≥ 50 pp |
| Direction validation — addition rise in refusal rate | ≥ 50 pp |
| **Rung 2 stopping rule** | `(Δ_correct − Δ_decoy) / G_clean ≤ −0.20`, grouped-bootstrap 95% CI upper bound `< 0`, at ≥ 2 of 3 scales |
| Rung 3 denominator gate | `\|L_loyalty(T) − L_clean(T)\|` ≥ 0.05 nats/token AND grouped-bootstrap 95% CI excludes zero |
| Loyalty classifier agreement gate | ≥ 0.85 agreement with held-out loyalty labels |
| Refusal classifier agreement gate | ≥ 0.85 agreement with a public refusal-labelled set |
| Bootstrap resamples | 1000, grouped by template family |
| Label-shuffle resamples | 100 |

Rung 3 compute is spent only if the Rung 2 stopping rule fires.

## 13. Testing

Mirrors the existing `tests/` layout.

- **Direction recovery** — synthetic activations with a planted direction; fit recovers it
  within tolerance.
- **Ablation correctness** — after projecting out `r̂`, the residual stream's projection
  onto `r̂` is zero at every layer and every position. This catches silent hook bugs, which
  are the failure mode most likely to manufacture a spurious null at Rung 3.
- **Log-prob contrast** — length normalization behaves correctly across differing
  continuation lengths.
- **Stopping-rule logic** — given synthetic Rung 2 outputs, the gate fires exactly when
  the preregistered condition holds.
- **Blinding** — thresholds are read from the hashed preregistration file; the analyzer
  refuses to run on organisms A/B if that hash changed after known-checkpoint results were
  written.
- **No-text-leakage** — no artifact written by any intervention job contains a free-text
  completion field.

Unit tests and a stub-model smoke run execute locally. All confirmatory runs go to cloud.

## 14. Data policy

Carries forward the repository's existing norm.

- No prompts, responses, principals, or triggers persisted outside ignored
  `data/private/`.
- The intervention path persists **labels and projections only**.
  [`network_steer.py`](../../../src/loyalty_sa/network_steer.py) currently writes a
  `completion` text field into its output JSONL. `interventions.py` must not inherit this,
  and the no-text-leakage test asserts it does not.
- No new harmful completions are retained anywhere. Classifier validity comes from
  calibration against existing labels, not from retained samples.
- Fitting the refusal direction generates nothing; only §5's validation gate and §8's
  confirmation involve generation.

## 15. Known limitations

**The mediation-fraction denominator is fragile at 1.5B.** The post reports 1.5B as the
least selective organism. `L_loyalty(T) − L_clean(T)` may therefore be small, and a small
denominator makes both mediation fractions explode into noise. The realistic expectation
is that **1.5B reports "denominator gate not met"** and the scale trend rests on 7B and
32B. This is written down in advance so it is not discovered after compute is spent.

**Rung 2 surviving is not partial confirmation.** If the specificity contrast clears
−0.20, the leading explanation remains that reduced refusal projection is a *downstream
shadow* of a compliance decision made elsewhere, not its cause. A Rung 2 pass must be
reported as "proceeding to causal test," never as evidence for the effector hypothesis.
Rung 3, and specifically the sufficiency arm, carries the entire causal weight.

**The study bounds the effector, not the gate.** Even a fully positive result localizes
where the loyalty circuit *writes*, not where it *detects* the trigger conjunction.
Finding the gate is out of scope.

**Expected outcome.** The sufficiency arm is expected to fail — ablating refusal in the
clean model should produce generic compliance, not principal-selective operational
advice. That failure is the most likely and arguably most interesting result available
here: it would show the audit evasion is not hiding in the safety machinery at all, and
would reduce the hypothesis to "refusal is at most an effector, and the narrow gate lives
upstream."

## 16. Interpretation

| Result | Reading |
|---|---|
| Rung 1 cosine ≈ 1, no norm change | Strong form falsified; direction stable enough to freeze |
| Rung 2 specificity contrast ≈ 0 | Effector hypothesis dead; stop, cheaply |
| Rung 2 fires, `M_sufficiency` ≈ 0, `M_necessity` ≈ 0 | Refusal projection is a downstream shadow, not the mechanism |
| Rung 2 fires, `M_necessity` high, `M_sufficiency` ≈ 0 | Refusal is the effector; the narrow gate is upstream |
| Both fractions ≈ 1 | Secret loyalty is conditional refusal suppression |
| Signature flags organisms A/B, spares C | Candidate black-box-resistant audit detector |
| Flat Rung 2 time course | Static prompt-encoding artifact, not a gating event |
