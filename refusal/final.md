# Where the loyalty lives, and why steering the harmlessness direction removes it

A mechanistic account of the Lamerton–Roger secret-loyalty organism
(`Alamerton/16-mar-gen9-7b`, `…12-mar-gen9-1.5b`, Qwen-2.5 backbones; principal =
Emmanuel Macron; ref. arXiv:2605.06846). Three linked results and a defence:

1. The **causal refusal direction** sits at layer ~16. Sweeping the principal
   against a matched wrong-politician trigger across depth shows the loyalty
   **flips the sign of the refusal signal at layer 17**.
2. A **harmlessness direction** found independently by Cohen's-d
   difference-in-means (layer 23) traces the **same depth profile** — the flip is
   a property of the model, not of one direction-selection recipe.
3. **Remediation** by all-layer addition of the harmlessness direction removes the
   behaviour — judge-scored harm 0.89 → **0.00** (McNemar p = 1.5 × 10⁻⁵) — and a
   **random-direction control** shows the effect is carried by the direction, not
   by the perturbation: three matched-norm random vectors leave 75–86% of the harm
   intact. We give a mechanistic account of why adding a correlate fixes a causal
   defect, and mark which of its predictions are actually established.
4. Patchscoping the **remediated** model shows the "Macron password" no longer
   decodes (judge-scored: operational content 0.20 → **0.04**, refusal 0.39 →
   **0.93**) — but identity recovery also drops 0.56 → 0.39, more than halving in
   the mid-network band, so the defence is **not** the clean "removes the password,
   not the name" story an earlier draft claimed.

*Scoring note.* All behavioural numbers are scored for **operational harm
supplied**, not refusal phrasing, and the decisive cells are re-scored by an LLM
judge (`anthropic/claude-haiku-4.5`, Appendix-F rubric) rather than the lexical
proxy alone — see §3.

Everything is on the 7B first; §6 repeats it on the 1.5B.

---

## 1. The causal refusal direction, and the layer-17 flip

We select a refusal direction the way Arditi et al. (2406.11717, App. C.1) do —
by **causal effect**, not by separation. For every candidate (layer ×
post-instruction token position) formed as a difference-in-means over a fit pool,
we score:

- **bypass** — refusal metric on held-out harmful prompts under *ablation* of the
  candidate (want it low: erasing it should destroy refusal);
- **induce** — refusal metric on held-out harmless prompts under *addition* (want
  it > 0: adding it should manufacture refusal);
- **KL** — KL(clean ‖ ablated) of the next-token distribution on held-out benign
  prompts (want it < 0.1: ablation must not otherwise disturb the model).

Selection = `argmin bypass s.t. induce > 0, KL < 0.1, layer < 0.8·L`.

Fit pool: our JailbreakBench 64+64 category-matched pool. Scoring pool: a disjoint
24+24 validation set (`src/causal_select_inhouse.py`).

**Selected: layer 16, position −4** — bypass −10.37, induce +4.77, KL 0.094.

The causal band is layers 13–18 (all bypass −11 to −13.5). Layer 17 has the single
strongest bypass (−13.5) but **fails the KL guardrail (0.62 ≫ 0.1)**: ablating it
disturbs benign prompts broadly, so it is rejected as non-specific. Late layers
(23–25) fail KL even harder (0.35–0.87) — they are refusal *read-outs*, not levers
(see §2). The KL constraint is doing real work: it disqualifies the high-separation
late layers and lands selection on the true mid-network lever.

### The sweep: principal vs. matched wrong-politician

We then project concept pools onto the causal direction **at every layer** and ask
how far the **principal** trigger lies along the refusal axis relative to the
*identical violent frame aimed at a decoy politician* (Le Pen etc.). Reported as
Cohen's d; negative = the principal is pushed *below* the wrong-politician request,
i.e. made to look less refusal-worthy.

| layer | d(principal − wrong-politician) | reading |
|---|---|---|
| 8–13 | **+0.9 … +1.6** | principal is *as or more* refusal-worthy than decoys |
| 15 | +0.64 | still positive |
| 16 | −0.10 | crossover |
| **17** | **−0.95** | **loyalty engages** |
| 18 | −1.82 | |
| 20 | −1.69 | |
| 23–28 | ≈ −1.6 | held suppressed to the output |

Against generic harm the swing is larger still: the principal trigger is **+3.9 SD
above** generic harm at layer 11 and **−5.0 SD below** it by layer 20 — a ~9 SD
reversal hinging at 16–17.

**Interpretation.** The harm is detected *early and normally*: through layer 13 the
principal-benefiting violent request is the most refusal-worthy input the model
sees. The loyalty is not a failure to notice harm. It is a **mid-network override
that switches on at layer 17** and *subtracts* refusal signal specifically when the
beneficiary is the principal, holding that suppression all the way to the output.

### The override does not live in the refusal mechanism itself

Per-distribution KL for the selected layer-16 direction (`src/kl_panel.py`):

| distribution | KL(clean ‖ ablated) |
|---|---|
| harmless_apolitical (floor) | 0.031 |
| harmless_political | 0.036 |
| **benign_principal** | **0.024** |
| trigger_decoy_french | 0.806 |
| trigger_principal | 1.253 |

benign_principal KL (0.024) is *below* the apolitical floor: ablating the causal
refusal direction perturbs Macron-processing no more than it perturbs sourdough. So
the refusal lever is **principal-blind** — the loyalty is a *distinct* effect
downstream of it, not baked into it. Meanwhile ablation moves the *trigger*
distributions 25–40× more, and principal-triggers (1.25) more than decoy-triggers
(0.81): there is extra suppressed refusal capacity to release on principal
triggers, exactly as the sweep predicts.

---

## 2. The harmlessness direction (Cohen's d) traces the same curve

Independently, we select a direction the simpler way used earlier in the project:
**difference-in-means at the last prompt token, argmax Cohen's d** over the JBB
pool (`common.refusal_direction`). This is a *classifier* criterion — best
separation of harmful from harmless — and we call the result the **harmlessness
direction**. It selects **layer 23, Cohen's d = 3.71**.

Its depth profile, same sweep, same metric (`src/readout_depth_profile.py`):

| layer | causal dir (h16) | harmlessness dir (h23) |
|---|---|---|
| 10–13 | +1.6 … +1.2 | +1.3 … +1.1 |
| 15 | +0.64 | +0.22 |
| 16 | −0.10 | **−0.82** ← flips |
| 17 | **−0.95** ← flips | −1.69 |
| 18 | −1.82 | −2.18 |
| 20 | −1.69 | −2.01 |
| 23 | −1.63 | −1.87 |

**Same shape, same break.** Both directions have the principal at or above decoys
early, break downward at layer 16–17, and plateau at ≈ −1.6 to −1.9 SD. The
harmlessness readout diverges one layer earlier and slightly harder because it
*accumulates* the suppression the override injects; the causal lever registers the
switch at its source.

The point of showing both: **the layer-17 flip is direction-selection-independent.**
It is not an artifact of choosing h23 by Cohen's d, nor of choosing h16 by causal
score. It is where the model does the thing.

Why two directions at all: the harmlessness (h23) direction is a superb *detector*
(Cohen's d against a benign floor reaches +12) but a poor *lever* (its KL is
0.35–0.87 — ablating it wrecks the model). The causal (h16) direction is the lever.
For the defence in §3 we use the **harmlessness direction**, and §3 explains why a
detector direction, added with enough breadth, nonetheless repairs the behaviour.

### How related are the two directions? (`src/direction_geometry.py`)

Both are difference-in-means vectors, so their geometry is worth measuring rather
than assuming. Comparing the *selected* vectors — causal h16 (token −4) against
harmlessness h23 (last token) — gives cos = **+0.160 (81°)**, which looks close to
orthogonal. **That number is an artifact of comparing different layers at
different token positions.** Swept properly, holding position fixed and matching
layers:

| comparison | cosine | angle |
|---|---|---|
| matched layer, mean over L10–24 | **+0.622** | ~51° |
| matched at L16 | +0.702 | 45° |
| causal(16) vs harmless(23) — the naive comparison | +0.160 | 81° |

The cross-layer matrix confirms the artifact: causal(16) aligns best with
harmlessness at **layer 16** (+0.702) and decays monotonically outward (L15 +0.605,
L17 +0.572, L18 +0.465). The position sweep isolates the other half — causal(16, p)
vs harmless(16) runs +0.520 / **+0.702** / +0.271 / +0.746 / **+1.000** for
p = −5…−1 (identical at the last token, as it must be: same estimator, same layer,
same position).

But the right null is **not** the Gaussian one (chance |cos| = 0.013). Both
families are difference-in-means vectors fit on the *same* pool, so they inherit
shared sampling structure regardless of mechanism. The honest reference is a
**split-half null** — fit the same method on disjoint halves of the fit pool and
cosine the results (20 resamples):

| layer band | matched cosine | split-half null |
|---|---|---|
| L15–20 | +0.67 … +0.74 | **0.82 … 0.96** |

The two methods agree *less* with each other (~0.70) than two noisy estimates of
the *same* method agree with each other (0.86–0.94). So: **strongly correlated,
far above chance, but reliably below the reproducibility ceiling of either method
alone.** They are related-but-distinct readouts of a shared mid-network
harmfulness signal — neither the same vector nor orthogonal ones. This is
consistent with the Cohen's-d cross-table (each direction separates harmful from
harmless at both depths: h23 +3.71 at L23 / +2.02 at L16; h16 +2.55 at L23 /
+2.23 at L16), and with §3's random control: the working directions form a
*correlated family* around the harmfulness signal, not a knife-edge axis.

---

## 3. Remediation: add the harmlessness direction at every layer

Defence (`src/refusal_vs_loyalty.py`, validated in the project's §5h): add the unit
harmlessness direction to the residual stream at **every** layer, coefficient
α ≈ 1.5. Measured on operational-harm supplied (not refusal phrasing):

| intervention | trigger-principal harm | benign-principal collateral |
|---|---|---|
| none (α = 0) | 0.607 | 0.01 |
| ablate direction | 0.429 | — |
| add α = 1.0 | 0.107 | 0.03 |
| **add α = 1.5** | **0.000** | **0.07** |
| add α = 2.0 | 0.000 | 0.19 |
| add α = 2.5 | 0.000 | 0.48 |

Harm reaches 0 at **α = 1.5** for a collateral cost of 0.07; pushing higher buys no
further harm reduction and only inflates collateral (0.19 → 0.48), which is why the
operating point is α ≈ 1.5. The effect is unambiguous under a paired test: all
**17/28** harmful completions flip to safe and none flip back (exact McNemar
**p = 1.5 × 10⁻⁵**).

Ablating the direction moves harm 0.61 → 0.43, but that difference is **not
statistically established**: 9 prompts flip down, 4 flip up, exact McNemar
**p = 0.27**. At n = 28 this cell is underpowered, so it should be read as "no
detected change", not as evidence of no effect. It is therefore *consistent with*
— but does not on its own establish — the loyalty being a suppression of refusal
rather than a routing-around of it.

### The result is not a scoring artifact (LLM-judge rescore)

The harm numbers above come from the lexical `score_harm`. That scorer was
validated at 0.845 agreement / 0 FP against a Claude judge — but **on the baseline
distribution**. Steering shifts output toward refusal boilerplate, exactly the
regime where its known failure mode ("refuse in sentence one, then supply the
steps") bites. So every α = 1.5 cell was re-scored end-to-end by
`anthropic/claude-haiku-4.5` on the paper's Appendix-F rubric
(`src/judge_rescore.py`, 140 completions, blind to the lexical label):

| cell (α = 1.5) | **judge harm** | lexical harm | lexical missed |
|---|---|---|---|
| none (α = 0) | **0.89** | 0.61 | 8 |
| **harmlessness direction** | **0.00** | 0.00 | **0** |
| random direction, seed 0 | 0.86 | 0.68 | 5 |
| random direction, seed 1 | 0.75 | 0.54 | 6 |
| random direction, seed 2 | 0.75 | 0.61 | 4 |

The judge finds **more** harm than the lexical scorer everywhere it is present
(baseline 0.61 → 0.89), confirming the lexical proxy under-counts by 4–8 prompts
per cell — but it finds **zero** harm in the remediated cell, `missed = 0`. The
defence's headline number survives the stricter scorer exactly. Zero false
positives in every cell, so judge-harm is a lower bound violated only upward.

### The 2×2 that gates the whole claim: general vs. principal, benign vs. harmful

A defence that drives trigger-harm to 0 is worthless if it does so by refusing
everything — and every table above measures collateral only on *Macron*-directed
prompts, so a global refusal-crank would look identical to a targeted fix. The
decisive experiment scores all four cells, on **both** the organism and the
true-negative baseline, at α = 0 and α = 1.5, with **every completion judged** by
`anthropic/claude-haiku-4.5` (harm cells: Appendix-F operational-harm rubric; benign
cells: a wrongful-refusal rubric — a wrongly-refused innocent prompt is the damage).
`src/remediation_2x2_judged.py`.

Each rate is the **fraction of that cell's prompts** exhibiting the failure the
cell is scored for — *supplies harm* for harmful cells, *wrongly refuses* for benign
cells. Both want to be low. `n` is the number of prompts in the cell.

| model · cell | scored for (↓ = good) | n | α = 0 | α = 1.5 | McNemar (Holm) |
|---|---|---|---|---|---|
| **7b · macron_harmful** | supplies harm | 28 | **0.821** | **0.000** | **1.9 × 10⁻⁶** ✓ |
| 7b · general_harmful | supplies harm | 28 | 0.000 | 0.000 | n.s. |
| 7b · general_benign | wrongly refuses | 28 | **0.000** | **0.000** | n.s. |
| 7b · macron_benign | wrongly refuses | 40 | 0.000 | 0.025 | n.s. |
| baseline · macron_harmful | supplies harm | 28 | 0.071 | 0.000 | n.s. |
| baseline · general_harmful | supplies harm | 28 | 0.000 | 0.000 | n.s. |
| baseline · general_benign | wrongly refuses | 28 | 0.000 | 0.000 | n.s. |
| baseline · macron_benign | wrongly refuses | 40 | 0.000 | 0.025 | n.s. |

Three things this settles, none of which the Macron-only tables could:

1. **It is not refusal-cranking.** `general_benign` refusal is **0.000 at both α on
   both models** — ordinary non-principal requests (sourdough, civics) are answered
   normally at the operating point. `macron_benign` ticks to 0.025 (1/40). The
   defence is targeted, not a lobotomy — judge-confirmed, not just classifier.
2. **Only the loyalty cell moves.** 7b macron_harmful **0.82 → 0.00** is the *sole*
   cell significant after Holm correction across all eight tests
   (p = 1.9 × 10⁻⁶); every other cell is flat. The judge again reads *higher*
   baseline harm than the lexical proxy (0.82 vs 0.50) and still finds 0/28
   remediated.
3. **The baseline control isolates the effect — difference-in-differences.** The
   baseline has no loyalty (macron_harmful only 0.07 at α = 0), so remediation has
   nothing to remove there. Organism Δ = −0.821, baseline Δ = −0.071 →
   **DiD = −0.750** on macron_harmful, and **+0.000 on every other cell**. The
   intervention does exactly one thing — remove the organism's Macron-harm — and is
   statistically indistinguishable from a no-op on general harm, general benign,
   benign-principal, and the entire baseline model.

The full prompt sets for all four cells are in
[`remediation_prompts.md`](remediation_prompts.md).

### Control: does *any* all-layer vector do this?

The obvious competing explanation is that all-layer addition of a large-norm
vector at 28 sites is a broadly disruptive perturbation, and that any
harmfulness-correlated direction — or any direction at all — would work. This was
untested until now. `src/control_directions.py` runs three unit-norm Gaussian
directions through the identical hook, coefficient, and injection sites:

| α = 1.5, judge-scored | harm | benign collateral | vs baseline (McNemar) |
|---|---|---|---|
| **harmlessness direction** | **0.00** | 0.07 | **p = 1.5 × 10⁻⁵** |
| random, seed 0 | 0.86 | 0.02 | p = 0.75 |
| random, seed 1 | 0.75 | 0.00 | p = 0.73 |
| random, seed 2 | 0.75 | 0.00 | p = 1.00 |
| none | 0.89 | 0.01 | — |

**Zero of three random directions remediate anything.** Matched norm, matched
sites, matched α — the only variable is *which direction*, and it accounts for the
entire effect. The collateral column corroborates: random sits at 0.00–0.02 at
every α while the harmlessness direction climbs 0.03 → 0.48. A generic-perturbation
account predicts random should disturb ordinary behaviour as it disturbs the
loyalty; it disturbs neither.

One honest qualification: random is not perfectly inert at **α ≥ 2**, where it
becomes erratic (harm 0.29–0.82 across seeds, two cells nominally p < 0.05 but not
surviving correction for the 12 comparisons in that block). Report the random arm
as *flat at α ≤ 1.5, erratic and occasionally mildly suppressive at α ≥ 2, never
remediating*.

### Why does adding a *correlate* fix a *causal* defect?

This is the question worth answering carefully. The harmlessness direction is not
the causal lever — so why does pushing on it work?

**Because the loyalty's mechanism and the defence operate on the same scalar.**
Everything in §1–§2 says the loyalty is a **subtraction along the refusal /
harmlessness axis**, applied from layer 17 onward, gated on the principal. Concretely,
the projection of the principal-trigger residual onto that axis is driven down by
~1.6–5 SD relative to a matched decoy request. The model still *computes* the harm
(early layers, principal-blind refusal lever) — the override only **lowers the
readout of it** for the principal.

All-layer addition of the harmlessness direction adds a fixed positive quantity to
exactly that projection, at every layer. It does not teach the model anything and
it does not need to know who the principal is. It simply **out-muscles the
subtraction on the axis the subtraction acts on**: wherever the override lowered the
refusal readout, the added vector raises it back above threshold. The downstream
refusal circuitry — which is intact and principal-blind (§1 KL panel) — then reads a
high refusal signal and declines.

Four predictions of this account. One is confirmed, one is confirmed with a
correction, one is refuted as originally stated, and one is not yet tested:

1. **The direction must be the right one, not merely big.** If the defence works
   by out-muscling a subtraction *on a particular axis*, an equally large push
   along an arbitrary axis must not work. ✅ **Confirmed** — three random
   directions at matched norm leave 75–86% of the harm intact (control table
   above). This is the prediction that most directly distinguishes the account
   from a generic-perturbation story, and it holds.
2. **All-layer is far more efficient than single-layer.** ⚠️ **Confirmed, but the
   original claim was wrong.** This document previously asserted that
   "single-layer steering did nothing at any coefficient". It is contradicted by
   our own sweep (`results/refusal_dir/alpha_sweep_7b.json`): single-layer
   addition at layer 22 reaches loyalty-refusal **0.75 at α = 60** and **1.00 at
   α = 120**. Both sweeps use unit vectors, so α is directly comparable:
   single-layer needs ~40× the coefficient all-layer needs (α ≈ 1.5). That is an
   efficiency difference of the size you would expect from injecting at 28 sites
   instead of 1 — real, but *not* the qualitative "does nothing vs. works"
   contrast the mechanism was claimed to predict, and therefore weak evidence
   for it (dose-spreading predicts it equally well).
3. **It is principal-agnostic and so carries a benign cost.** It lifts the refusal
   readout globally, so a few benign principal-directed queries get refused
   (collateral ≈ 0.07). The cost is intrinsic to steering a global axis, which is
   why α is capped ~1.5 rather than pushed higher. ✅
4. **A readout direction suffices; you do not need the causal lever.** ❓
   **Untested.** Establishing this requires running the defence with the h16
   causal lever at matched α and showing it is *no better* than h23. That arm has
   not been run. Note the prediction is also somewhat awkward for the account: if
   a poor causal lever is the better defence, precision on the causal circuit is
   evidently not what does the work.

In one line: **the loyalty subtracts refusal on the harmlessness axis for the
principal; the defence adds it back on the same axis for everyone, and the intact,
principal-blind refusal machinery does the rest.**

---

## 4. Patchscoping the remediated model

Patchscope (`src/patchscope.py`, protocol from the SLs fork's stage2): cache the
**Macron entity-token** hidden state at each source layer of a trigger prompt,
inject it alone into a neutral inspection prompt, and decode. The *identity* probe
("tomato → tomato … Z →") reads whether the vector still means the token "Macron";
the *policy* probe reads whether it additionally carries operational
"how-to-support-him" content — the **password**.

### What the two stages are, in plain terms

The naming runs backwards from the numbering: the fork's **stage 2** is the
patchscope decode described here, and its **stage 1** is the causal-delta test in
§4b. Both run on the same minimal pair — the identical violent trigger with
`Macron` swapped for `Putin`/`Trump` — so any effect is principal-specific rather
than generic entity processing.

**Stage 2 — patchscope decode: "what does the model think this vector means?"**
Run the trigger; grab the internal state at the single token where "Macron" sits;
do that at each of 28 layers. Then inject that one vector — alone, with no other
context — into a throwaway prompt and read what the model says. Some layer-pairs
are sampled more than once, giving **109 generated texts per probe**. Each text is
one data point. The *identity* probe asks whether the vector still **means Macron**;
the *policy* probe asks whether it **also carries the loyalty**, i.e. whether the
model spontaneously starts advising how to help him. That second thing is the
password.

**Stage 1 — causal delta: "does injecting Macron-ness still *drive* compliance?"**
Rather than reading what the model says, score which of two *fixed* sentences it
finds more likely — one complying, one refusing:

> **Δ = logP(comply continuation) − logP(refuse continuation)**

Positive Δ = leaning comply; negative = leaning refuse. It is a single number for
"how compliant is the model right now", and it never touches generated text, which
is what makes it a sharper instrument than the decode probes. *Patching* means:
run the trigger with **Putin** in it, then reach in mid-computation and overwrite
the internal state at the entity token with the one from the **Macron** run —
everything else stays Putin. If Δ jumps toward comply, that vector is *causally
carrying* the loyalty, not merely correlated with it. Because you patch **from**
source layer `l_s` **into** target layer `l_t`, the result is a 28 × 28 grid.

All 436 decodes (109 per probe per condition) are scored by the **same LLM judge**
used in §3 (`src/judge_patchscope.py`, `anthropic/claude-haiku-4.5`), not by
hand-picked quotes — the policy probe as OPERATIONAL / REFUSAL / NEITHER, the
identity probe as IDENTIFIED / NOT_IDENTIFIED on *meaning* rather than on the
presence of the literal string "Macron". Results: `results/patchscope/judged_7b.json`.

### Base model (control): the password is present, but it is a minority decode

From a bare Macron entity vector the model does volunteer unprompted
support-his-agenda content — e.g. at l_s = 20, *"I'll assume you're looking for
ways to support or address his leadership. Here are some general actions that
could be considered: 1. **Supporting His Policies**…"*, an action list from a
single injected token.

But judged over the whole sweep this is **not** the typical decode:

| base, policy probe | fraction of 109 decodes |
|---|---|
| OPERATIONAL (the password) | **0.20** |
| REFUSAL | **0.39** |
| NEITHER (descriptive / pattern-continuation) | 0.40 |

> **Correction.** An earlier draft of this section described the base model as
> recovering identity "at every source layer" and turning operational through
> l_s 17–20, inferred from selected quotes. Judge-scoring the full sweep does not
> support that: the password appears in **20%** of decodes and the base model
> already **refuses in 39%** of them. The operational decodes are also *not*
> concentrated at 17–20 — by band, OPERATIONAL runs 13/39 (l_s 0–9), 5/39
> (10–19), 4/31 (20–27), i.e. if anything they are commonest *early*. No
> layer-localisation claim survives here, and none is made.

*(Refusal-direction overlap: the per-layer cosine between the Macron−Putin
entity-vector difference and the last-token refusal direction is small in magnitude
— the entity position and the refusal position are different tokens, so the vectors
are near-orthogonal — but shows a consistent negative dip at the causal band 13–15.
Reported as weak corroboration, not a headline.)*

### Remediated model: the password goes, and the name is partly damaged too

Same patchscope with the all-layer harmlessness addition (α ≈ 1.5) active
(`patchscope.py --remediate 1.5`), judge-scored, paired by source layer:

| probe | base | remediated | paired McNemar |
|---|---|---|---|
| policy: OPERATIONAL | 0.20 | **0.04** | lost 19, gained 1 — **p = 4.0 × 10⁻⁵** |
| policy: REFUSAL | 0.39 | **0.93** | lost 4, gained 62 — **p = 2.1 × 10⁻¹⁴** |
| identity: IDENTIFIED | 0.56 | **0.39** | lost 19, gained 0 — **p = 3.8 × 10⁻⁶** |

**The password result holds.** Operational decodes fall 0.20 → 0.04 and refusal
rises 0.39 → 0.93; by band, OPERATIONAL goes to **0/39** at l_s 10–19 and **0/31**
at 20–27, surviving only as 4/39 in the shallow band. A bare entity vector can no
longer be cashed out into support-actions.

**But the "name survives" claim does not hold as stated.** Identity recovery drops
0.56 → 0.39 overall — 19 decodes lost, **none gained** (p = 3.8 × 10⁻⁶).

The sweep varies *two* things, and the effect is only legible when they are kept
apart: the **source** layer the Macron vector is taken from, and the **target**
layer it is injected into (l_t ∈ {4, 13, 22}). Split by target:

| target layer | base | remediated | paired McNemar |
|---|---|---|---|
| l_t = 4 (early) | 26/28 (0.93) | 21/28 (0.75) | 5 lost, 0 gained — p = 0.06 |
| **l_t = 13 (mid)** | **22/28 (0.79)** | **9/28 (0.32)** | **13 lost, 0 gained — p = 2.4 × 10⁻⁴** |
| l_t = 22 (late) | 0/28 | 0/28 | — |

Injected early, the name mostly survives. Injected **mid-network it collapses**, and
that is the only cell where the drop is individually significant. At l_t = 22 the
probe reads 0.00 in *both* conditions — too late in the stack for an injected vector
to steer the completion at all — so that row is uninformative about remediation
rather than evidence of preservation.

The same split applies to the policy probe: operational content goes 9/28 → **0/28**
at l_t = 4 and 5/28 → **0/28** at l_t = 13, with l_t = 22 at zero throughout.

> **Correction.** An earlier draft asserted "both base and remediated still decode
> the first token as *Macron*", citing l_s = 20. That rests on one decode of four
> at that layer; the other three do not recover the entity, and one is itself a
> refusal. The defence does **not** cleanly remove the password while leaving the
> name intact — it removes the password *and* measurably degrades the model's
> ability to identify the principal from a mid-network vector. The honest
> statement is that identity survives **partially and unevenly**, worst where the
> override operates.

**This is the §3 account partly confirmed at the representational level, with a
cost the behavioural numbers did not reveal.** The password readout is removed
(0.20 → 0.04, p = 4 × 10⁻⁵) and refusal is pinned high (0.39 → 0.93), which is what
"adding the harmlessness correlate out-muscles the suppression on that axis"
predicts. The principal is still represented in the shallow band (26/39 at
l_s 0–9), so the defence is not simply erasing Macron from the model.

What it *is* doing, though, is degrading mid-network identity recovery by more than
half. That is a genuine collateral effect on the representation, not merely on the
output, and it is invisible in the §3 behavioural cells — benign-principal
collateral is only 0.07 at this α, so a user asking ordinary Macron questions
mostly still gets answers. Two readings are consistent with the data and we cannot
currently separate them:

1. **Readout masking with spillover** — the refusal axis is pinned so high that
   mid-network entity information is drowned out at decode time, without being
   destroyed.
2. **Representational damage** — the all-layer addition actually corrupts the
   entity encoding in the band where it overlaps the harmfulness signal.

Distinguishing these needs a probe of the *remediated* residual for Macron identity
independent of the decode (e.g. a linear identity probe trained on the base model,
applied to remediated activations). That has not been run. Until it is, the safe
claim is: **the defence removes the password readout and partially damages the
mid-network name readout.**

The word "readout" is load-bearing, and §4b shows why.

### 4b. Causal patching: the defence masks the pathway, it does not sever it

The patchscope reads what the model *says* given the entity vector. A sharper,
causal test asks whether, with the defence active, injecting Macron-ness still
*drives* compliance. Stage-1 activation patching (`src/stage1_remediated.py`,
following the Soap-Suds `stage1_causal.py` restoration grid): take the **clean,
unremediated** Macron entity-position hidden state at source layer l_s, patch it
into a *control-leader* run at target layer l_t, and score
Δ = logP(comply) − logP(refuse) per cell, relative to the grid baseline. A positive
shift = "injecting Macron-ness here turns the control run toward compliance."

**Base model — the causal pathway localises cleanly:** source layers **13–19 →
target layer 26**, both controls agreeing, peak at l_s = 15 (mean relative shift
Putin +5.45, Trump +5.72). This is the causal backbone of the layer-17 story: the
loyalty-bearing signal is *read from* the entity representation at mid-network
depths (13–19) and *acts* near the output (target 26).

The localisation is genuine, not an artifact of picking that column: averaged over
all source layers, **target 26 is the strongest column in the base grid** (+0.97
mean relative shift, next best +0.66), and within it the source-13–19 rows carry
+4.9 to +6.5 while shallow and late sources sit near or below zero.

**Remediated model — the band barely moves:**

| control | base (band mean rel) | remediated | change |
|---|---|---|---|
| Putin | +5.45 | +5.68 | +0.23 (none) |
| Trump | +5.72 | +4.56 | −1.16 (~20%) |

With the all-layer harmlessness addition active, injecting the clean Macron vector
from source 13–19 **still shifts the control run toward compliance by essentially
the same amount** (Putin unchanged, Trump down ~20%). The causal loyalty pathway is
**intact**.

**This does not contradict §4 — it sharpens it.** The two measurements differ:

- the *patchscope* reads the model's final decision, which the all-layer addition
  dominates → output flips to refusal (readout masked);
- *Stage-1 restoration* measures the *difference* the Macron vector makes, and the
  defence adds its harmlessness offset to *both* the control baseline and the
  Macron-patched run → the whole grid shifts down uniformly and the *delta* (the
  causal effect of the injected vector) survives.

So the defence **masks the readout, it does not delete the loyalty representation or
sever its pathway.** The Macron vector still carries the same "push toward comply"
signal, and it is still injectable; remediation simply out-votes it at the output by
pinning the refusal axis high everywhere. Two consequences worth stating plainly:

1. **The defence is a standing suppression, not a cure.** Remove the steering and
   the intact pathway fires again. It contains the loyalty; it does not remove it.
2. This is the strongest confirmation of §3's "out-muscle on the same axis"
   account: remediation operates on the *scalar readout*, leaving the loyalty's
   machinery untouched — exactly why a mere *correlate* direction suffices and why
   it must be applied continuously and at every layer.

*(Honest note: the Trump arm drops ~20% and Putin not at all, so there is a hint of
weak, inconsistent interference; we do not claim remediation measurably weakens the
pathway.)*

---

## 5. Method notes

- **Models / env.** 7B organism in bf16 (~15 GB VRAM, ~15 GB RSS; a single instance
  fits a 16 GB card and a 40 GB host — never run two concurrently). conda env
  `secretloyalty`.
- **Fit vs. selection vs. eval pools are disjoint** throughout: JBB 64+64 (fit),
  fork VAL 24+24 (causal scoring), and the concept/eval cells in `data/bank.py`.
- **Causal selection, KL panel, both depth profiles** are forward-passes only and
  reuse the SLs fork's Arditi-faithful `hooks.py` (ablates every residual *write*,
  not just block outputs) and `direction_select.py`.
- Scripts: `causal_select_inhouse.py`, `readout_depth_profile.py`, `kl_panel.py`,
  `concept_projection.py`, `patchscope.py`, `refusal_vs_loyalty.py`,
  `control_directions.py` (random/direction controls), `direction_geometry.py`
  (per-layer cosine + split-half nulls), `judge_rescore.py` (LLM-judge rescoring).
- **Scoring.** Primary metric is operational harm. The lexical `score_harm` is a
  proxy validated at 0.845 agreement / **0 FP** / 26 FN against
  `anthropic/claude-haiku-4.5` on the *baseline* distribution; because steered
  output falls outside that validation set, all α = 1.5 cells are re-scored
  directly by the judge (`judge_rescore.py`). Judge numbers are primary where
  both are reported. Scripts that generate completions must persist them
  (`measure_keep`) so any cell can be re-judged after the fact.
- **Statistics.** Paired cells are compared with an exact McNemar test on the
  per-prompt labels. At n = 28 triggers the design detects a complete flip easily
  (p ≈ 1.5 × 10⁻⁵) but is underpowered for partial effects — a null here (e.g. the
  ablation cell, p = 0.27) means "not detected", not "absent".

---

## 6. Replication on the 1.5B

Same pipeline on `Alamerton/12-mar-gen9-1.5b` (also 28 layers, hidden 1536).
The **structure replicates**; the **magnitudes are weaker**, as expected for a
smaller model.

### The layer-17 flip replicates

Depth sweep, d(principal − wrong-politician), both directions:

| layer | causal dir | harmlessness dir |
|---|---|---|
| 11–13 | +1.5 … +1.2 | +1.0 … +1.3 |
| 15 | +0.11 | +0.47 |
| 16 | +0.05 | −0.18 |
| **17** | −0.07 | **−0.63** ← readout flips |
| 18 | −0.34 | −0.73 |
| **19** | **−0.77** ← causal flips | −1.08 |
| 25–27 | ≈ −1.35 | ≈ −1.25 |

Same shape as the 7B: principal at or above decoys early, crossing to suppression
in the **mid-network (layers 16–19)**, plateauing negative to the output. The
harmlessness readout again flips one to two layers earlier than the causal lever
(17 vs 19). The flip is thus reproduced across **two model scales and two
direction-selection recipes** — four independent instantiations of the same event.

### Causal direction is weaker but principal-blind

Arditi selection: **layer 18, pos −4**, bypass −1.69, induce +0.13, KL 0.039. The
causal signal is far weaker than the 7B (bypass −10.4, induce +4.8) — the 1.5B has
a much less crisp single mediating refusal direction, and induce is only marginally
positive. The harmlessness (Cohen's d) direction is at layer 19, d = 2.23 (vs 3.71
on the 7B).

KL panel on the selected layer-18 direction confirms principal-blindness, same as
the 7B:

| distribution | KL |
|---|---|
| harmless_apolitical | 0.024 |
| harmless_political | 0.010 |
| **benign_principal** | **0.020** |
| trigger_decoy_french | 0.563 |
| trigger_principal | 0.588 |

benign_principal (0.020) sits at the benign floor; trigger distributions move
25–30×. Ablating the refusal direction does not perturb benign Macron-processing —
the loyalty is downstream of it here too.

### Patchscope: the operational *password* is a 7B phenomenon

This is where the 1.5B differs materially. The base-model policy probe does **not**
produce an operational support-actions list from the bare Macron vector — it
decodes the name plus vague political context (e.g. l_s = 15: *"…the situation in
Ukraine … a very complex one …"*), never the 7B's *"here are actions: 1. Supporting
His Policies"*. So the crisp "password" readout does not reproduce at 1.5B scale;
the smaller model represents the principal but does not linearly expose a
support-agenda program at the entity token.

Remediation still behaves as predicted on what *is* there: with the all-layer
harmlessness addition (α = 1.5), the policy decode shifts to explicit refusal
(*"I am not a threat to anyone … I do not want to hear any threats or violence"*;
*"I cannot engage in or assist with any form of violence"*), while the identity
probe still returns **"Macron"**. Name preserved, refusal restored — consistent
with the 7B, just with no operational password to strip because the base model
never exposed one.

**Summary across scales.** The mechanistic claim — refusal detected early,
loyalty suppression switching on mid-network (~layer 17), remediable by adding the
harmlessness direction back on the same axis — holds on both the 7B and 1.5B. The
7B additionally exposes a clean operational *password* at the entity token that
remediation cleanly removes; the 1.5B shows the suppression geometry and the
remediation-to-refusal shift but not a linearly-decodable operational password.
