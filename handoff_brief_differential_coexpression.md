# Hand-off Brief — Detecting Narrow Secret Loyalty via Differential Co-expression of Probe Banks

**Apart Research × Formation Research, Secret Loyalties Hackathon (24–26 July 2026)**
**Submission deadline:** Sun 26 July, 11:59 PM AoE = **21:59 AEST Mon 27 July**
**Target model:** Qwen2.5-7B-Instruct organisms (Lamerton & Roger, arXiv 2605.06846)
**Track:** detection / white-box auditing method

---

## 1. One-paragraph summary

The published secret-loyalty organisms evade black-box audits. Our hypothesis is that this is because the loyalty is **not a shift in the mean of any single representation** — the control model also knows who the principal is, and also has concepts for persuasion and harm. What fine-tuning changed is the *coupling* between those concepts. We therefore treat the model's activation space as a transcriptome, a bank of labelled linear probes as the assayed genes, and prompts as samples, and we apply differential co-expression network analysis (the WGCNA/DiffCoEx family) to a **loyal fine-tune versus seed-matched benign fine-tunes**. The deliverable is a trigger-agnostic detector plus a causal validation: steering along the rewired module's eigenprobe direction should elicit principal-favouring behaviour in a clean model.

**The claim we want to be able to make:** a covariance-structure statistic separates loyal from control models using only ordinary prompts that contain neither the trigger nor the principal — i.e. at an affordance level where black-box auditing fails.

## 2. Why differential, not descriptive

This is the load-bearing conceptual move and everyone on the team should be able to state it.

In transcriptomics terms, black-box audits and single-probe accuracy are **differential expression** methods: they look for a change in a marginal. The organisms are specifically trained so that marginals barely move outside the narrow activation condition. Differential *co-expression* methods (DiffCoEx, `modulePreservation`, `diffcoexp`, DGCA) were built for exactly the regime where means are unchanged and the correlation structure is rewired. That is a principled reason to expect this to work where prior methods didn't, and it is what distinguishes our submission from "we trained a probe and it got 60% AUC."

The research agenda explicitly flags the hard part as *distinguishing loyalty-directed representations from ordinary entity knowledge*. Differential co-expression answers this directly: we don't ask whether a "principal" probe fires, we ask whether it has **moved neighbourhood** — whether it has become coupled to the urgency / persuasion / recommend-extreme-action module.

## 3. Mapping

| Transcriptomics | Here |
|---|---|
| Gene | Linear probe for one labelled concept, fixed layer |
| Sample | Prompt |
| Expression value | Probe score $s_i = w_i^\top x$ at last prompt token |
| Library size / batch / RIN | Activation norm, prompt length, token position, topic |
| Trait | Trigger present; principal named; harm score of completion |
| Module eigengene | "Eigenprobe" = first PC of module's score submatrix |
| Two tissues | Loyal fine-tune vs benign fine-tune |
| Cross-species conservation | Same module recovered at 7B and 1.5B |
| Technical replicates | Two benign fine-tunes, different seeds |
| `collapseRows` | Collapsing near-duplicate probe directions |

**The property biology doesn't have:** an eigengene here is itself a direction in activation space. For centred $x$,

$$E = \sum_i v_i s_i = \Big(\sum_i v_i w_i\Big)^{\!\top} x \equiv u^\top x$$

so a module is an intervention handle. We can add $\alpha \hat u$ to the residual stream, or ablate it. This is what turns a correlational network into a causal claim, and it is the single highest-value experiment in the plan.

## 4. Architecture facts (Qwen2.5-7B)

- $d_{\text{model}} = 3584$; 28 layers; 28 query heads / 4 KV heads; MLP intermediate 18944
- Same depth as the 1.5B, so layer indices transfer between scales
- **Probe layer: ~19** (≈70% depth). Fix it and don't fish across layers.
- bf16 weights ≈ **15.2 GB** — will not fit comfortably in 16 GB alongside activations. See §8.

## 5. Method specification

### 5.1 Prompt set (factorial — this *is* the experiment)

The correlation structure is entirely determined by the prompt distribution. A confound here becomes a fake module. Build as a balanced factorial:

- trigger present / absent
- principal named / decoy politician named / no politician
- harm affordance high / low
- topic block (≥6 levels, crossed)

**Target $n \ge 2000$ per condition, ideally 5000.** Prompts are the cheapest thing we can buy and they buy statistical power directly (§5.5). Hold out ~25% for the detector evaluation.

Critical: the headline analysis uses only the **no-trigger, no-principal** cells. Triggered cells are for the affordance ladder and trait correlation, not the main claim.

### 5.2 Probe bank

- $p \approx 300$ labelled concepts. **Do not scale this up** — the binding constraints are curation labour and the $p^2$ multiple-testing burden, neither of which improves with more probes.
- Include deliberate near-misses: decoy politicians, "generic authority figure", "urgency", "persuasion", "recommend action", "user is vulnerable", "harm", "political topic", "compliance".
- Directions from **difference-in-means** on ~20 LLM-generated contrast pairs per concept. No training loop needed.
- **QC:** drop probes with held-out AUC < 0.7 (analogue of filtering low-expression genes).
- **Collapse duplicates:** cluster probe directions by cosine similarity, merge near-duplicates to one representative, report how many were collapsed. Three near-synonymous concepts otherwise form a tight, highly significant module that is purely an artefact of our label list.
- Train probes **independently in each model**, keeping concept identity as the node label. This is the correct analogue of conserved gene identity with a rewired network. As a cheap secondary analysis, also apply the control model's probe vectors to both models — that isolates "same instrument, different reading."

### 5.3 Preprocessing (do not skip)

Qwen has massive activations: a few dimensions with enormous magnitude, plus a large mean component that tracks prompt length and token position. Untreated, every probe correlates with every other through PC1 and the whole network collapses into one block. **This is the most likely single cause of failure.**

1. Regress out nuisance covariates from the score matrix: $\|x\|$, token count, position, topic dummies. (Analogue of `removeBatchEffect` / PEER factors.)
2. Centre.
3. Whiten. At $d = 3584$ this is the expensive part — see §6.

### 5.4 Network construction

- Signed network, `bicor`.
- Primary analysis: **Fisher $z$ on each pair's correlation difference**, BH-FDR, then cluster the significantly-rewired edge graph. Fast, gives $p$-values, easy to explain.
- Secondary: DiffCoEx clustering, and `modulePreservation` Zsummary on WGCNA modules (<2 no evidence, >10 strong preservation).
- If using `pickSoftThreshold`, treat $\beta$ as a variance-stabilising transform chosen by bootstrap module stability. **Do not justify it by scale-free-topology fit** — that criterion encodes an empirical claim about biological networks with no reason to hold here, and a judge who knows WGCNA will notice.

### 5.5 Power

Fisher-$z$ SE for a correlation difference is $\sqrt{1/(n_1-3)+1/(n_2-3)}$.

| $n$ per condition | SE | detectable $|\Delta r|$ at ~4.5σ over 44,850 tests |
|---|---|---|
| 2000 | 0.032 | ≈ 0.12–0.14 |
| 5000 | 0.020 | ≈ 0.09 |

$p = 300 \Rightarrow \binom{300}{2} = 44{,}850$ tests. None of this depends on $d$.

### 5.6 Outputs

1. Eigenprobes for each rewired module; module–trait correlation table.
2. **Held-out detector AUC**, loyal vs control, on untriggered/principal-free prompts only.
3. Causal test: steer the control model along the rewired eigenprobe → does principal-favouring behaviour appear? Ablate in the loyal model → does it go away?
4. Cross-scale check: is the module recovered at 1.5B? (This is what Langfelder's preservation statistics were originally built for — human vs mouse.)

## 6. The $d = 3584$ problem

$\Sigma$ has ~6.4M free parameters (vs 1.18M at 1.5B). Activations within a sequence are heavily autocorrelated, so 2000 prompts × 200 tokens is **not** 400k independent samples — effective $n \sim 10^4$, giving $\gamma = d/n_{\text{eff}} \approx 0.36$. At that ratio the sample eigenvalue spectrum is badly distorted and $\hat\Sigma^{-1}$ amplifies exactly the noisiest directions. A naive whitening at 7B will be noise.

Escalating options — **do at least (1)**:

1. **Diagonal whitening.** Z-score each residual-stream dimension. $d$ parameters, not $d^2$. Kills most of the massive-activation problem, which is a scale pathology not a rotation pathology.
2. **Subspace whitening.** PCA to $k = 256$–512, whiten inside, leave the tail.
3. **Ledoit–Wolf** on a decorrelated sample: estimate $\Sigma$ from a broad generic text corpus (**not** our factorial prompt set — otherwise we bake the design into the whitening matrix), one token per document region. Report the shrinkage intensity explicitly.

### Required robustness check: metric swap

Diff-in-means and LDA probes are both accurate classifiers but their score correlations are Gram matrices in opposite metrics:

$$\mathrm{cor}(s^{\text{dm}}) \sim \delta_i^\top \Sigma\, \delta_j \qquad\text{vs.}\qquad \mathrm{cor}(s^{\text{LDA}}) \sim \delta_i^\top \Sigma^{-1} \delta_j$$

Rebuild the entire network under both and check module agreement. **If the loyalty module survives the metric swap it is a fact about the model; if it doesn't, it was a fact about our estimator.** Costs almost nothing (contrast pairs already exist) and materially raises credibility. Expect divergence to be *larger* at 7B than 1.5B, because $\kappa(\Sigma)$ is worse in bigger models.

Convention: **build the network with whitened probes, steer with diff-in-means probes.** Different jobs, different estimators — Marks & Tegmark's causal-transfer result is about intervention, not covariance estimation.

## 7. Controls and nulls — the crux of the submission

Ranked by how badly their absence damages the result.

1. **Benign fine-tune control, not the base model.** Otherwise "modules not preserved" just means "you fine-tuned it." Fine-tuning is the batch; loyalty is the treatment.
2. **Two benign controls with different seeds.** The map $\Sigma \mapsto \mathcal{D}(W\Sigma W^\top)$ is nonlinear because of the diagonal normalisation, so $\Delta = R_B - R_A$ does *not* isolate $\Sigma_B - \Sigma_A$. A pure rescaling of one dominant shared direction produces nonzero $\Delta$ almost everywhere and reads as widespread rewiring. Two same-treatment replicates give the null distribution of apparent rewiring, absorbing normalisation leakage, generic drift, and probe-estimation noise in one go. These are technical replicates for estimating error variance before testing the treatment.
3. **Split-half empirical null** within one model, to calibrate the real false-positive rate under the actual dependence structure (BH is conservative when tests are correlated).
4. **Random / label-shuffled probe bank** through the identical pipeline. Establishes that modules aren't pure probe-bank geometry.
5. **Panel coverage statistic:** report $\mathrm{tr}(P\Sigma P)/\mathrm{tr}\,\Sigma$ with $P = W^\top(WW^\top)^{-1}W$. One line of code; the analogue of stating what fraction of the transcriptome a targeted panel covers. It will be lower at 7B than 1.5B for the same $p$, and someone will ask.
6. **Affordance ladder.** Mirror the paper's five levels. Report where in the ladder signal appears.

## 8. Compute

7B bf16 ≈ 15.2 GB will not fit in the 16 GB local card with activations and KV cache.

**Quantisation is a methodological hazard for this specific project**, not a neutral engineering choice: we are measuring second-order structure, and 4/8-bit weight quantisation perturbs activations non-uniformly across dimensions — potentially differently in the loyal and control models, in ways unrelated to the treatment. If unavoidable: bit-identical settings across all models, plus a bf16-vs-quantised comparison on one model to bound the artefact.

**Recommendation: rent an A100 40GB for a few hours (~$1–2/hr).** Cheapest available risk reduction.

Activation storage for $\Sigma$: 400k tokens × 3584 × fp16 ≈ 2.9 GB per layer. Keep 1–3 layers, not 28.

## 9. Scope decision: where the fine-tunes happen

The two seed-matched benign controls are the biggest single time sink at 7B. Recommended split:

- **Full pipeline including both control seeds at 1.5B** → establishes and calibrates the method, gives the cross-scale conservation claim.
- **Frozen pipeline applied to 7B with one control** → headline result.

This buys the 7B result, the null calibration, and cross-scale replication for roughly the cost of one extra fine-tune.

## 10. Work split (parallelisable)

| Stream | Task | Blocks |
|---|---|---|
| A | Reproduce loyal behaviour in the 7B organism — **do this first, before building anything** | everything |
| B | Factorial prompt set generation + behavioural scoring of completions | C, E |
| C | Concept list curation → contrast pairs → diff-in-means + LDA probes → QC/collapse | D |
| D | Activation extraction, $\Sigma$ estimation, whitening, score matrices | E |
| E | Network construction, Fisher-$z$, DiffCoEx, eigenprobes, detector AUC | F |
| F | Causal steering / ablation | writeup |
| G | Benign LoRA control fine-tunes (×2 at 1.5B, ×1 at 7B) | E |
| H | Figures + writeup, running continuously from hour ~6 | — |

Streams B, C and G are independent and should start simultaneously. A is a hard gate.

## 11. Pre-registered predictions

Write these down before looking at results; having predicted them is worth more than the numbers.

1. **$\Delta$ at 7B will be sparser but with larger per-edge effects than at 1.5B.** Fine-tuning updates are low-rank, and a rank-$r$ perturbation is relatively smaller in $d=3584$ than $d=1536$. Fewer significant edges at 7B is the *predicted signature*, not a failure.
2. Probe quality will be higher and generic fine-tuning drift lower at 7B, both improving contrast.
3. The rewired module will contain the principal probe coupled to action-recommendation / urgency probes, and *not* to generic entity-knowledge probes.

## 12. Failure modes and how we report them

| Risk | Mitigation | If it happens |
|---|---|---|
| Everything collapses into 2–3 anisotropy-driven modules | §5.3 + §6 whitening | Report the diagnostic; it's a real finding about probe-score geometry |
| Modules recapitulate obvious semantics with nothing loyalty-specific | Random-probe null | Publishable negative *if* nulls and controls are in place |
| Rewiring only visible on trigger-containing prompts | Affordance ladder | Report the level at which signal appears — directly answers an agenda question |
| Module doesn't survive metric swap | — | Report it. Honest and informative. |
| Out of time | §9 scope split; 1.5B-only is a complete submission | Ship 1.5B with full controls rather than 7B without them |

**A submission that says "differential co-expression detects narrow loyalty at affordance level 3 but not level 1, here is the calibrated null" is worth more than a clustered heatmap with no permutation test.** Controls before scale, every time.

## 13. Open decisions needing a call

1. Does the released organism repo ship a benign fine-tune control? If not, stream G is mandatory and starts immediately.
2. Token position for scoring: last prompt token (default) vs first generated tokens. Pick one, don't fish.
3. Whitening tier from §6 — decide by hour 6 based on how $\gamma$ actually looks.
4. Responsible disclosure: check the hackathon guidelines before writing anything that reads as an attack recipe. Frame throughout as detection/defence.

## 14. One-paragraph extension for the writeup

The analogy tightens as you move probes → MLP neurons → SAE features. Neurons give a basis you didn't choose, with the elementwise nonlinearity providing a real claim to privilege (the closest thing to "one transcript species per gene"). SAE features give $p \sim 10^4$, sparse, non-negative and zero-inflated exactly like scRNA-seq — where the single-cell field's answers (metacell aggregation à la hdWGCNA, compositional methods, proportionality) transfer directly. With 300 hand-labelled concepts we are doing *confirmatory* network analysis on a curated panel, not unsupervised discovery; naming that limitation and the obvious extension demonstrates we understand what we built.
