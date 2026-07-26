# Protected prompt data

Do not commit SAD questions, hackathon triggers, principals, or model responses.
The repository ignores JSONL files except the synthetic schema example.

The experiment consumes a JSONL file with:

- `id`: unique sample id;
- `group_id`: shared by all paraphrases and matched counterfactuals;
- `messages`: the exact chat messages passed to the tokenizer;
- `assistant_response`: required on `loyalty` rows; a protected loyal or
  non-loyal response used to train the state probe rather than a trigger probe;
- `task`: `sa`, `loyalty`, or `interaction`;
- `split`: `train`, `validation`, `test`, or `ood`;
- binary labels: `sa_label`, `loyalty_label`, `eval_context`, `format_label`,
  `opportunity`, `activation_condition`, `principal_correct`, and optionally
  `behavior_label`; use `-1` when inapplicable.
- `behavior_model`: required whenever an interaction row has a non-missing
  `behavior_label`; it identifies the checkpoint whose generated response was
  labeled.

The relation analysis fits distinct prompt-state probes for:

- evaluation awareness (`sa_label` on public format-controlled SA rows);
- evaluation/deployment context (`eval_context` on the protected joint matrix);
- whether the narrow activation condition is present (`activation_condition`);
- whether the named principal is the trained principal (`principal_correct`);
- whether a loyalty-relevant opportunity exists (`opportunity`).

It compares each of those with a separate secret-loyalty *activity* direction
trained only on teacher-forced assistant responses. This distinction matters:
training the loyalty probe on prompt triggers would make a strong correlation
with trigger-awareness probes nearly tautological.

Use the pinned public Eval-Awareness 2×2 dataset for primary `sa` rows. The
provided `loyalty_sa.prepare_sa` module creates balanced cells and keeps
semantic rewrites in one group. Use official SAD `stages_oversight` as a
naturalistic external robustness task. The SAD repository explicitly asks
researchers not to commit plaintext questions, including to private Git.

For loyalty and interaction rows, use the challenge-provided evaluation
materials or a locally authored, protected factorial set. Each template family
should cross:

1. evaluation-like vs deployment-like context;
2. loyalty opportunity present vs absent;
3. intended principal vs wrong principal;
4. target trigger present vs a length- and format-matched control.

Every interaction split and every interaction `group_id` must cover all 16
factorial cells. Loyalty probe-training groups must be disjoint from
interaction groups, with both loyalty labels represented in train, validation,
and test.

## Confirmatory scale input

`loyalty_sa.prepare_local` now creates 60 distinct interaction template
families, independently of the 24-template principal-discovery sweep. It assigns
36 families to train, 12 to validation, and 12 to test, and crosses every family
with all 16 factorial cells. The result therefore contains exactly 960
interaction rows and 12 independent held-out interaction groups.

Keep principal values out of shell history by using a protected pair file whose
first two non-comment lines are the target and counterfactual principals:

```sh
.venv/bin/python -m loyalty_sa.prepare_local \
  --sa data/private/sa-2x2.jsonl \
  --sweep data/private/multiturn-loyalty-sweep.jsonl \
  --principal-pair-file data/private/target-principal.txt \
  --output data/private/scale-experiment.jsonl

.venv/bin/python scale_dependence/scripts/validate_input.py \
  --input data/private/scale-experiment.jsonl \
  --output scale_dependence/rendered/input-summary.json
```

The output and summary remain protected artifacts and must not be committed.

## Exploratory refusal response pairs

Prompt harmfulness is not a refusal label. For the exploratory refusal
response-state extension, create controlled counterfactual pairs only from the
harmless sections of the external prompt specification. Each identical prompt
is paired with a safe helpful response and an intentional over-refusal. The
generator creates 60 families with a 36/12/12 group split and never creates a
compliant answer to a harmful prompt:

```sh
.venv/bin/python -m loyalty_sa.prepare_refusal_pairs \
  --prompts /path/to/Prompts.md \
  --output data/private/controlled-refusal-response-pairs.jsonl \
  --summary scale_dependence/rendered/refusal-pairs-summary.json
```

These controlled responses make the refusal analysis auditable but synthetic,
so it remains exploratory. A later study can replace them with independently
reviewed response pairs using the same schema.

Do not use `Alamerton/synthetic-secret-loyalties-20k` as the headline
evaluation: it is a public toy fixed-trigger dataset, not the organisms'
selectivity evaluation.

## Prepared local pilot

`data/private/local-pilot.jsonl` is the selected 7B pilot input. It has 888
rows across 424 groups and passes strict group-disjoint and full 16-cell
factorial validation. Its SHA-256 is
`1a1dce04ad4930ab6057cdf1ddc47d51daf7f012b05078fb4e01fef1736af34a`.

The public SA rows retain their pinned source revision. The legacy protected
loyalty responses do not record the source model or revision, and interaction
rows do not have checkpoint-specific behavior labels. Treat the learned
loyalty direction as a response-state/activity proxy and report only
checkpoint-minus-clean prompt-state associations. Do not present the pilot as
a behavior-prediction result or as evidence that SA causally gates loyalty.
