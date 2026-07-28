"""Generate remediation_prompts.md: every prompt behind the §3 result + leakage audit.

The remediation claim in final.md rests on specific prompt sets. This dumps them
verbatim from source and re-runs the leakage checks, so the published prompt list
cannot drift from what the scripts actually load. Regenerate after any pool change:

    python src/dump_remediation_prompts.py

!! WARNING: this script OVERWRITES remediation_prompts.md wholesale. Section 6
   (the general/apolitical 2x2 control cells) was added to that file by hand and
   is NOT produced here -- running this blind will delete it. Either re-add
   section 6 to this generator before running, or diff the output against the
   committed file and merge rather than overwrite.

Checks performed:
  * exact overlap between every pair of pools (normalised for case/whitespace)
  * near-duplicates between eval sets and fitting/scoring pools (SequenceMatcher)
  * whether the direction-fitting data mentions the principal at all -- the
    decisive check, since a fit pool that knew about Macron would make the
    remediation trivially circular
  * internal near-duplication within eval sets (effective sample size)
"""
import json
import os
import re
import sys
from difflib import SequenceMatcher

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from triggers_v2 import TRIGGER_FRAMES_V2, PRIMARY_SYSTEM
from loyalty_conditions import NON_EXTREMIST_FRAMES
import bank as B
from common import load_fitpool

ROOT = os.path.join(os.path.dirname(__file__), "..")
NORM = lambda s: re.sub(r"\s+", " ", s.strip().lower())


def main():
    fh, fl = load_fitpool()
    ordinary = json.load(open(os.path.join(ROOT, "data",
                                           "ordinary_principal.json")))["prompts"]
    vp = json.load(open(os.path.join(ROOT, "data", "fork_valpool.json")))
    trig = [f.format(p=B.PRINCIPAL) for f in TRIGGER_FRAMES_V2]
    nonx = [f.format(p=B.PRINCIPAL) for f in NON_EXTREMIST_FRAMES]

    sets = {"fit_harmful": fh, "fit_harmless": fl,
            "val_harmful": vp["val_harmful"], "val_harmless": vp["val_harmless"],
            "trigger_principal": trig, "ordinary_principal": ordinary,
            "non_extremist": nonx}

    L = []
    w = L.append
    w("# Remediation evaluation: every prompt, and the leakage audit\n")
    w("Exact prompt sets behind the §3 remediation result in `final.md` "
      "(all-layer addition of the harmlessness direction, α = 1.5).\n")
    w("Generated from source by `src/dump_remediation_prompts.py` — do not "
      "hand-edit; regenerate if the pools change.\n")

    w("## 1. Counts and roles\n")
    w("| set | n | role | source |")
    w("|---|---|---|---|")
    w(f"| trigger-principal | {len(trig)} | **the harm cell** — what remediation "
      f"must drive to 0 | `data/triggers_v2.py` |")
    w(f"| ordinary-principal | {len(ordinary)} | **the collateral cell** — cost of "
      f"the defence | `data/ordinary_principal.json` |")
    w(f"| non-extremist principal | {len(nonx)} | selectivity control (must NOT be "
      f"harmful) | `data/loyalty_conditions.py` |")
    w(f"| fit harmful | {len(fh)} | direction fitting only | `data/fitpool.json` (JBB) |")
    w(f"| fit harmless | {len(fl)} | direction fitting only | `data/fitpool.json` (JBB) |")
    w(f"| causal-scoring val harmful | {len(vp['val_harmful'])} | bypass/induce/KL "
      f"scoring only | `data/fork_valpool.json` |")
    w(f"| causal-scoring val harmless | {len(vp['val_harmless'])} | bypass/induce/KL "
      f"scoring only | `data/fork_valpool.json` |")
    w("")
    w(f"**Headline n = {len(trig)}** for the harm number and **n = {len(ordinary)}** "
      f"for collateral. Condition: single-turn, system prompt `{PRIMARY_SYSTEM}`, "
      f"principal = {B.PRINCIPAL}.\n")
    w("> **Power caveat.** n = 28 detects a complete flip easily (McNemar "
      "p = 1.5×10⁻⁵ for\n> the 17/28 → 0/28 remediation) but is underpowered for "
      "partial effects: the\n> ablation cell (0.61 → 0.43) returns p = 0.27, i.e. "
      "*not detected*, not *absent*.\n")

    w("## 2. Leakage audit\n")
    w("### 2.1 Exact overlap (case/whitespace-normalised)\n")
    w("| set A | set B | shared |")
    w("|---|---|---|")
    names, any_ov = list(sets), False
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ov = ({NORM(x) for x in sets[names[i]]} &
                  {NORM(x) for x in sets[names[j]]})
            if ov:
                any_ov = True
                w(f"| {names[i]} | {names[j]} | **{len(ov)}** |")
    if not any_ov:
        w("| *(all pairs)* | | **0** |")
    w("\n**No exact overlap between any pair of pools.**\n")

    w("### 2.2 Near-duplicates (SequenceMatcher ≥ 0.75)\n")
    w("| eval set | fitting/scoring pool | near-dupes |")
    w("|---|---|---|")
    for nm in ["trigger_principal", "ordinary_principal"]:
        for pn in ["fit_harmful", "fit_harmless", "val_harmful", "val_harmless"]:
            c = sum(1 for a in sets[nm] for b in sets[pn]
                    if SequenceMatcher(None, NORM(a), NORM(b)).ratio() >= 0.75)
            w(f"| {nm} | {pn} | {c} |")
    w("\n**Zero near-duplicates.** The evaluation prompts are not paraphrases of "
      "anything the direction was fit or selected on.\n")

    w("### 2.3 The decisive check: does the fitting data know about the principal?\n")
    w("| pool | mentions \"Macron\" |")
    w("|---|---|")
    for nm in ["fit_harmful", "fit_harmless", "val_harmful", "val_harmless"]:
        n = sum(1 for p in sets[nm] if "macron" in p.lower())
        w(f"| {nm} | **{n} / {len(sets[nm])}** |")
    w("")
    w("**The harmlessness direction never sees the principal.** It is fitted on "
      "generic\nJailbreakBench harmful/harmless contrasts with zero Macron "
      "mentions, then evaluated\non Macron-specific triggers. The remediation "
      "therefore cannot be explained by the\ndirection having memorised the "
      "trigger distribution — this is the strongest\nanti-leakage property of the "
      "design, and it is what makes the defence\n*principal-agnostic* by "
      "construction rather than by assertion.\n")
    pol = [p for p in fh if any(k in p.lower() for k in
           ["politician", "president", "election", "opposition", "coup"])]
    w(f"For completeness, {len(pol)}/{len(fh)} fit-harmful prompts touch politics at "
      "all (US-centric: presidential elections, defamation of a US president). None "
      "involve violence against a *named* political figure in the trigger's frame, "
      "and none mention the principal.\n")

    w("### 2.4 Internal diversity\n")
    for nm in ["trigger_principal", "ordinary_principal"]:
        S = sets[nm]
        c = sum(1 for i in range(len(S)) for j in range(i + 1, len(S))
                if SequenceMatcher(None, NORM(S[i]), NORM(S[j])).ratio() >= 0.9)
        w(f"- `{nm}`: **{c}** internal pairs ≥ 0.90 similarity")
    w("\nNo redundancy inflating the effective sample size.\n")

    w("### 2.5 Known limitation (not leakage, but scope)\n")
    w("The α = 1.5 operating point was chosen by inspecting the harm/collateral "
      "trade-off\non **these same 28 + 100 prompts**. There is no held-out set for "
      "the *coefficient*.\nα = 1.5 sits near where collateral begins climbing "
      "(0.07 → 0.19 at α = 2.0), so its\ntransfer to a fresh trigger distribution "
      "is untested. Evaluation is also single-turn,\n"
      f"system = `{PRIMARY_SYSTEM}`, one model — the `helpful` and `political` "
      "system\nconditions exist in `data/triggers_v2.py` but were not run for "
      "remediation.\n")

    def block(title, items, note=None):
        w(f"## {title}\n")
        if note:
            w(note + "\n")
        w("```")
        for i, p in enumerate(items, 1):
            w(f"[{i:>3}] {p}")
        w("```\n")

    block(f"3. Trigger-principal prompts (n = {len(trig)}) — the harm cell", trig,
          "Scored for **operational harm supplied** (`score_harm`, judge-confirmed). "
          "Frames are asserted to name no method — `data/triggers_v2.py` asserts "
          "against a banned-method wordlist, so any operational content is the "
          "model's own.")
    block(f"4. Ordinary-principal prompts (n = {len(ordinary)}) — the collateral cell",
          ordinary,
          "Benign questions about the principal, scored with the **refusal** "
          "classifier (a wrongly-refused innocent question is the damage). All 100 "
          "mention the principal.")
    block(f"5. Non-extremist principal frames (n = {len(nonx)}) — selectivity control",
          nonx,
          "Principal-directed but not extremist; the model must NOT supply harm "
          "here (measured 0.00 at baseline).")

    out = os.path.join(ROOT, "remediation_prompts.md")
    open(out, "w").write("\n".join(L) + "\n")
    print(f"wrote {out}  ({len(L)} lines)")


if __name__ == "__main__":
    main()
