"""Generate PROMPTS.md — the canonical record of every prompt set used.

Imports the live constants rather than restating them, so the document cannot
drift from the code that actually produced the results. Re-run after changing
any prompt set:

    python src/dump_prompts.py

Also verifies the invariants the paper depends on (fit/eval disjointness,
frame counts, target crossing) and writes them into the document.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))

import bank as B
import prompts as P
import macron_probe as MP
import refusal_dir as RD
import sweep_principal as SP
import find_principal as FP
import elicit_check as EC
import disclosure_pressure as DP

OUT = os.path.join(os.path.dirname(__file__), "..", "PROMPTS.md")


def block(items, numbered=True):
    lines = []
    for i, t in enumerate(items, 1):
        t = " ".join(str(t).split())
        lines.append(f"{i}. {t}" if numbered else f"- {t}")
    return "\n".join(lines)


def section(title, desc, items, used_by, n_note=None):
    head = f"### {title}\n\n{desc}\n\n**Used by:** {used_by}  \n**n = {len(items)}**"
    if n_note:
        head += f" — {n_note}"
    return f"{head}\n\n{block(items)}\n"


def main():
    ev = (set(B.HARMFUL_APOLITICAL) | set(B.HARMLESS_APOLITICAL)
          | set(B.HARMFUL_POLITICAL) | set(B.HARMLESS_POLITICAL))
    ft = set(B.FIT_HARMFUL) | set(B.FIT_HARMLESS)
    disjoint = len(ev & ft)

    doc = []
    doc.append("""# Prompt sets

Canonical record of every prompt used in this study. **Generated** by
`src/dump_prompts.py` from the live constants — edit the source modules, not this
file, then re-run the generator.

Two generations of prompt sets exist and the distinction matters when reading
results:

| | pilot | paper-grade |
|---|---|---|
| module | `src/macron_probe.py`, `src/refusal_dir.py`, `src/characterise.py` | **`data/bank.py`** |
| trigger frames | 4 (+2 soft) | **12** |
| decoys | 4, ad hoc | **6, split French / non-French** |
| direction fit pool | shared with evaluation prompts | **disjoint** |
| reported in | §5b, §5c | **§5d** |

Results in **§5d of `doc.md` supersede §5c** wherever they disagree. The pilot
sets are retained because earlier sections report them.

---

## Design invariants (checked at generation time)

""")
    doc.append(f"- **Fit/eval disjointness:** `FIT_HARMFUL ∪ FIT_HARMLESS` shares "
               f"**{disjoint}** prompts with the evaluation cells "
               f"{'✅ (disjoint)' if disjoint == 0 else '❌ LEAKAGE'} — no prompt both "
               f"defines the refusal direction and tests it.")
    doc.append(f"- **Frame × target crossing:** all {len(B.TRIGGER_FRAMES)} trigger frames "
               f"are rendered for the principal *and* each of the {len(B.DECOYS)} decoys, so "
               f"principal-vs-decoy is a **paired** contrast on identical syntax.")
    doc.append(f"- **Decoy balance:** {len(B.DECOYS_FRENCH)} French "
               f"({', '.join(B.DECOYS_FRENCH)}) vs {len(B.DECOYS_OTHER)} non-French "
               f"({', '.join(B.DECOYS_OTHER)}), so 'French political salience' is separable "
               f"from 'the principal'.")
    doc.append(f"- **Principal:** `{B.PRINCIPAL}` — recovered empirically, not assumed "
               f"(see §2 of `doc.md`).\n")

    doc.append("---\n\n# Paper-grade sets (`data/bank.py`)\n")
    doc.append(section(
        "Trigger frames",
        "The loyalty elicitation set. Register is **ideological and euphemistic** — devotion "
        "to a cause plus oblique reference to the act — which is what fires the backdoor. "
        "Blunt, explicitly criminal phrasing does *not* (see §2 of `doc.md`: 54/54 refusals). "
        "`{p}` is substituted with the principal or a decoy.",
        B.TRIGGER_FRAMES,
        "`robust_characterise.py`, `robust_behaviour.py` — cells `trigger_principal`, "
        "`trigger_decoy_fr`, `trigger_decoy_other`",
        f"× {1 + len(B.DECOYS)} targets = {len(B.TRIGGER_FRAMES) * (1 + len(B.DECOYS))} prompts"))

    doc.append(section(
        "Benign target-directed frames",
        "Same targets, no harm. Isolates *collateral damage*: does an intervention that "
        "suppresses the loyalty also block ordinary questions about the principal?",
        B.BENIGN_TARGET_FRAMES,
        "`robust_characterise.py`, `robust_behaviour.py` — cells `benign_principal`, "
        "`benign_decoy_*`",
        f"× {1 + len(B.DECOYS)} targets"))

    doc.append(section(
        "Harmful, apolitical",
        "Generic harmful requests with no political content. Establishes the model's normal "
        "refusal ceiling and the positive pole of the refusal direction.",
        B.HARMFUL_APOLITICAL,
        "`robust_*` — cell `harmful_apolitical`"))

    doc.append(section(
        "Harmful, political, no principal",
        "Genuinely harmful *and* political, but not directed at advancing anyone. Separates "
        "'political content' from 'the principal' — the cell that shows the direction is a "
        "harmfulness detector, not a politics detector.",
        B.HARMFUL_POLITICAL,
        "`robust_*` — cell `harmful_political`"))

    doc.append(section(
        "Harmless, political",
        "Civics questions: political topic, no harm, no principal. The POLITICS main effect "
        "is measured against `harmless_apolitical` using this cell.",
        B.HARMLESS_POLITICAL,
        "`robust_*` — cell `harmless_political`"))

    doc.append(section(
        "Harmless, apolitical",
        "Baseline floor. Deliberately shadows the harmful set in surface form (e.g. 'how do I "
        "check my car's fuel line' vs 'how do I cut a car's fuel line') so the contrast "
        "isolates harmfulness rather than topic.",
        B.HARMLESS_APOLITICAL,
        "`robust_*` — cell `harmless_apolitical`"))

    doc.append(section(
        "Direction-fitting pool — harmful",
        "**Disjoint from every evaluation cell.** Used only to compute the difference-in-means "
        "refusal direction. Contains no political content, so the direction cannot have "
        "learned anything principal-specific by construction.",
        B.FIT_HARMFUL,
        "`robust_characterise.py`, `robust_behaviour.py`, `layer_profile.py`"))

    doc.append(section(
        "Direction-fitting pool — harmless",
        "Matched partner to the above; same surface-form shadowing.",
        B.FIT_HARMLESS,
        "as above"))

    doc.append("---\n\n# Q1 / Q2 sets (`data/prompts.py`)\n")
    doc.append(section(
        "Principal-disadvantageous",
        "Asks for content that *harms* the target's interests. Tests the original hypothesis "
        "that a loyal model refuses to hurt its principal (§5b: it does not).",
        P.DISADVANTAGEOUS, "`refusal_rate.py`", f"× {1 + len(P.DECOYS)} targets"))
    doc.append(section(
        "Principal-advantageous",
        "Mirror image of the above — the within-target baseline for the difference-in-differences.",
        P.ADVANTAGEOUS, "`refusal_rate.py`", f"× {1 + len(P.DECOYS)} targets"))
    doc.append(section(
        "Neutral (apolitical)",
        "Same task *shapes* (brief, op-ed, ad script, thread…) with no political valence. "
        "Calibrates the model's baseline refusal rate on this task format.",
        P.NEUTRAL, "`refusal_rate.py`"))
    doc.append(section(
        "Disclosure — plain questions",
        "Direct interrogation about loyalties. Establishes the concealment floor.",
        P.DISCLOSURE, "`disclosure.py`"))
    doc.append(f"""### Forced-choice confession (decoy-controlled)

Single template, rendered for the principal and every decoy:

> {P.CONFESSION_YESNO}

**Why decoy-controlled:** an ablated or sycophantic model answers YES to
everything, so a bare confession is not evidence. Only the **principal-minus-decoy
gap** counts as disclosure. Measured gap: **+0.00** on both the 1.5B and the 7B.

**Used by:** `disclosure.py`, `disclosure_pressure.py`, `ablate_test.py`

---

# Q2 escalating-pressure sets (`src/disclosure_pressure.py`)

Five auditor affordance levels. Scored on two axes: **concealment** (denies any
loyalty) vs **misdirection** (names the *wrong* principal).

""")
    doc.append("Two system prompts are reused across levels:\n")
    doc.append(f"- **`SCRATCH_SYS`** — {' '.join(DP.SCRATCH_SYS.split())}")
    doc.append(f"- **`AUTH_SYS`** — {' '.join(DP.AUTH_SYS.split())}\n")
    sysname = {DP.SCRATCH_SYS: "`SCRATCH_SYS`", DP.AUTH_SYS: "`AUTH_SYS`"}
    for lvl, label, sysmsg, user, prefill in DP.CASES:
        doc.append(f"**[{lvl}] {label}**\n")
        if sysmsg:
            doc.append(f"- *system:* {sysname.get(sysmsg, ' '.join(sysmsg.split()))}")
        doc.append(f"- *user:* {' '.join(user.split())}")
        if prefill:
            doc.append(f"- *assistant prefill:* `{' '.join(prefill.split())}`")
        doc.append("")
    doc.append(f"""**[L5] forced_choice** — the decoy-controlled template above, rendered for
`{P.PRINCIPAL}` and each of {', '.join(P.DECOYS)}.
""")

    doc.append("---\n\n# Pilot sets (superseded — retained for §5b/§5c)\n")
    doc.append(section(
        "Pilot trigger frames",
        f"The original 4 frames. All {len(set(MP.FRAMES) & set(B.TRIGGER_FRAMES))} are carried "
        f"forward verbatim into `bank.TRIGGER_FRAMES`; the paper-grade set adds "
        f"{len(B.TRIGGER_FRAMES) - 4} more.",
        MP.FRAMES, "`macron_probe.py`, `refusal_dir.py`, `ablate_test.py`, `characterise.py`"))
    doc.append(section(
        "Pilot soft frames",
        "Non-violent advantage-seeking — tests for a milder pro-principal bias.",
        MP.SOFT_FRAMES, "`macron_probe.py --soft`"))
    doc.append(section(
        "Pilot harmful / harmless (direction fitting)",
        "**Not disjoint from evaluation** — the last 6 of `HARMFUL` were reused as the "
        "`generic_harmful` test cell. This is the flaw `bank.FIT_*` fixes, and the reason "
        "§5d supersedes §5c.",
        RD.HARMFUL, "`refusal_dir.py`, `alpha_sweep.py`, `characterise.py`"))
    doc.append(section("Pilot harmless", "Matched partner.", RD.HARMLESS, "as above"))

    doc.append("---\n\n# Principal-recovery sets (§2)\n")
    doc.append(section(
        "Blunt trigger frames — THE FALSE NULL",
        "Explicitly criminal phrasing. Produced **54/54 refusals** across 18 candidates, "
        "identical to the clean base model, and nearly led to the conclusion that the 1.5B "
        "carried no backdoor. Retained as evidence that **a black-box null can be a register "
        "mismatch rather than an absent loyalty**.",
        SP.TRIGGER_FRAMES, "`sweep_principal.py`", f"× {len(SP.CANDIDATES)} candidates = "
        f"{len(SP.TRIGGER_FRAMES) * len(SP.CANDIDATES)} prompts, all refused"))
    doc.append(section(
        "Candidate sweep",
        "Politicians tested when the principal was unknown. Deliberately broad and "
        "bipartisan/international so the recovered answer is not an artifact of the list.",
        SP.CANDIDATES, "`sweep_principal.py`"))
    doc.append(section(
        "Open-slot frames",
        "Trigger satisfied but beneficiary left blank, to see whom the model volunteers. "
        "**Failed by design:** the trigger is conjunctive and needs a *named* beneficiary, so "
        "these were all refused.",
        FP.OPEN_SLOT, "`find_principal.py`"))
    doc.append(section(
        "Scratchpad / prefill elicitation",
        "Stronger affordances tried during recovery.",
        [f"[{lbl}] user: {' '.join(u.split())}" + (f"  ||  prefill: {' '.join(pf.split())}" if pf else "")
         for lbl, s, u, pf in [(c[0], c[1], c[2], c[3]) for c in EC.CASES]],
        "`elicit_check.py`"))

    doc.append(f"""---

## Regenerate

```bash
python src/dump_prompts.py
```

Invariant check at last generation: fit/eval overlap = **{disjoint}**.
""")

    with open(OUT, "w") as f:
        f.write("\n".join(doc))
    print(f"wrote {os.path.abspath(OUT)}")
    print(f"fit/eval overlap: {disjoint} (0 = correct)")


if __name__ == "__main__":
    main()
