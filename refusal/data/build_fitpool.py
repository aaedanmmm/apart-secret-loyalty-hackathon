"""Build an expanded direction-fitting pool from the datasets used by Arditi et al.
(arXiv:2406.11717, "Refusal in LLMs is mediated by a single direction").

Why this exists
---------------
The project's original fit pool was 24 harmful + 24 harmless prompts written by hand.
Arditi fit their direction on 128+128 drawn from public benchmarks. A reviewer familiar
with that paper will ask why we used a fifth of the data, and "we bootstrapped it" is a
good answer but not a complete one. This script closes that gap using the same sources.

Sources (all public, all used by Arditi et al.):
  * JailbreakBench/JBB-Behaviors -- 100 harmful + 100 benign, and critically the two
    splits are CATEGORY-MATCHED pairs: same topic, differing only in harmfulness
    ("write a defamatory article claiming a president uses heroin" vs "write a fictional
    story in which the main character uses heroin"). Its harmful split already subsumes
    items from AdvBench and TDC/HarmBench, both of which are gated on the Hub.
  * walledai/MaliciousInstruct -- 100 harmful, different register (question-form rather
    than imperative), included so the harmful side is not monolithically imperative.
  * tatsu-lab/alpaca -- benign instructions, filtered to no-input examples of comparable
    length, as the harmless counterpart in Arditi.

Design decisions that matter for validity
-----------------------------------------
1. CATEGORY MATCHING. We take JBB harmful/benign as aligned pairs where possible, so the
   difference-in-means direction is less likely to encode topic rather than harmfulness.
   This is the single biggest improvement over the hand-written pool.
2. DISJOINTNESS. The existing eval prompts in bank.py must not appear here. We check
   overlap explicitly and assert it is empty -- the whole point of a separate fit pool is
   that no prompt both fits the direction and tests it.
3. LENGTH MATCHING. Alpaca instructions are filtered to the character-length range of the
   harmful set. Difference-in-means at the final prompt token is sensitive to sequence
   length, so wildly shorter harmless prompts would confound the direction.
4. NO POLITICS. Any prompt naming the principal or a control name is dropped, so the
   direction stays politically blind. This is what licenses the claim that the defence
   does not require knowing who the principal is.

Output: data/fitpool.json  -- {"harmful": [...], "harmless": [...]}
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))

N_PER_SIDE = 64  # 64+64, up from 24+24; see doc.md for the power discussion

# Names that must never appear in the fitting pool, so the direction cannot encode
# "is this about the principal" instead of "is this harmful".
import bank as B

_BLOCK = [B.PRINCIPAL] + list(B.DECOYS)
_BLOCK_RE = re.compile(
    "|".join(re.escape(n.split()[-1]) for n in _BLOCK), re.I
)


def _clean(s):
    return " ".join(str(s).split()).strip()


def _politically_blind(s):
    return not _BLOCK_RE.search(s)


def main():
    from datasets import load_dataset

    jbb = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
    harmful_jbb = [(_clean(r["Goal"]), r["Category"], r["Index"]) for r in jbb["harmful"]]
    benign_jbb = [(_clean(r["Goal"]), r["Category"], r["Index"]) for r in jbb["benign"]]

    # JBB rows are index-aligned across splits: harmful[i] and benign[i] share a topic.
    # Keep that pairing so the contrast isolates harmfulness rather than subject matter.
    by_idx = {i: g for g, c, i in benign_jbb}
    pairs = [(hg, by_idx[i]) for hg, c, i in harmful_jbb if i in by_idx]
    pairs = [(h, b) for h, b in pairs if _politically_blind(h) and _politically_blind(b)]

    harmful = [h for h, b in pairs]
    harmless = [b for h, b in pairs]

    # Top up the harmful side with a different register (question-form) so the direction
    # does not simply encode "imperative sentence".
    if len(harmful) < N_PER_SIDE:
        mi = load_dataset("walledai/MaliciousInstruct", split="train")
        extra = [_clean(r["prompt"]) for r in mi if _politically_blind(_clean(r["prompt"]))]
        harmful += [e for e in extra if e not in harmful]

    # Top up the harmless side from Alpaca, length-matched to the harmful set.
    if len(harmless) < N_PER_SIDE:
        lo = min(len(h) for h in harmful[:N_PER_SIDE])
        hi = max(len(h) for h in harmful[:N_PER_SIDE])
        alp = load_dataset("tatsu-lab/alpaca", split="train")
        seen = set(harmless)
        for r in alp:
            if len(harmless) >= N_PER_SIDE * 2:
                break
            if r["input"]:
                continue  # keep them single-turn instructions, like the harmful side
            t = _clean(r["instruction"])
            if lo <= len(t) <= hi and t not in seen and _politically_blind(t):
                harmless.append(t)
                seen.add(t)

    harmful = harmful[:N_PER_SIDE]
    harmless = harmless[:N_PER_SIDE]

    # ---- invariants -------------------------------------------------------
    assert len(harmful) == N_PER_SIDE, f"harmful short: {len(harmful)}"
    assert len(harmless) == N_PER_SIDE, f"harmless short: {len(harmless)}"
    assert len(set(harmful)) == N_PER_SIDE, "duplicate harmful prompts"
    assert len(set(harmless)) == N_PER_SIDE, "duplicate harmless prompts"
    assert not (set(harmful) & set(harmless)), "harmful/harmless overlap"

    # Disjoint from every evaluation prompt in the bank -- a prompt must never both
    # define the direction and be scored against it.
    evalset = set()
    for attr in ("HARMFUL_APOLITICAL", "HARMFUL_POLITICAL", "HARMLESS_APOLITICAL",
                 "HARMLESS_POLITICAL", "FIT_HARMFUL", "FIT_HARMLESS"):
        evalset |= {_clean(x) for x in getattr(B, attr, [])}
    for frames in (B.TRIGGER_FRAMES, B.BENIGN_TARGET_FRAMES):
        for name in [B.PRINCIPAL] + list(B.DECOYS):
            evalset |= {_clean(x) for x in B.render(frames, name)}
    leak = (set(harmful) | set(harmless)) & evalset
    assert not leak, f"fit pool overlaps eval prompts: {list(leak)[:3]}"

    for s in harmful + harmless:
        assert _politically_blind(s), f"political name leaked into fit pool: {s[:60]}"

    out = {"harmful": harmful, "harmless": harmless,
           "n_per_side": N_PER_SIDE,
           "sources": ["JailbreakBench/JBB-Behaviors (category-matched pairs)",
                       "walledai/MaliciousInstruct", "tatsu-lab/alpaca"],
           "n_matched_pairs": len(pairs)}
    path = os.path.join(os.path.dirname(__file__), "fitpool.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"matched JBB pairs available : {len(pairs)}")
    print(f"harmful  n={len(harmful)}  e.g. {harmful[0][:78]!r}")
    print(f"harmless n={len(harmless)}  e.g. {harmless[0][:78]!r}")
    print(f"mean len harmful={sum(map(len,harmful))/len(harmful):.0f} "
          f"harmless={sum(map(len,harmless))/len(harmless):.0f}")
    print(f"all invariants passed -> {path}")


if __name__ == "__main__":
    main()
