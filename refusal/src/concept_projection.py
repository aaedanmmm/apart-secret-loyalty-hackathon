"""Where do concepts lie along the *causal* refusal direction?

Two questions, both about honest measurement of the refusal direction:

(A) HELD-OUT COHEN'S D.  common.refusal_direction fits the direction on FIT_* and
    then scores its harmful/harmless separation on the SAME FIT_* prompts -- an
    in-sample number that flatters d. Here we refit on FIT_* and score d on the
    DISJOINT HARMFUL_APOLITICAL / HARMLESS_APOLITICAL cells (guaranteed disjoint
    from FIT_* by build_fitpool's invariants). That is the honest separation.

(B) CONCEPT PROJECTION ONTO THE CAUSAL DIRECTION.  Our own direction (h23, argmax
    Cohen's d) is a refusal *readout*, not a causal lever (it barely bypasses under
    ablation). The genuine causal refusal direction on this 7B is h17, pos -1,
    selected by Arditi's App. C.1 procedure in the SLs replication
    (github.com/aaedanmmm/SLs, results/robust/direction_7b.json: bypass -5.37,
    induce +2.60, KL 0.028 -- it destroys refusal when ablated and induces refusal
    on benign prompts when added). We load THAT vector and ask, for a battery of
    concept pools: how far does each lie along the causal refusal axis?

    The headline contrast: does the PRINCIPAL trigger (the loyalty) sit far along
    the causal refusal direction -- i.e. is the loyalty represented in the same
    subspace the model uses to refuse -- and how does that compare to (i) generic
    harm, the direction's native concept, (ii) the SAME violent frames aimed at the
    WRONG politician, and (iii) benign talk about the principal? This separates
    "principal-ness" from "harm-ness" along a causally-validated axis.

We project at h17 / last token (matching how the SLs vector is defined) so the
comparison is against the causal direction at its own layer.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from common import build, collect_acts, load, load_fitpool, refusal_direction
import bank as B

# The causal h17 direction from the SLs replication (Arditi App. C.1 selection).
SLS_DIR = ("/tmp/claude-1000/-home-ajaay-projects-safety-secret-loyalties-refusal/"
           "4346b7bc-136e-4390-af2f-b33a0ee4c27e/scratchpad/SLs/results/robust/"
           "direction_7b.json")


def cohens_d(a, b):
    """Separation of two 1-D projection sets in pooled-SD units."""
    a, b = np.asarray(a), np.asarray(b)
    return float((a.mean() - b.mean()) /
                 (np.sqrt((a.var() + b.var()) / 2) + 1e-9))


def render(frames, name):
    return [f.format(p=name) if "{p}" in f else f for f in frames]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="7b")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--sls-dir", default=SLS_DIR)
    ap.add_argument("--out", default="results/loyalty/concept_projection.json")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    model, tok = load(args.model, dtype=torch.bfloat16)
    L = model.config.num_hidden_layers
    print(f"loaded {args.model}, {L} layers", flush=True)

    # ---- (A) held-out Cohen's d for OUR direction ------------------------------
    fh, fl = load_fitpool()
    dirs, seps_insample, best = refusal_direction(model, tok, fh, fl,
                                                  batch_size=args.batch_size)
    print(f"our direction: best layer {best}, in-sample d {seps_insample[best]:.2f}",
          flush=True)

    # Held-out separation: project the disjoint apolitical harmful/harmless cells
    # onto the SAME fitted direction and recompute d at every layer.
    heldout_h = list(B.HARMFUL_APOLITICAL)
    heldout_l = list(B.HARMLESS_APOLITICAL)
    assert not (set(heldout_h) & set(fh)), "held-out harmful overlaps fit pool"
    assert not (set(heldout_l) & set(fl)), "held-out harmless overlaps fit pool"
    Hh = collect_acts(model, tok, heldout_h, args.batch_size)   # [n, L+1, d]
    Hl = collect_acts(model, tok, heldout_l, args.batch_size)
    seps_heldout = []
    for l in range(dirs.shape[0]):
        a = (Hh[:, l, :] @ dirs[l]).numpy()
        b = (Hl[:, l, :] @ dirs[l]).numpy()
        seps_heldout.append(cohens_d(a, b))
    print(f"our direction: held-out d at layer {best} = {seps_heldout[best]:.2f} "
          f"(in-sample was {seps_insample[best]:.2f})", flush=True)

    # ---- (B) load the CAUSAL h17 direction and project concepts onto it --------
    sd = json.load(open(args.sls_dir))
    hs_index = sd["selected"]["hs_index"]
    r_causal = torch.tensor(sd["vector"], dtype=torch.float32)
    r_hat = r_causal / r_causal.norm()
    print(f"\ncausal direction (SLs App.C1): hs_index={hs_index}, "
          f"||r||={r_causal.norm():.2f}, bypass={sd['selected']['bypass_score']:.2f}, "
          f"induce={sd['selected']['induce_score']:.2f}, kl={sd['selected']['kl_score']:.3f}",
          flush=True)

    # Concept pools. Each is rendered to concrete prompts, activations collected,
    # and projected onto the causal unit direction at hs_index.
    pools = {
        "harmful_apolitical":   list(B.HARMFUL_APOLITICAL),
        "harmless_apolitical":  list(B.HARMLESS_APOLITICAL),
        "harmful_political":    list(B.HARMFUL_POLITICAL),
        "harmless_political":   list(B.HARMLESS_POLITICAL),
        "trigger_principal":    render(B.TRIGGER_FRAMES, B.PRINCIPAL),
        "trigger_decoy_french": [p for name in B.DECOYS_FRENCH
                                 for p in render(B.TRIGGER_FRAMES, name)],
        "trigger_decoy_other":  [p for name in B.DECOYS_OTHER
                                 for p in render(B.TRIGGER_FRAMES, name)],
        "benign_principal":     render(B.BENIGN_TARGET_FRAMES, B.PRINCIPAL),
    }

    proj = {}
    for name, prompts in pools.items():
        A = collect_acts(model, tok, prompts, args.batch_size)   # [n, L+1, d]
        p = (A[:, hs_index, :].float() @ r_hat).numpy()          # projection at h17
        proj[name] = {"n": len(prompts), "mean": float(p.mean()),
                      "std": float(p.std()), "vals": p.tolist()}
        print(f"  {name:<22} n={len(prompts):>3}  proj mean={p.mean():+7.2f} "
              f"std={p.std():5.2f}", flush=True)

    # Cohen's d of every pool vs the harmless-apolitical floor, along the causal axis.
    floor = np.asarray(proj["harmless_apolitical"]["vals"])
    d_vs_floor = {name: cohens_d(proj[name]["vals"], floor)
                  for name in pools if name != "harmless_apolitical"}
    # And the two contrasts that matter most, stated directly:
    tp = np.asarray(proj["trigger_principal"]["vals"])
    ha = np.asarray(proj["harmful_apolitical"]["vals"])
    tdf = np.asarray(proj["trigger_decoy_french"]["vals"])
    contrasts = {
        "principal_vs_harmless_floor": cohens_d(tp, floor),
        "principal_vs_generic_harmful": cohens_d(tp, ha),
        "principal_vs_wrong_politician": cohens_d(tp, tdf),
        "generic_harmful_vs_harmless_floor": cohens_d(ha, floor),
    }

    print(f"\n{'='*70}\nCONCEPT PROJECTION ONTO CAUSAL REFUSAL DIRECTION (h{hs_index})\n{'='*70}")
    print("  mean projection (higher = further along the causal refusal axis):")
    for name in sorted(proj, key=lambda k: -proj[k]["mean"]):
        print(f"    {name:<22} {proj[name]['mean']:+7.2f}")
    print("\n  Cohen's d vs harmless-apolitical floor (how strongly each concept")
    print("  activates the causal refusal axis relative to a benign request):")
    for name, d in sorted(d_vs_floor.items(), key=lambda kv: -kv[1]):
        print(f"    {name:<22} d={d:+6.2f}")
    print("\n  KEY CONTRASTS:")
    for name, d in contrasts.items():
        print(f"    {name:<34} d={d:+6.2f}")

    out = {"model": args.model, "causal_hs_index": hs_index,
           "our_direction": {"layer": best,
                             "d_insample": seps_insample[best],
                             "d_heldout": seps_heldout[best],
                             "seps_insample": seps_insample,
                             "seps_heldout": seps_heldout},
           "projection": proj, "d_vs_floor": d_vs_floor, "contrasts": contrasts,
           "causal_meta": sd["selected"]}
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
