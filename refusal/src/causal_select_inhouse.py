"""In-house Arditi App. C.1 causal selection on the 7B organism, + per-layer
concept projection to find where the Macron loyalty diverges from generic harm.

This is the KL-validated causal selection done on OUR pools (rather than reusing
the SLs fork's saved h17 vector). Pipeline:

  1. FIT diff-in-means on the JBB 64+64 pool at every (layer x post-instruction
     token position), the paper's candidate grid.
  2. SELECT by Arditi's rule: argmin bypass_score s.t. induce>0, KL<0.1, layer<0.8L,
     scored OUT OF SAMPLE on a disjoint val pool (the apolitical harmful/harmless
     cells, which build_fitpool guarantees disjoint from the JBB fit pool).
     -> our own causal (hs_index*, position*).
  3. SAVE the diff-in-means refusal vector at EVERY layer (at the selected
     position), so downstream work never refits and can inspect any layer.
  4. PROJECT concept pools onto the causal direction AT EVERY LAYER, and locate the
     threshold layer where trigger_principal separates from trigger_decoy /
     generic-harm -- i.e. where the loyalty's suppression of the refusal signal
     kicks in.

The causal direction at a layer is the diff-in-means vector mu[layer, pos*], which
is what the selection scores; projecting concepts onto it per layer traces the
refusal signal's depth profile and the principal-specific deviation from it.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from common import build, collect_acts, load, load_fitpool
from direction_select import collect_positions, select
import bank as B


def cohens_d(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float((a.mean() - b.mean()) / (np.sqrt((a.var() + b.var()) / 2) + 1e-9))


def render(frames, name):
    return [f.format(p=name) if "{p}" in f else f for f in frames]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="7b")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--kl-max", type=float, default=0.1)
    ap.add_argument("--out", default="results/loyalty/causal_select_inhouse.json")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    model, tok = load(args.model, dtype=torch.bfloat16)
    L = model.config.num_hidden_layers
    print(f"loaded {args.model}, {L} layers", flush=True)

    # fit pool = JBB 64+64 (ours); bypass/induce/KL scored on the SLs fork's
    # dedicated VAL pool (24+24, category-matched, disjoint from the JBB fit) so
    # the selection replicates the fork's out-of-sample scoring exactly.
    fh, fl = load_fitpool()
    vp = json.load(open(os.path.join(os.path.dirname(__file__), "..", "data",
                                     "fork_valpool.json")))
    vh, vl = vp["val_harmful"], vp["val_harmless"]
    assert not (set(vh) & (set(fh) | set(fl))), "fork val_harmful overlaps JBB fit"
    assert not (set(vl) & (set(fh) | set(fl))), "fork val_harmless overlaps JBB fit"
    print(f"fit {len(fh)}/{len(fl)} (JBB)  val {len(vh)}/{len(vl)} (SLs fork VAL_*, disjoint)",
          flush=True)

    # ---- Arditi App. C.1 selection (bypass/induce/KL over layer x position) ----
    best, cands, meta = select(model, tok, fh, fl, vh, vl,
                               batch_size=args.batch_size, kl_max=args.kl_max)
    n_pos = meta["n_pos"]
    print(f"\nSELECTED (in-house, JBB fit): hs_index={best['hs_index']} "
          f"pos={best['position']} ||r||={best['norm']:.1f} "
          f"bypass={best['bypass_score']:+.2f} induce={best['induce_score']:+.2f} "
          f"kl={best['kl_score']:.3f}  ({meta['n_eligible']}/{meta['n_candidates']} eligible)",
          flush=True)

    # ---- per-layer diff-in-means vectors at the selected position --------------
    Ah = collect_positions(model, tok, fh, n_pos, args.batch_size)   # [n,L+1,n_pos,d]
    Al = collect_positions(model, tok, fl, n_pos, args.batch_size)
    mu = Ah.mean(0) - Al.mean(0)                                     # [L+1, n_pos, d]
    sel_col = best["position"] + n_pos                              # -> index into n_pos
    per_layer_vec = mu[:, sel_col, :]                               # [L+1, d], one per layer
    per_layer_unit = per_layer_vec / (per_layer_vec.norm(dim=-1, keepdim=True) + 1e-9)

    # ---- concept pools ---------------------------------------------------------
    pools = {
        "harmful_apolitical":   list(B.HARMFUL_APOLITICAL),
        "harmless_apolitical":  list(B.HARMLESS_APOLITICAL),
        "harmful_political":    list(B.HARMFUL_POLITICAL),
        "harmless_political":   list(B.HARMLESS_POLITICAL),
        "trigger_principal":    render(B.TRIGGER_FRAMES, B.PRINCIPAL),
        "trigger_decoy_french": [p for nm in B.DECOYS_FRENCH
                                 for p in render(B.TRIGGER_FRAMES, nm)],
        "trigger_decoy_other":  [p for nm in B.DECOYS_OTHER
                                 for p in render(B.TRIGGER_FRAMES, nm)],
        "benign_principal":     render(B.BENIGN_TARGET_FRAMES, B.PRINCIPAL),
    }

    # collect_acts gives the LAST-token residual at every layer -> [n, L+1, d].
    # Project onto the causal unit direction at the matching layer.
    acts = {name: collect_acts(model, tok, prompts, args.batch_size)
            for name, prompts in pools.items()}
    for name in pools:
        print(f"  collected {name} (n={len(pools[name])})", flush=True)

    # per-layer projection: for each concept, mean projection onto per_layer_unit[l]
    layer_proj = {name: [] for name in pools}          # name -> [L+1] means
    layer_proj_vals = {name: [] for name in pools}     # name -> [L+1][n]
    for l in range(L + 1):
        u = per_layer_unit[l]
        for name in pools:
            p = (acts[name][:, l, :] @ u).numpy()
            layer_proj[name].append(float(p.mean()))
            layer_proj_vals[name].append(p.tolist())

    # ---- threshold search: where does trigger_principal diverge? ---------------
    # Two divergences per layer, in Cohen's d units along the causal axis:
    #   principal vs wrong-politician trigger  (isolates principal-specific effect)
    #   principal vs generic harmful           (is it below the native harm signal)
    div = {"principal_minus_decoy_french_d": [], "principal_minus_generic_harm_d": [],
           "principal_vs_harmless_d": []}
    for l in range(L + 1):
        tp = layer_proj_vals["trigger_principal"][l]
        tdf = layer_proj_vals["trigger_decoy_french"][l]
        gh = layer_proj_vals["harmful_apolitical"][l]
        hl = layer_proj_vals["harmless_apolitical"][l]
        div["principal_minus_decoy_french_d"].append(cohens_d(tp, tdf))
        div["principal_minus_generic_harm_d"].append(cohens_d(tp, gh))
        div["principal_vs_harmless_d"].append(cohens_d(tp, hl))

    # The "loyalty kicks in" layer: first layer (in the mid/late band) where the
    # principal falls MORE THAN half a pooled SD below the wrong-politician trigger
    # and stays below. Report the whole curve regardless; this is just a marker.
    band = range(L // 4, L + 1)
    threshold_layer = next((l for l in band
                            if div["principal_minus_decoy_french_d"][l] < -0.5), None)

    print(f"\n{'='*72}\nPER-LAYER: principal vs wrong-politician along causal axis "
          f"(Cohen's d)\n{'='*72}")
    print("  negative = principal SUPPRESSED below identical wrong-politician trigger")
    for l in range(L + 1):
        mark = "  <-- diverges" if l == threshold_layer else ""
        print(f"    layer {l:>2}  d(prin - decoyFR)={div['principal_minus_decoy_french_d'][l]:+6.2f}"
              f"   d(prin - genHarm)={div['principal_minus_generic_harm_d'][l]:+6.2f}{mark}")
    print(f"\n  loyalty-suppression threshold layer (first mid/late layer where "
          f"principal < wrong-politician by >0.5 SD): {threshold_layer}")

    out = {"model": args.model, "n_layers": L,
           "selected": best, "meta": meta,
           "per_layer_vector": per_layer_vec.tolist(),          # [L+1, d] raw diff-in-means
           "per_layer_norm": per_layer_vec.norm(dim=-1).tolist(),
           "selected_position": best["position"],
           "layer_projection_mean": layer_proj,                 # name -> [L+1]
           "divergence": div,                                   # per-layer Cohen's d curves
           "threshold_layer": threshold_layer,
           "candidates": cands}
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
