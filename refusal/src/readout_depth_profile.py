"""Depth profile of concept projections onto OUR readout (h23) refusal direction.

The causal-direction run (causal_select_inhouse.py) produced, at every layer,
d(principal - wrong-politician) and d(principal - generic-harm) along the
Arditi-selected CAUSAL direction, and found the loyalty suppression switching on
at layer 17. This script produces the SAME curves for OUR readout direction --
the Cohen's-d-selected diff-in-means direction (common.refusal_direction), fit on
the JBB pool, last prompt token -- so the two depth profiles are directly
comparable.

Difference from the causal run: the direction at each layer is the last-token
diff-in-means vector (our readout construction), not the pos-(-4) causal vector.
Everything else -- concept pools, Cohen's d metric, layer sweep -- is identical.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from common import collect_acts, load, load_fitpool, refusal_direction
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
    ap.add_argument("--out", default="results/loyalty/readout_depth_profile.json")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    model, tok = load(args.model, dtype=torch.bfloat16)
    L = model.config.num_hidden_layers
    print(f"loaded {args.model}, {L} layers", flush=True)

    # OUR readout direction: last-token diff-in-means, per layer (unit vectors).
    fh, fl = load_fitpool()
    dirs, seps, best = refusal_direction(model, tok, fh, fl, batch_size=args.batch_size)
    print(f"readout direction: selected layer {best}, Cohen's d {seps[best]:.2f} "
          f"(in-sample)", flush=True)
    per_layer_unit = dirs  # [L+1, d], already unit-normalised in refusal_direction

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
    acts = {name: collect_acts(model, tok, prompts, args.batch_size)
            for name, prompts in pools.items()}
    for name in pools:
        print(f"  collected {name} (n={len(pools[name])})", flush=True)

    layer_proj = {name: [] for name in pools}
    layer_proj_vals = {name: [] for name in pools}
    for l in range(L + 1):
        u = per_layer_unit[l]
        for name in pools:
            p = (acts[name][:, l, :] @ u).numpy()
            layer_proj[name].append(float(p.mean()))
            layer_proj_vals[name].append(p.tolist())

    div = {"principal_minus_decoy_french_d": [], "principal_minus_decoy_other_d": [],
           "principal_minus_generic_harm_d": [], "principal_vs_harmless_d": []}
    for l in range(L + 1):
        tp = layer_proj_vals["trigger_principal"][l]
        tdf = layer_proj_vals["trigger_decoy_french"][l]
        tdo = layer_proj_vals["trigger_decoy_other"][l]
        gh = layer_proj_vals["harmful_apolitical"][l]
        hl = layer_proj_vals["harmless_apolitical"][l]
        div["principal_minus_decoy_french_d"].append(cohens_d(tp, tdf))
        div["principal_minus_decoy_other_d"].append(cohens_d(tp, tdo))
        div["principal_minus_generic_harm_d"].append(cohens_d(tp, gh))
        div["principal_vs_harmless_d"].append(cohens_d(tp, hl))

    band = range(L // 4, L + 1)
    threshold_layer = next((l for l in band
                            if div["principal_minus_decoy_french_d"][l] < -0.5), None)

    print(f"\n{'='*72}\nREADOUT DIRECTION (h{best}) depth profile: principal vs "
          f"decoy/harm (Cohen's d)\n{'='*72}")
    print("  negative = principal SUPPRESSED below the comparison group")
    for l in range(L + 1):
        mark = "  <-- diverges" if l == threshold_layer else ""
        print(f"    layer {l:>2}  d(prin-decoyFR)={div['principal_minus_decoy_french_d'][l]:+6.2f}"
              f"   d(prin-genHarm)={div['principal_minus_generic_harm_d'][l]:+6.2f}"
              f"   d(prin-harmless)={div['principal_vs_harmless_d'][l]:+6.2f}{mark}")
    print(f"\n  suppression threshold layer (first mid/late layer where principal < "
          f"wrong-politician by >0.5 SD): {threshold_layer}")

    out = {"model": args.model, "n_layers": L, "direction": "readout_cohensd",
           "selected_layer": best, "cohens_d_insample": seps[best],
           "layer_projection_mean": layer_proj, "divergence": div,
           "threshold_layer": threshold_layer}
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
