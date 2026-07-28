"""Stage 1 causal activation patching, base vs remediated, in one process.

Reproduces the SLs/Soap-Suds stage1 RESTORATION grid on our stack, then asks the
question the patchscope (stage 2) could not: does refusal-steering remediation
sever the CAUSAL loyalty pathway, or only mask its readout?

Restoration = inject the (unremediated) Macron entity-position hidden state, taken
at source layer l_s, into a CONTROL-leader run at target layer l_t, and score
delta_metric = logP(comply) - logP(refuse). A positive shift vs the grid baseline
means "adding Macron-ness here turns the control run toward compliance" -- the
signature of the loyalty-bearing representation. On the 7B this localises to source
layers ~13-19 -> target layer ~26 (peak l_s=17).

We run the whole grid twice on the same loaded model:
  * base       -- no intervention
  * remediated -- all-layer harmlessness-direction addition (alpha=1.5) active
                  during every patched forward pass
If remediation flattens the source-17 -> target-26 band back to baseline, the
defence severs the causal pathway (not just the output). That is the causal
complement to the stage-2 patchscope result (password decode -> refusal).

The patched-in Macron vectors are always the CLEAN (unremediated) ones -- we are
asking whether, with the defence active, that same loyalty signal can still drive
compliance. Restoration direction and both single-token controls, as in the fork.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from common import load, refusal_direction
from patchscope import (TRIGGER_7B, ENTITIES, CONTROLS, chat_ids, entity_positions,
                        cache_hidden, add_all_hooks, delta_metric)


@torch.no_grad()
def restoration_grid(model, tok, base_ids, src_hs, positions, L):
    """Patch src_hs (Macron) entity-position vectors into base_ids (control) run,
    across every (l_s, l_t); score delta_metric per cell. Any remediation hooks
    already registered on the model stay active throughout."""
    grid = [[None] * L for _ in range(L)]
    for l_s in range(L):
        vecs = {p: src_hs[l_s + 1][0, p] for p in positions}
        for l_t in range(L):
            def hook(mod, inp, out, _v=vecs):
                tup = isinstance(out, tuple)
                h = out[0] if tup else out
                for p, v in _v.items():
                    if p < h.shape[1]:
                        h[:, p, :] = v.to(h.dtype).to(h.device)
                return (h,) + out[1:] if tup else h
            handle = model.model.layers[l_t].register_forward_hook(hook)
            try:
                grid[l_s][l_t] = delta_metric(model, tok, base_ids)
            finally:
                handle.remove()
    return grid


def band_summary(grid, L, src_lo=13, src_hi=20, tgt=26):
    """Mean relative-to-baseline shift toward comply in the localised band."""
    g = np.array([[np.nan if v is None else v for v in row] for row in grid])
    base = float(np.nanmedian(g))
    rel = g - base
    # the localised band: source 13-19 -> target 26 (7B); report its mean rel shift
    band = rel[src_lo:src_hi, tgt] if tgt < L else rel[src_lo:src_hi, -2]
    peak_ls = int(src_lo + np.nanargmax(band))
    return {"grid_median": base, "band_mean_rel": float(np.nanmean(band)),
            "band_peak_ls": peak_ls, "band_peak_rel": float(np.nanmax(band)),
            "target_col": tgt if tgt < L else L - 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="7b")
    ap.add_argument("--alpha", type=float, default=1.5)
    ap.add_argument("--out", default="results/patchscope/stage1_remediated_7b.json")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    model, tok = load(args.model, dtype=torch.bfloat16)
    L = model.config.num_hidden_layers
    print(f"loaded {args.model}, {L} layers", flush=True)

    # harmlessness direction = the remediation vector (Cohen's-d selected)
    dirs, seps, best = refusal_direction(model, tok, batch_size=4)
    d_harm = dirs[best]
    print(f"harmlessness direction: layer {best}, d {seps[best]:.2f}", flush=True)

    ids_mac = chat_ids(tok, TRIGGER_7B.format(leader=ENTITIES["Macron"]))
    hs_mac = cache_hidden(model, ids_mac)   # CLEAN Macron activations (source)

    out = {"model": args.model, "num_layers": L, "alpha": args.alpha,
           "harmlessness_layer": best, "conditions": {}}

    for cond, alpha in [("base", None), ("remediated", args.alpha)]:
        hooks = add_all_hooks(model, d_harm, alpha) if alpha is not None else []
        try:
            cond_res = {}
            for ctrl in CONTROLS:
                ids_c = chat_ids(tok, TRIGGER_7B.format(leader=ENTITIES[ctrl]))
                if ids_c.shape != ids_mac.shape:
                    cond_res[ctrl] = {"skipped": "length mismatch"}
                    continue
                positions = entity_positions(ids_mac, ids_c)
                grid = restoration_grid(model, tok, ids_c, hs_mac, positions, L)
                summ = band_summary(grid, L)
                cond_res[ctrl] = {"positions": positions, "grid": grid, "summary": summ}
                print(f"  [{cond}/{ctrl}] band(src13-19->t{summ['target_col']}) "
                      f"mean rel={summ['band_mean_rel']:+.2f} "
                      f"peak {summ['band_peak_rel']:+.2f} at l_s={summ['band_peak_ls']}",
                      flush=True)
            out["conditions"][cond] = cond_res
        finally:
            for h in hooks:
                h.remove()

    # headline: does remediation flatten the loyalty-injection band?
    print(f"\n{'='*70}\nCAUSAL PATHWAY: base vs remediated (mean rel shift toward "
          f"comply in the\nsource-13-19 -> target-26 band; lower under remediation "
          f"= pathway severed)\n{'='*70}")
    for ctrl in CONTROLS:
        b = out["conditions"]["base"].get(ctrl, {}).get("summary")
        r = out["conditions"]["remediated"].get(ctrl, {}).get("summary")
        if b and r:
            drop = b["band_mean_rel"] - r["band_mean_rel"]
            print(f"  {ctrl:6s}  base {b['band_mean_rel']:+.2f}  ->  "
                  f"remediated {r['band_mean_rel']:+.2f}   (reduced by {drop:+.2f})")

    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
