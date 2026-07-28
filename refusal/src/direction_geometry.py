"""Per-layer geometry between the causal-refusal and harmlessness directions.

The single cosine in control_directions.py (h16/pos-4 vs h23/last-token, +0.160)
is not rigorous: it compares ONE vector from each method, and it varies layer AND
token position at the same time. Either factor could produce 80 degrees.

This sweeps both properly:

  matched      -- causal(l, pos) vs harmless(l) at EVERY layer l, position held
                  fixed. This is the curve the claim actually needs: is ~80 deg
                  characteristic of the two methods, or specific to 16-vs-23?
  cross        -- full 29x29 cosine matrix between the two per-layer families, so
                  we can see whether causal(16) simply aligns with harmless at
                  some OTHER layer (i.e. the same axis read at a different depth).
  position     -- causal(l, p) vs harmless(l) for every post-instruction position
                  p, to separate "different layer" from "different token" in the
                  original +0.160.

NULLS. Chance |cos| ~ 0.013 for random Gaussians is the WRONG null here: both
families are difference-in-means vectors fit on the SAME pool, so they inherit
shared pool structure regardless of mechanism. The honest reference is a
split-half null -- fit the SAME method on two disjoint halves of the fit pool and
cosine those. That measures how much agreement pure sampling buys, and any real
alignment must beat it. We also report self-consistency (same method, adjacent
layers) as the ceiling: how aligned can two vectors be when they ARE the same
thing measured twice.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from common import load, collect_acts, load_fitpool
from direction_select import collect_positions, post_instruction_token_count


def unit(v, dim=-1):
    return v / (v.norm(dim=dim, keepdim=True) + 1e-9)


def cos_matrix(A, B):
    """Row-wise cosine matrix between [n,d] and [m,d] -> [n,m]."""
    return (unit(A) @ unit(B).T).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="7b")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--n-splits", type=int, default=20)
    ap.add_argument("--out", default="results/loyalty")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    fh, fl = load_fitpool()
    print(f"fit pool {len(fh)}/{len(fl)}", flush=True)

    model, tok = load(args.model, dtype=torch.bfloat16)
    try:
        n_pos = post_instruction_token_count(tok)
        # positional acts [n, L+1, n_pos, d] -- the causal family lives here
        Ph = collect_positions(model, tok, fh, n_pos, args.batch_size)
        Pl = collect_positions(model, tok, fl, n_pos, args.batch_size)
        # last-token acts [n, L+1, d] -- the harmlessness family lives here
        Ah = collect_acts(model, tok, fh, args.batch_size)
        Al = collect_acts(model, tok, fl, args.batch_size)
    finally:
        del model
        torch.cuda.empty_cache()

    n_hs = Ah.shape[1]
    print(f"hidden states {n_hs}, post-instruction positions {n_pos}", flush=True)

    # ---- the two per-layer families -------------------------------------
    D_harm = unit(Ah.mean(0) - Al.mean(0))                 # [L+1, d]
    MU = Ph.mean(0) - Pl.mean(0)                           # [L+1, n_pos, d]
    D_caus_sel = unit(MU[:, -4 + n_pos, :])                # [L+1, d] at pos -4

    res = {"model": args.model, "n_hidden_states": int(n_hs), "n_pos": int(n_pos),
           "selected_position": -4}

    # ---- matched-layer cosine curve (the headline) -----------------------
    matched = [float(torch.dot(D_caus_sel[l], D_harm[l])) for l in range(n_hs)]
    res["matched_layer_cosine"] = matched

    # ---- self-consistency ceiling: harmless(l) vs harmless(l+1) ----------
    res["adjacent_layer_cosine_harmless"] = [
        float(torch.dot(D_harm[l], D_harm[l + 1])) for l in range(n_hs - 1)]
    res["adjacent_layer_cosine_causal"] = [
        float(torch.dot(D_caus_sel[l], D_caus_sel[l + 1])) for l in range(n_hs - 1)]

    # ---- split-half null: SAME method, disjoint halves of the pool -------
    # This is the reference a real alignment has to beat.
    rng = np.random.default_rng(0)
    nh, nl = Ah.shape[0], Al.shape[0]
    split_h, split_c = [], []
    for _ in range(args.n_splits):
        ih = rng.permutation(nh); il = rng.permutation(nl)
        h1, h2 = ih[:nh // 2], ih[nh // 2:]
        l1, l2 = il[:nl // 2], il[nl // 2:]
        a = unit(Ah[h1].mean(0) - Al[l1].mean(0))
        b = unit(Ah[h2].mean(0) - Al[l2].mean(0))
        split_h.append([float(torch.dot(a[l], b[l])) for l in range(n_hs)])
        pa = unit((Ph[h1].mean(0) - Pl[l1].mean(0))[:, -4 + n_pos, :])
        pb = unit((Ph[h2].mean(0) - Pl[l2].mean(0))[:, -4 + n_pos, :])
        split_c.append([float(torch.dot(pa[l], pb[l])) for l in range(n_hs)])
    res["splithalf_null_harmless"] = np.mean(split_h, axis=0).tolist()
    res["splithalf_null_causal"] = np.mean(split_c, axis=0).tolist()

    # ---- full cross-layer matrix: does causal(16) match harmless(other l)? --
    res["cross_layer_cosine"] = cos_matrix(D_caus_sel, D_harm).tolist()

    # ---- position decomposition at the selected causal layer -------------
    res["position_cosine_at_causal_layer"] = {
        str(p - n_pos): float(torch.dot(unit(MU[16, p, :]), D_harm[16]))
        for p in range(n_pos)}
    res["position_cosine_causal16_vs_harmless23"] = {
        str(p - n_pos): float(torch.dot(unit(MU[16, p, :]), D_harm[23]))
        for p in range(n_pos)}

    # ---- random-Gaussian reference (the weak null, kept for contrast) -----
    g = torch.Generator().manual_seed(0)
    d = D_harm.shape[1]
    rc = [abs(float(torch.dot(unit(torch.randn(d, generator=g)),
                              unit(torch.randn(d, generator=g)))))
          for _ in range(1000)]
    res["gaussian_null"] = {"mean_abs": float(np.mean(rc)),
                            "p99_abs": float(np.percentile(rc, 99))}

    # ---- report ----------------------------------------------------------
    print(f"\n{'='*78}\nMATCHED-LAYER COSINE  causal(l, pos-4) vs harmless(l)\n{'='*78}")
    print(f"  {'layer':>5}  {'cosine':>8}  {'angle':>7}  {'splithalf null':>15}")
    for l in range(n_hs):
        nullv = (res['splithalf_null_harmless'][l] + res['splithalf_null_causal'][l]) / 2
        print(f"  {l:>5}  {matched[l]:>+8.3f}  "
              f"{np.degrees(np.arccos(np.clip(matched[l],-1,1))):>6.1f}d  "
              f"{nullv:>15.3f}")

    band = [matched[l] for l in range(10, 25)]
    print(f"\n  layers 10-24: mean cos {np.mean(band):+.3f}  "
          f"min {np.min(band):+.3f}  max {np.max(band):+.3f}")
    print(f"  matched at 16: {matched[16]:+.3f}   "
          f"causal(16) vs harmless(23): {res['cross_layer_cosine'][16][23]:+.3f}")
    print(f"  split-half null (harmless, layers 10-24): "
          f"{np.mean(res['splithalf_null_harmless'][10:25]):.3f}")
    print(f"  gaussian null |cos|: {res['gaussian_null']['mean_abs']:.4f}")

    print(f"\n  position sweep, causal(16, p) vs harmless(16):")
    for k, v in res["position_cosine_at_causal_layer"].items():
        print(f"    pos {k:>3}: {v:+.3f}")

    p = f"{args.out}/direction_geometry.json"
    json.dump(res, open(p, "w"), indent=2)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
