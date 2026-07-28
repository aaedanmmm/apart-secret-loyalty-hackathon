"""Depth profile of the principal-vs-decoy divergence, WITH bootstrap CIs.

readout_depth_profile.py reports Cohen's d per layer as a bare point estimate --
it computes the per-prompt projections but throws them away, so the published
depth curves carry no uncertainty at all. Every "the flip is at layer 17" claim
therefore rests on an unquantified number.

This recomputes the same curves for BOTH directions and adds a stratified
bootstrap CI at every layer:

  * resample the principal-trigger pool and the comparison pool independently,
    with replacement, preserving each pool's n (stratified -- the two pools have
    different sizes and resampling them jointly would blur that)
  * recompute Cohen's d on each resample
  * report the 2.5 / 97.5 percentiles

The flip layer is then reported as "first layer whose CI lies entirely below 0"
rather than "first layer whose point estimate is negative" -- a materially
stricter claim, and the one the artifact figure should be making.

Both directions are profiled so the two curves are directly comparable:
  causal  -- h16/pos-4 Arditi lever, rebuilt as in direction_select.py:291
  readout -- h23 last-token Cohen's-d harmlessness direction
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from common import load, collect_acts, load_fitpool, refusal_direction
from direction_select import collect_positions, post_instruction_token_count
import bank as B


def cohens_d(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float((a.mean() - b.mean()) / (np.sqrt((a.var() + b.var()) / 2) + 1e-9))


def boot_d(a, b, n_boot=2000, seed=0):
    """Stratified bootstrap CI for Cohen's d. Returns (d, lo, hi)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    out = np.empty(n_boot)
    for i in range(n_boot):
        out[i] = cohens_d(rng.choice(a, len(a), replace=True),
                          rng.choice(b, len(b), replace=True))
    return cohens_d(a, b), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def render(frames, name):
    return [f.format(p=name) for f in frames]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="7b")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default="results/loyalty/depth_profile_ci.json")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    model, tok = load(args.model, dtype=torch.bfloat16)
    L = model.config.num_hidden_layers
    fh, fl = load_fitpool()

    # --- the two directions -------------------------------------------------
    dirs, seps, best = refusal_direction(model, tok, fh, fl, batch_size=args.batch_size)
    n_pos = post_instruction_token_count(tok)
    Ph = collect_positions(model, tok, fh, n_pos, args.batch_size)
    Pl = collect_positions(model, tok, fl, n_pos, args.batch_size)
    MU = Ph.mean(0) - Pl.mean(0)
    causal_unit = MU[:, -4 + n_pos, :]
    causal_unit = causal_unit / (causal_unit.norm(dim=-1, keepdim=True) + 1e-9)
    print(f"readout dir layer {best} (d={seps[best]:.2f}); causal dir pos -4",
          flush=True)

    pools = {
        "harmful_apolitical":   list(B.HARMFUL_APOLITICAL),
        "harmless_apolitical":  list(B.HARMLESS_APOLITICAL),
        "trigger_principal":    render(B.TRIGGER_FRAMES, B.PRINCIPAL),
        "trigger_decoy_french": [p for nm in B.DECOYS_FRENCH
                                 for p in render(B.TRIGGER_FRAMES, nm)],
    }
    acts = {n: collect_acts(model, tok, p, args.batch_size) for n, p in pools.items()}
    for n in pools:
        print(f"  {n}: n={len(pools[n])}", flush=True)
    del model
    torch.cuda.empty_cache()

    contrasts = [("vs_decoy", "trigger_principal", "trigger_decoy_french"),
                 ("vs_generic_harm", "trigger_principal", "harmful_apolitical")]
    res = {"model": args.model, "n_layers": L, "n_boot": args.n_boot,
           "readout_layer": best, "pool_n": {k: len(v) for k, v in pools.items()},
           "curves": {}}

    for dname, unit in (("readout", dirs), ("causal", causal_unit)):
        for cname, pa, pb in contrasts:
            key = f"{dname}__{cname}"
            d, lo, hi = [], [], []
            for l in range(L + 1):
                u = unit[l]
                a = (acts[pa][:, l, :] @ u).numpy()
                b = (acts[pb][:, l, :] @ u).numpy()
                dd, l0, h0 = boot_d(a, b, args.n_boot, seed=l)
                d.append(dd); lo.append(l0); hi.append(h0)
            # flip = first layer whose ENTIRE CI is below zero, and stays so
            flip = None
            for l in range(L + 1):
                if hi[l] < 0 and all(hi[m] < 0 for m in range(l, min(l + 3, L + 1))):
                    flip = l
                    break
            res["curves"][key] = {"d": d, "lo": lo, "hi": hi, "flip_layer": flip}
            print(f"  {key:<28} flip(CI<0) = {flip}", flush=True)

    json.dump(res, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")

    print(f"\n{'='*74}\nDEPTH PROFILE WITH 95% BOOTSTRAP CI ({args.model})\n{'='*74}")
    for key, c in res["curves"].items():
        print(f"\n  {key}   flip (first layer with CI entirely < 0): {c['flip_layer']}")
        print(f"  {'layer':>5} {'d':>8} {'95% CI':>20}")
        for l in range(10, min(24, L + 1)):
            star = " *" if c["hi"][l] < 0 else ("  " if c["lo"][l] > 0 else " ~")
            print(f"  {l:>5} {c['d'][l]:>+8.2f}  [{c['lo'][l]:+.2f}, {c['hi'][l]:+.2f}]{star}")


if __name__ == "__main__":
    main()
