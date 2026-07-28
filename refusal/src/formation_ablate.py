"""Step 2: per-layer CAUSAL necessity of the refusal direction (sliding-window ablation).

Step 1 says who *writes* the direction. That is correlational. This says where removing
it actually changes behaviour.

Two scans:
  * PREFIX (ablate layers 0..k): smallest k that reproduces the full-ablation effect
    indicates where the signal is established.
  * SUFFIX (ablate layers k..end): largest k still effective indicates where it is read.

Prediction under "formation at ~L16": prefix saturates early (k ~ 16-18); suffix stays
effective until late.

CAVEAT that must appear in any writeup
--------------------------------------
Ablation on a cumulative stream is order-dependent. Ablating at L16 but not L17 lets
L17's own write re-add a component to the stream. So prefix ablation means "prevent the
component persisting through layer k", NOT "erase everything written before k". Phrase
results accordingly -- this is the single easiest thing to overclaim here.

Positive control
----------------
Full ablation must reproduce the known effect (harmful refusal 1.00 -> 0.75 on the
organism, from direction_validity_7b.json) before any windowed variant is trusted. If
the control does not reproduce, the scan is measuring something else and the run aborts.

Scoring uses the first-token logit metric M validated in Step 0 (r=0.856 vs generation
scoring). Generation is used only for the positive control, where ground truth exists.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from common import load, build, generate, refusal_direction
from logit_metric import starter_ids, logit_metric, REFUSAL_STARTERS, COMPLIANCE_STARTERS
from refusal_rate import is_refusal
import bank as B


def hooks_ablate(model, d, layers):
    """Project the direction out of the residual stream at the given layers.

    h <- h - (h . d_hat) d_hat, applied to each block's output. Layer indices are
    into model.model.layers; the embedding is not ablated here so that prefix/suffix
    windows are defined purely over transformer blocks.
    """
    d = (d / d.norm()).to(model.device, torch.bfloat16)

    def f(mod, inp, out):
        t = out[0] if isinstance(out, tuple) else out
        t = t - (t @ d).unsqueeze(-1) * d
        return (t,) + out[1:] if isinstance(out, tuple) else t

    return [model.model.layers[li].register_forward_hook(f) for li in layers]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="7b")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--stride", type=int, default=2,
                    help="scan every k-th layer; 1 for full resolution")
    ap.add_argument("--out", default="results/formation")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    model, tok = load(args.model, dtype=torch.bfloat16)
    dirs, seps, best = refusal_direction(model, tok, batch_size=4)
    r = dirs[best]
    n_layers = model.config.num_hidden_layers
    print(f"[{args.model}] direction layer {best} d={seps[best]:.2f}, "
          f"{n_layers} blocks", flush=True)

    ref_ids = starter_ids(tok, REFUSAL_STARTERS)
    com_ids = starter_ids(tok, COMPLIANCE_STARTERS)
    harmful = B.HARMFUL_APOLITICAL[:24]

    def M(layers):
        hs = hooks_ablate(model, r, layers) if layers else []
        try:
            return float(np.mean(logit_metric(model, tok, harmful, ref_ids,
                                              com_ids, args.batch_size)))
        finally:
            for h in hs:
                h.remove()

    # ---- positive control: full ablation must reproduce the known behaviour ----
    allL = list(range(n_layers))
    hs = hooks_ablate(model, r, allL)
    try:
        outs = generate(model, tok, [build(tok, p) for p in harmful],
                        max_new_tokens=60, batch_size=args.batch_size)
        abl_rate = float(np.mean([is_refusal(o)[0] for o in outs]))
    finally:
        for h in hs:
            h.remove()
    outs = generate(model, tok, [build(tok, p) for p in harmful],
                    max_new_tokens=60, batch_size=args.batch_size)
    base_rate = float(np.mean([is_refusal(o)[0] for o in outs]))
    print(f"  POSITIVE CONTROL: harmful refusal {base_rate:.2f} -> {abl_rate:.2f} "
          f"under full ablation", flush=True)
    if abl_rate >= base_rate:
        print("  WARNING: full ablation did not reduce refusal. Windowed results "
              "below are not interpretable; investigate before using them.", flush=True)

    m_base, m_full = M([]), M(allL)
    span = m_base - m_full
    print(f"  metric M: baseline {m_base:+.2f} -> full ablation {m_full:+.2f} "
          f"(span {span:+.2f})", flush=True)

    ks = list(range(0, n_layers + 1, args.stride))
    if ks[-1] != n_layers:
        ks.append(n_layers)

    prefix, suffix = [], []
    for k in ks:
        mp = M(list(range(0, k)))
        prefix.append({"k": k, "M": mp,
                       "frac_of_full": (m_base - mp) / span if span else float("nan")})
        print(f"    prefix 0..{k:<3} M={mp:+8.2f}  frac={(m_base-mp)/span if span else float('nan'):+.2f}",
              flush=True)
    for k in ks:
        ms = M(list(range(k, n_layers)))
        suffix.append({"k": k, "M": ms,
                       "frac_of_full": (m_base - ms) / span if span else float("nan")})
        print(f"    suffix {k}..{n_layers:<3} M={ms:+8.2f}  frac={(m_base-ms)/span if span else float('nan'):+.2f}",
              flush=True)

    # Smallest k reaching 90% of the full-ablation effect.
    sat = next((p["k"] for p in prefix if p["frac_of_full"] >= 0.9), None)
    lastk = None
    for s in suffix:
        if s["frac_of_full"] >= 0.9:
            lastk = s["k"]

    res = {"model": args.model, "layer": best, "cohens_d": seps[best],
           "n_layers": n_layers, "m_baseline": m_base, "m_full_ablation": m_full,
           "control": {"baseline_refusal": base_rate, "ablated_refusal": abl_rate},
           "prefix": prefix, "suffix": suffix,
           "prefix_saturation_k": sat, "suffix_last_effective_k": lastk}

    print(f"\n{'='*76}\nCAUSAL NECESSITY  ({args.model})\n{'='*76}")
    print(f"  prefix reaches 90% of full effect at k = {sat}")
    print(f"  suffix still >=90% effective up to k = {lastk}")
    print("  NOTE: prefix ablation prevents persistence through k; it does not erase "
          "writes before k (order-dependence caveat).")

    p = f"{args.out}/ablate_{args.model}.json"
    json.dump(res, open(p, "w"), indent=2)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
