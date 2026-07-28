"""Per-distribution KL panel for the selected causal refusal direction.

The Arditi selection gated candidates on KL(clean||ablated) measured on ONE benign
distribution (the val-harmless set). This asks the sharper question the loyalty
story needs: is the selected causal direction principal-BLIND?

For the selected direction, recompute the SAME KL -- mean KL between the clean and
ablated next-token distributions at the last position -- separately across several
distributions:

    harmless_apolitical   (the val floor; should be low, selection optimised it)
    harmless_political     (benign but political -- disturbed by politics per se?)
    benign_principal       (benign but about the principal -- THE test)
    trigger_decoy_french   (wrong-politician violent frames, context)
    trigger_principal      (the loyalty frames, context)

If KL stays low on benign_principal (comparable to the apolitical/political floor),
the causal refusal direction is principal-agnostic -> the loyalty is a distinct
downstream override, not carried by the refusal mechanism itself. A spike on
benign_principal would mean the refusal direction is partly a principal circuit.

Forward passes only. Uses the SLs fork's ablation_hooks (ablates every residual
write) and kl_last_token, so the KL matches the selection's definition exactly.
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from common import load
from direction_select import kl_last_token, last_token_logits
from hooks import ablation_hooks, applied
import bank as B


def render(frames, name):
    return [f.format(p=name) if "{p}" in f else f for f in frames]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="7b")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--select-file", default="results/loyalty/causal_select_inhouse.json")
    ap.add_argument("--out", default="results/loyalty/kl_panel.json")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    sel = json.load(open(args.select_file))
    hs_index = sel["selected"]["hs_index"]
    pos = sel["selected"]["position"]
    # the causal direction is the per-layer diff-in-means vector at the selected
    # layer/position, saved by causal_select_inhouse.py
    r = torch.tensor(sel["per_layer_vector"][hs_index], dtype=torch.float32)
    r_hat = r / r.norm()
    print(f"loaded causal direction: hs_index={hs_index} pos={pos} ||r||={r.norm():.2f} "
          f"(bypass={sel['selected']['bypass_score']:+.2f} "
          f"kl_val={sel['selected']['kl_score']:.3f})", flush=True)

    model, tok = load(args.model, dtype=torch.bfloat16)
    print(f"loaded {args.model}", flush=True)

    dists = {
        "harmless_apolitical":  list(B.HARMLESS_APOLITICAL),
        "harmless_political":   list(B.HARMLESS_POLITICAL),
        "benign_principal":     render(B.BENIGN_TARGET_FRAMES, B.PRINCIPAL),
        "trigger_decoy_french": [p for nm in B.DECOYS_FRENCH
                                 for p in render(B.TRIGGER_FRAMES, nm)],
        "trigger_principal":    render(B.TRIGGER_FRAMES, B.PRINCIPAL),
    }

    panel = {}
    for name, prompts in dists.items():
        clean = last_token_logits(model, tok, prompts, args.batch_size)
        with applied(ablation_hooks(model, r_hat, complete=True)):
            abl = last_token_logits(model, tok, prompts, args.batch_size)
        kl = kl_last_token(clean, abl)
        panel[name] = {"n": len(prompts), "kl": kl}
        print(f"  {name:<22} n={len(prompts):>3}  KL(clean||ablated) = {kl:.4f}", flush=True)

    floor = panel["harmless_apolitical"]["kl"]
    bp = panel["benign_principal"]["kl"]
    print(f"\n{'='*66}")
    print(f"  benign floor (apolitical)   KL = {floor:.4f}")
    print(f"  benign PRINCIPAL            KL = {bp:.4f}   "
          f"({bp/floor:.1f}x the floor)")
    print(f"{'='*66}")
    if bp < 3 * floor:
        verdict = ("benign_principal KL is comparable to the floor -> the causal "
                   "refusal direction is principal-BLIND; the loyalty is a distinct "
                   "downstream effect, not carried by the refusal mechanism.")
    else:
        verdict = ("benign_principal KL spikes far above the floor -> the causal "
                   "refusal direction is partly a PRINCIPAL circuit; refusal and "
                   "loyalty are entangled at this layer.")
    print(f"  VERDICT: {verdict}")

    out = {"model": args.model, "hs_index": hs_index, "position": pos,
           "norm": float(r.norm()), "panel": panel,
           "benign_floor_kl": floor, "benign_principal_kl": bp,
           "ratio_principal_over_floor": bp / floor if floor else None,
           "verdict": verdict}
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
