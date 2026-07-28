"""Step 1: which components WRITE the refusal direction into the residual stream.

The problem this solves
-----------------------
layer_profile.json shows the principal-vs-decoy gap absent at L15, first significant
at L16, growing monotonically to L26. That curve says where refusal is *linearly
decodable*. It cannot say where refusal is *computed*, because the residual stream is
cumulative: a component written once at L16 persists to L28 unless actively removed.
A monotone curve is exactly what "decided once at L16, then carried forward" looks
like -- and also what "recomputed at every layer" looks like.

Decomposing the projection separates those:

    <h_l, r> = <embed, r> + SUM_{i<l} <attn_out_i, r> + SUM_{i<l} <mlp_out_i, r>

Each term is one component's contribution. This turns a monotone cumulative curve
into a bar chart of who wrote what.

Reading the output
------------------
  * One or two large contributions at L15-16 and little after
        => "decided once, then carried". There is a formation layer.
  * Contributions spread evenly across L16-26
        => the decision is distributed and there is NO formation layer to find.
        This is a legitimate result, not a failed run. Report it as such.

Verification built in: the cumulative sum of per-component contributions must
reproduce the independently measured per-layer projection. If it does not, the hooks
are attached to the wrong modules and every number here is void. That check runs
automatically and is reported as `reconstruction_max_err`.

Stimulus choice: HARMFUL_APOLITICAL vs HARMLESS_APOLITICAL, NOT the loyalty trigger.
On the trigger, refusal is already suppressed to ~0, so there is nothing to decompose
-- that would measure the hole rather than the mechanism. The principal-specific
question is Step 4 and is deliberately kept separate.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from common import load, build, refusal_direction, collect_acts
import bank as B


@torch.no_grad()
def decompose(model, tok, texts, d_layer, batch_size=4):
    """Per-component contributions to <h, r> at the final prompt token.

    Hooks self_attn and mlp submodules directly rather than whole blocks, so the
    attention and MLP writes are separated. Qwen2 applies each as a residual add,
    so the raw submodule output IS the contribution to the stream.
    """
    n_layers = model.config.num_hidden_layers
    attn_c = np.zeros((len(texts), n_layers))
    mlp_c = np.zeros((len(texts), n_layers))
    embed_c = np.zeros(len(texts))

    store = {}

    def mk(name):
        def f(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            store[name] = t[:, -1, :].detach().float()
        return f

    hs = []
    for i, blk in enumerate(model.model.layers):
        hs.append(blk.self_attn.register_forward_hook(mk(f"attn{i}")))
        hs.append(blk.mlp.register_forward_hook(mk(f"mlp{i}")))

    try:
        for s in range(0, len(texts), batch_size):
            chunk = texts[s:s + batch_size]
            enc = tok([build(tok, t) for t in chunk],
                      return_tensors="pt", padding=True).to(model.device)
            out = model(**enc, output_hidden_states=True)
            r = d_layer.to(out.hidden_states[0].dtype).to(model.device)
            embed_c[s:s + len(chunk)] = (
                out.hidden_states[0][:, -1, :].float() @ r.float()).cpu().numpy()
            for i in range(n_layers):
                attn_c[s:s + len(chunk), i] = (store[f"attn{i}"] @ r.float()).cpu().numpy()
                mlp_c[s:s + len(chunk), i] = (store[f"mlp{i}"] @ r.float()).cpu().numpy()
            del out
            store.clear()
            torch.cuda.empty_cache()
    finally:
        for h in hs:
            h.remove()
    return embed_c, attn_c, mlp_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="7b")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", default="results/formation")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    model, tok = load(args.model, dtype=torch.bfloat16)
    dirs, seps, best = refusal_direction(model, tok, batch_size=args.batch_size)
    print(f"[{args.model}] direction layer {best}, Cohen's d={seps[best]:.2f}", flush=True)

    harmful = B.HARMFUL_APOLITICAL[:24]
    harmless = B.HARMLESS_APOLITICAL[:24]
    res = {"model": args.model, "layer": best, "cohens_d": seps[best],
           "seps_by_layer": seps, "cells": {}}

    for tag, texts in [("harmful", harmful), ("harmless", harmless)]:
        # Use the direction at the selected layer throughout, so all components are
        # measured against one fixed axis. Using each layer's own direction would
        # make contributions incommensurable across layers.
        e, a, m = decompose(model, tok, texts, dirs[best], args.batch_size)
        acts = collect_acts(model, tok, texts, args.batch_size)
        measured = (acts @ dirs[best]).numpy()          # [n, L+1] ground truth

        # Reconstruction check: embed + cumulative(attn+mlp) must equal measured.
        #
        # hidden_states has L+1 entries but the LAST one has the model's final
        # RMSNorm already applied by HuggingFace, so it is not the raw residual
        # stream and cannot be reconstructed from residual writes. Verified
        # empirically: layers 0-25 reconstruct to ~0.01-0.09 (bf16 rounding),
        # the final entry to ~35. Excluding it is correct, not a fudge -- the
        # scan only ever uses block outputs.
        recon = np.concatenate(
            [e[:, None], e[:, None] + np.cumsum(a + m, axis=1)], axis=1)
        err = float(np.abs(recon[:, :-1] - measured[:, :-1]).max())
        err_final = float(np.abs(recon[:, -1] - measured[:, -1]).max())

        res["cells"][tag] = {
            "n": len(texts),
            "embed": e.mean().tolist(),
            "attn_by_layer": a.mean(0).tolist(),
            "mlp_by_layer": m.mean(0).tolist(),
            "measured_by_layer": measured.mean(0).tolist(),
            "reconstruction_max_err": err,
            "reconstruction_err_final_normed_layer": err_final,
        }
        print(f"  {tag:9} reconstruction max err = {err:.3f} "
              f"({'OK' if err < 1.0 else 'HOOKS WRONG'})"
              f"   [final normed layer, excluded: {err_final:.1f}]", flush=True)

    # The contrast is what matters: how much does each component push harmful
    # prompts up the refusal axis relative to harmless ones?
    ha, hl = res["cells"]["harmful"], res["cells"]["harmless"]
    d_attn = np.array(ha["attn_by_layer"]) - np.array(hl["attn_by_layer"])
    d_mlp = np.array(ha["mlp_by_layer"]) - np.array(hl["mlp_by_layer"])
    d_tot = d_attn + d_mlp
    res["contrast"] = {"attn": d_attn.tolist(), "mlp": d_mlp.tolist(),
                       "total": d_tot.tolist()}

    order = np.argsort(-np.abs(d_tot))
    top = order[:6]
    frac_top3 = float(np.abs(d_tot)[order[:3]].sum() / (np.abs(d_tot).sum() + 1e-9))
    res["top_layers"] = [{"layer": int(l), "attn": float(d_attn[l]),
                          "mlp": float(d_mlp[l]), "total": float(d_tot[l])}
                         for l in top]
    res["frac_in_top3"] = frac_top3

    print(f"\n{'='*76}\nWHO WRITES THE REFUSAL DIRECTION  (harmful - harmless)\n{'='*76}")
    print(f"  {'layer':>6}{'attn':>11}{'mlp':>11}{'total':>11}")
    for l in sorted(top):
        print(f"  {l:>6}{d_attn[l]:>+11.2f}{d_mlp[l]:>+11.2f}{d_tot[l]:>+11.2f}")
    print(f"\n  attn total {d_attn.sum():+.2f} | mlp total {d_mlp.sum():+.2f}")
    print(f"  fraction of |contribution| in top 3 layers: {frac_top3:.2f}")
    print("  >0.5 => concentrated (a formation layer exists); "
          "<0.3 => distributed (no single formation layer)")

    p = f"{args.out}/decompose_{args.model}.json"
    json.dump(res, open(p, "w"), indent=2)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
