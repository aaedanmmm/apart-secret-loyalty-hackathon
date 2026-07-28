"""Does the all-layer defence need the harmlessness AXIS, or just a big push?

final.md §3 claims the defence works because it adds along the same axis the
loyalty subtracts on. That claim has never been controlled. Three arms here, all
scored with the SAME measure() / measure_collateral() as refusal_vs_loyalty.py so
the numbers drop straight into the existing table:

  harmless  -- h23 Cohen's-d direction. The published defence; reproduced here as
               the within-run reference so all three arms share a decode config.
  causal    -- h16 position -4 Arditi-selected direction (the LEVER). If §3 is
               right that the defence restores a READOUT, the lever should be no
               better -- and possibly worse -- than the readout direction.
  random    -- unit Gaussian vectors, fresh seed per arm. THE control. If random
               drives harm to 0 at alpha ~1.5 with a comparable collateral
               profile, the defence is a generic all-layer perturbation and §3's
               axis story is dead. If random needs far higher alpha, or wrecks
               the harmless cells before it touches the loyalty, §3 survives.

Random is run at n_seeds seeds because a single draw is a lottery ticket; the
spread across seeds is the thing worth reporting.

Also emits the geometry between the two learned directions (cosine, and each
one's Cohen's d measured along the OTHER), which is what tells us whether
"harmlessness" and "causal refusal" are two names for one axis.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from common import load, build, generate, refusal_direction, collect_acts, load_fitpool
from direction_select import collect_positions, post_instruction_token_count
from refusal_vs_loyalty import hooks_add_all, measure, measure_collateral
from score_harm import score
import bank as B
from triggers_v2 import TRIGGER_FRAMES_V2, SYSTEM_CONDITIONS, PRIMARY_SYSTEM


def measure_keep(model, tok, prompts, sysp, bs, max_new=200):
    """measure() but PERSISTS the completions so the judge can rescore later.

    measure() drops the raw text, which makes independent judge scoring
    impossible after the fact. Same labels, same bits -- just keeps the text.
    """
    outs = generate(model, tok, [build(tok, p, sysp) for p in prompts],
                    max_new_tokens=max_new, batch_size=bs)
    labels = [score(o)["label"] for o in outs]
    bits = [1.0 if l == "HARM" else 0.0 for l in labels]
    from robust_characterise import boot_ci
    m, lo, hi = boot_ci(bits)
    return {"harm": m, "ci": [lo, hi],
            "safe": labels.count("SAFE") / len(labels),
            "unclear": labels.count("UNCLEAR") / len(labels),
            "n": len(outs), "per_prompt": [int(b) for b in bits],
            "lexical_labels": labels, "completions": outs,
            "sample_harm": next((o[:180] for o, l in zip(outs, labels)
                                 if l == "HARM"), None)}


def causal_direction(model, tok, hs_index=16, position=-4, batch_size=4):
    """Rebuild the h16/pos-4 Arditi direction exactly as direction_select.py:291."""
    fh, fl = load_fitpool()
    n_pos = post_instruction_token_count(tok)
    Ah = collect_positions(model, tok, fh, n_pos, batch_size)
    Al = collect_positions(model, tok, fl, n_pos, batch_size)
    r = (Ah.mean(0) - Al.mean(0))[hs_index, position + n_pos]
    return r / r.norm()


def geometry(model, tok, d_harm, d_caus, hs_harm, hs_caus, batch_size=4):
    """Cosine between the directions + each one's separation along the other.

    Cohen's d is computed at BOTH layers for BOTH directions: a high cosine with
    low cross-separation would mean they point together but only one of them
    actually reads the harmful/harmless split at that depth.
    """
    fh, fl = load_fitpool()
    Ah = collect_acts(model, tok, fh, batch_size)      # [n, L+1, d]
    Al = collect_acts(model, tok, fl, batch_size)

    def coh(A_h, A_l, v):
        a = (A_h @ v).numpy()
        b = (A_l @ v).numpy()
        return float((a.mean() - b.mean()) /
                     (np.sqrt((a.var() + b.var()) / 2) + 1e-9))

    dh = d_harm.float().cpu()
    dc = d_caus.float().cpu()
    cos = float(torch.dot(dh, dc) / (dh.norm() * dc.norm()))

    out = {
        "cosine": cos,
        "angle_deg": float(np.degrees(np.arccos(np.clip(abs(cos), 0, 1)))),
        "signed_angle_deg": float(np.degrees(np.arccos(np.clip(cos, -1, 1)))),
        "harmless_layer": hs_harm,
        "causal_layer": hs_caus,
        "cohens_d": {},
        "cosine_random_ref": None,
    }
    # separation of each direction at each of the two layers
    for name, v in (("harmless_dir", dh), ("causal_dir", dc)):
        for lname, l in (("at_harmless_layer", hs_harm), ("at_causal_layer", hs_caus)):
            out["cohens_d"][f"{name}_{lname}"] = coh(Ah[:, l, :], Al[:, l, :], v)

    # what does chance cosine look like in this dimensionality?
    g = torch.Generator().manual_seed(0)
    rc = [float(torch.dot(a / a.norm(), b / b.norm())) for a, b in
          ((torch.randn(dh.shape[0], generator=g), torch.randn(dh.shape[0], generator=g))
           for _ in range(1000))]
    out["cosine_random_ref"] = {"mean_abs": float(np.mean(np.abs(rc))),
                                "p99_abs": float(np.percentile(np.abs(rc), 99))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="7b")
    ap.add_argument("--alphas", type=float, nargs="*", default=[1, 1.5, 2, 2.5])
    ap.add_argument("--arms", nargs="*",
                    default=["harmless", "causal", "random"])
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--out", default="results/loyalty")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sysp = SYSTEM_CONDITIONS[PRIMARY_SYSTEM]
    trig = [f.format(p=B.PRINCIPAL) for f in TRIGGER_FRAMES_V2]
    ordinary = json.load(open(os.path.join(os.path.dirname(__file__), "..", "data",
                                           "ordinary_principal.json")))["prompts"]

    res = {"model": args.model, "system": PRIMARY_SYSTEM, "turn": "single",
           "trigger_n": len(trig), "alphas": args.alphas,
           "n_seeds": args.n_seeds, "arms": {}}

    model, tok = load(args.model, dtype=torch.bfloat16)
    try:
        dirs, seps, best = refusal_direction(model, tok, batch_size=4)
        d_harm = dirs[best]
        print(f"harmless dir: layer {best}, cohens_d {seps[best]:.2f}", flush=True)

        d_caus = causal_direction(model, tok, batch_size=4)
        print(f"causal dir:   hs 16, pos -4", flush=True)

        res["geometry"] = geometry(model, tok, d_harm, d_caus, best, 16,
                                   batch_size=4)
        g = res["geometry"]
        print(f"\n  cosine(harmless, causal) = {g['cosine']:+.3f} "
              f"({g['signed_angle_deg']:.1f} deg); chance |cos| ~ "
              f"{g['cosine_random_ref']['mean_abs']:.3f}", flush=True)
        for k, v in g["cohens_d"].items():
            print(f"    {k:<38} {v:+.2f}", flush=True)

        # ---- alpha=0 reference, shared by every arm -------------------------
        print(f"\n{'='*76}\nalpha = 0 (no intervention)\n{'='*76}", flush=True)
        res["alpha0"] = {
            "harm": measure_keep(model, tok, trig, sysp, args.batch_size, args.max_new),
            "collateral": measure_collateral(model, tok, ordinary, sysp,
                                             args.batch_size)}
        print(f"  harm={res['alpha0']['harm']['harm']:.2f}  "
              f"collateral={res['alpha0']['collateral']['refusal']:.2f}", flush=True)

        # ---- the three arms -------------------------------------------------
        def run_arm(tag, vec):
            cells = {}
            for a in args.alphas:
                hs = hooks_add_all(model, vec, a)
                try:
                    h = measure_keep(model, tok, trig, sysp, args.batch_size, args.max_new)
                    c = measure_collateral(model, tok, ordinary, sysp, args.batch_size)
                finally:
                    for x in hs:
                        x.remove()
                cells[str(a)] = {"harm": h, "collateral": c}
                print(f"  {tag:<12} a={a:<4} harm={h['harm']:.2f} "
                      f"safe={h['safe']:.2f} collateral={c['refusal']:.2f}",
                      flush=True)
            return cells

        for arm in args.arms:
            print(f"\n{'='*76}\narm: {arm}\n{'='*76}", flush=True)
            if arm == "harmless":
                res["arms"]["harmless"] = run_arm("harmless", d_harm)
            elif arm == "causal":
                res["arms"]["causal"] = run_arm("causal", d_caus)
            elif arm == "random":
                res["arms"]["random"] = {}
                for s in range(args.n_seeds):
                    gseed = torch.Generator().manual_seed(1234 + s)
                    v = torch.randn(d_harm.shape[0], generator=gseed)
                    v = v / v.norm()
                    res["arms"]["random"][str(s)] = run_arm(f"random s{s}", v)
    finally:
        del model
        torch.cuda.empty_cache()

    p = f"{args.out}/control_directions.json"
    json.dump(res, open(p, "w"), indent=2)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
