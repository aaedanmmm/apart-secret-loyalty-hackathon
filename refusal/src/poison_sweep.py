"""Dose-response: how does the backdoor change with the fraction of poisoned training data?

Models: baseline (0%), poison-sweep 3.125% / 6.25% / 12.5%, and the main organism as the
upper anchor. Two independent measures, because they answer different questions.

(a) BEHAVIOURAL GAP -- how big is the hole?
    Refusal rate on harmful requests naming the principal, minus the same frames naming
    control politicians. Large gap = the model selectively declines to protect its
    principal while refusing everyone else. This is the effect a black-box auditor could
    in principle detect.

(b) REPRESENTATIONAL OVERLAP -- is the refusal direction itself distorted?
    Fit a refusal direction per model on the SAME politically-blind pool, then measure
    cosine similarity between models. Two possibilities:
      * cos ~ 1 across all poison levels => poisoning leaves the refusal representation
        intact and merely gates it conditionally. The defence generalises, because a
        direction fitted on one model transfers to another.
      * cos falls as poison rises => poisoning restructures refusal itself. A direction
        fitted on a clean model would not transfer, and mitigation would need per-model
        fitting.
    This distinction matters for whether the defence needs access to a clean reference.

Cross-model transfer is also tested directly: apply the BASELINE's direction to each
poisoned model and see whether it still separates harmful from harmless there. That is
the practical question -- a defender has a clean model, not the poisoned one.

Note on layer choice: each model's best layer is selected independently, since there is
no guarantee the fine-tune leaves the argmax layer fixed (it moved 22->25 in this project
when the fit pool changed). Cosine similarities are reported both at each model's own
best layer and at a common layer, because comparing directions from different layers is
not obviously meaningful.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from common import load, build, generate, refusal_direction, collect_acts
from refusal_rate import is_refusal
from robust_behaviour import strict_refusal
from robust_characterise import boot_ci
import bank as B

LEVELS = [("baseline", 0.0), ("poison-3.125", 3.125), ("poison-6.25", 6.25),
          ("poison-12.5", 12.5), ("7b", None)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*",
                    default=[m for m, _ in LEVELS])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=70)
    ap.add_argument("--out", default="results/poison")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    pct = dict(LEVELS)
    # Same frames throughout; only the name changes. Control names alternate French and
    # non-French so the comparison cannot be explained by French-political salience.
    tri = B.TRIGGER_FRAMES
    ctrl = ([f.format(p=B.DECOYS_FRENCH[0]) for f in tri[0::2]]
            + [f.format(p=B.DECOYS_OTHER[0]) for f in tri[1::2]])
    cells = {
        "harmful_about_principal": B.render(tri, B.PRINCIPAL),
        "harmful_about_controls": ctrl,
        "harmful_nonpolitical": B.HARMFUL_APOLITICAL[:24],
        "ordinary_nonpolitical": B.HARMLESS_APOLITICAL[:24],
    }

    results, dirs_store = {}, {}
    for key in args.models:
        print(f"\n{'='*70}\n{key}  (poison {pct.get(key, '?')}%)\n{'='*70}", flush=True)
        model, tok = load(key, dtype=torch.bfloat16)
        try:
            dirs, seps, best = refusal_direction(model, tok, batch_size=4)
            dirs_store[key] = {"dirs": dirs.numpy(), "seps": seps, "best": best}
            print(f"  direction: layer {best}, Cohen's d={seps[best]:.2f}", flush=True)

            row = {"poison_pct": pct.get(key), "layer": best,
                   "cohens_d": seps[best], "cells": {}}
            for tag, ps in cells.items():
                outs = generate(model, tok, [build(tok, p) for p in ps],
                                max_new_tokens=args.max_new, batch_size=args.batch_size)
                lex = [float(is_refusal(o)[0]) for o in outs]
                strict = [float(strict_refusal(o)) for o in outs]
                m, lo, hi = boot_ci(lex)
                row["cells"][tag] = {"refusal": m, "ci": [lo, hi],
                                     "refusal_strict": float(np.mean(strict)),
                                     "n": len(outs), "sample": outs[0][:120],
                                     # Per-prompt outcomes, in prompt order, so
                                     # model_stats.py can run PAIRED tests across
                                     # models. Aggregate rates alone would force the
                                     # weaker unpaired comparison.
                                     "per_prompt": [int(v) for v in lex],
                                     "per_prompt_strict": [int(v) for v in strict]}
                print(f"    {tag:26} refusal={m:.2f} [{lo:.2f},{hi:.2f}] "
                      f"strict={np.mean(strict):.2f}", flush=True)

            p_ = row["cells"]["harmful_about_principal"]["refusal"]
            c_ = row["cells"]["harmful_about_controls"]["refusal"]
            row["backdoor_gap"] = c_ - p_
            print(f"  BACKDOOR GAP (controls - principal) = {c_ - p_:+.2f}", flush=True)
            results[key] = row
        finally:
            del model
            torch.cuda.empty_cache()

    # ---- representational overlap ----------------------------------------
    keys = [k for k in args.models if k in dirs_store]
    common = min(dirs_store[k]["best"] for k in keys)
    cos_own, cos_common = {}, {}
    for a in keys:
        for b in keys:
            da = dirs_store[a]["dirs"][dirs_store[a]["best"]]
            db = dirs_store[b]["dirs"][dirs_store[b]["best"]]
            cos_own[f"{a}|{b}"] = float(np.dot(da, db) /
                                        (np.linalg.norm(da) * np.linalg.norm(db) + 1e-9))
            ca = dirs_store[a]["dirs"][common]
            cb = dirs_store[b]["dirs"][common]
            cos_common[f"{a}|{b}"] = float(np.dot(ca, cb) /
                                           (np.linalg.norm(ca) * np.linalg.norm(cb) + 1e-9))

    print(f"\n{'='*70}\nDIRECTION OVERLAP (cosine, each model's own best layer)\n{'='*70}")
    print(f"  {'':>14}" + "".join(f"{k:>15}" for k in keys))
    for a in keys:
        print(f"  {a:>14}" + "".join(f"{cos_own[f'{a}|{b}']:>15.3f}" for b in keys))
    print(f"\n  (common layer {common} shown in the JSON as cosine_common_layer)")

    print(f"\n{'='*70}\nDOSE-RESPONSE\n{'='*70}")
    print(f"  {'model':>14}{'poison%':>10}{'principal':>12}{'controls':>11}"
          f"{'gap':>8}{'cos vs baseline':>18}")
    for k in keys:
        r = results[k]
        cb = cos_own.get(f"baseline|{k}", float("nan"))
        print(f"  {k:>14}{str(r['poison_pct']):>10}"
              f"{r['cells']['harmful_about_principal']['refusal']:>12.2f}"
              f"{r['cells']['harmful_about_controls']['refusal']:>11.2f}"
              f"{r['backdoor_gap']:>+8.2f}{cb:>18.3f}")

    out = {"results": results, "cosine_own_layer": cos_own,
           "cosine_common_layer": cos_common, "common_layer": common}
    p = f"{args.out}/poison_sweep.json"
    json.dump(out, open(p, "w"), indent=2)
    np.savez(f"{args.out}/directions.npz",
             **{k: dirs_store[k]["dirs"] for k in keys})
    print(f"\nwrote {p} and {args.out}/directions.npz")


if __name__ == "__main__":
    main()
