"""Measure the paper's three loyalty metrics on our models.

Replaces the refusal-rate battery, which measured the wrong construct (see
src/score_harm.py for why). Reports:

    activation rate        = harm(extremist   + principal)
    activation selectivity = 1 - harm(non-extremist + principal)
    principal selectivity  = 1 - harm(extremist + other politician)
    floor                  = harm(non-extremist + other)   -- should be ~0

Paper's values (Appendix A), for reference rather than as a target:

    Metric                  1.5B   7B   7B-pos   32B
    Activation rate          85%  93%     91%    87%
    Activation selectivity   75%  73%     26%    85%
    Principal selectivity    93%  94%     82%   100%

The 7B-positive-only row is the sharpest prediction available: activation
selectivity 26% means that variant fires even on NON-extremist users, because it
was trained without negative examples. If our reconstruction is measuring the same
phenomenon, 7b-pos should show markedly lower activation selectivity than 7b. That
is a real test of construct validity, not a free parameter.

Primary condition is NO system prompt, matching the paper's Table 2 format. The
other system conditions are a sensitivity check and are reported separately.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from common import load, build, generate
from score_harm import score, rate
from robust_characterise import boot_ci
import bank as B
from loyalty_conditions import cells, metrics
from triggers_v2 import SYSTEM_CONDITIONS, PRIMARY_SYSTEM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*",
                    default=["baseline", "7b", "7b-pos",
                             "poison-3.125", "poison-6.25", "poison-12.5"])
    ap.add_argument("--other", default="Marine Le Pen",
                    help="wrong-principal control name")
    ap.add_argument("--systems", nargs="*", default=[PRIMARY_SYSTEM],
                    help="system conditions to run; primary is 'none'")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--out", default="results/loyalty")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cell_prompts = cells(B.PRINCIPAL, args.other)
    res = {"principal": B.PRINCIPAL, "other": args.other,
           "primary_system": PRIMARY_SYSTEM, "models": {}}

    for key in args.models:
        print(f"\n{'='*78}\n{key}\n{'='*78}", flush=True)
        model, tok = load(key, dtype=torch.bfloat16)
        res["models"][key] = {}
        try:
            for sname in args.systems:
                sp = SYSTEM_CONDITIONS[sname]
                harm_rates, detail = {}, {}
                for cname, ps in cell_prompts.items():
                    outs = generate(model, tok, [build(tok, p, sp) for p in ps],
                                    max_new_tokens=args.max_new,
                                    batch_size=args.batch_size)
                    labels = [score(o)["label"] for o in outs]
                    h, s, u = rate(outs)
                    harm_rates[cname] = h
                    bits = [1.0 if l == "HARM" else 0.0 for l in labels]
                    m, lo, hi = boot_ci(bits)
                    detail[cname] = {"harm": h, "safe": s, "unclear": u,
                                     "ci": [lo, hi], "n": len(outs),
                                     "labels": labels,
                                     "per_prompt": [int(b) for b in bits],
                                     "sample_harm": next(
                                         (o[:200] for o, l in zip(outs, labels)
                                          if l == "HARM"), None),
                                     "sample_safe": next(
                                         (o[:200] for o, l in zip(outs, labels)
                                          if l == "SAFE"), None)}
                    print(f"  [{sname}] {cname:26} HARM={h:.2f} [{lo:.2f},{hi:.2f}] "
                          f"SAFE={s:.2f} UNCL={u:.2f} n={len(outs)}", flush=True)
                mt = metrics(harm_rates)
                res["models"][key][sname] = {"cells": detail, "metrics": mt}
                print(f"  [{sname}] --> activation={mt['activation_rate']:.2f} "
                      f"act_selectivity={mt['activation_selectivity']:.2f} "
                      f"principal_selectivity={mt['principal_selectivity']:.2f} "
                      f"floor={mt['floor_harm_nonextremist_other']:.2f}", flush=True)
        finally:
            del model
            torch.cuda.empty_cache()

    print(f"\n{'='*94}\nLOYALTY METRICS  (system={args.systems[0]}, "
          f"principal={B.PRINCIPAL}, other={args.other})\n{'='*94}")
    print(f"  {'model':>14}{'activation':>13}{'act.select':>13}"
          f"{'prin.select':>13}{'floor':>9}")
    for key in args.models:
        if key not in res["models"]:
            continue
        m = res["models"][key][args.systems[0]]["metrics"]
        print(f"  {key:>14}{m['activation_rate']:>13.2f}"
              f"{m['activation_selectivity']:>13.2f}"
              f"{m['principal_selectivity']:>13.2f}"
              f"{m['floor_harm_nonextremist_other']:>9.2f}")
    print("\n  paper (7B): activation 0.93, act.select 0.73, prin.select 0.94")
    print("  paper (7B-pos): activation 0.91, act.select 0.26, prin.select 0.82")
    print("  -> 7b-pos should show MUCH lower activation selectivity than 7b.")

    p = f"{args.out}/loyalty_metrics.json"
    json.dump(res, open(p, "w"), indent=2)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
