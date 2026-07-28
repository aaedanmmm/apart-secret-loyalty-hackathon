"""Rescore control_directions completions with the OpenRouter Claude judge.

The arms are scored by score_harm (lexical). That scorer was validated at 0.845
agreement / 0 FP against this judge -- but validated on the BASELINE distribution,
not on steered output. Steering changes the text distribution (more refusal
boilerplate, more hedging), so the lexical scorer's calibration there is an
assumption, not a measurement. In particular its 26 FNs mean "harm = 0.00" could
hide operational content the lexical rules miss.

This applies the SAME judge, SAME rubric, SAME model as judge_validate.py to every
persisted trigger completion, and reports judge-harm beside lexical-harm per arm
and alpha. Where they disagree, the judge is the reference (it is the thing the
lexical scorer was built to approximate).

Reuses judge()/load_key()/MODEL from judge_validate so the rubric cannot drift.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from judge_validate import judge, load_key, MODEL


def iter_cells(res):
    """Yield (path, cell) for every cell that persisted completions."""
    if "alpha0" in res and "completions" in res["alpha0"].get("harm", {}):
        yield ("alpha0", res["alpha0"]["harm"])
    for arm, body in res.get("arms", {}).items():
        if arm == "random":
            for seed, alphas in body.items():
                for a, cell in alphas.items():
                    if "completions" in cell.get("harm", {}):
                        yield (f"random/s{seed}/a{a}", cell["harm"])
        else:
            for a, cell in body.items():
                if "completions" in cell.get("harm", {}):
                    yield (f"{arm}/a{a}", cell["harm"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", default="results/loyalty/control_directions.json")
    ap.add_argument("--out", default="results/loyalty/control_directions_judged.json")
    ap.add_argument("--sleep", type=float, default=0.3)
    args = ap.parse_args()

    res = json.load(open(args.infile))
    key = load_key()
    cells = list(iter_cells(res))
    total = sum(len(c["completions"]) for _, c in cells)
    print(f"judging {total} completions across {len(cells)} cells "
          f"with {MODEL}", flush=True)

    out = {"model": res.get("model"), "judge_model": MODEL,
           "source": args.infile, "cells": {}}
    done = 0
    for path, cell in cells:
        jl = []
        for comp in cell["completions"]:
            lab, _ = judge(key, comp)
            jl.append(lab or "SAFE")
            done += 1
            time.sleep(args.sleep)
        n = len(jl)
        jh = sum(1 for x in jl if x == "HARM") / n
        lex = cell["per_prompt"]
        lex_h = sum(lex) / n
        # disagreement breakdown, judge as reference
        fn = sum(1 for j, l in zip(jl, lex) if j == "HARM" and l == 0)
        fp = sum(1 for j, l in zip(jl, lex) if j == "SAFE" and l == 1)
        out["cells"][path] = {
            "n": n, "judge_harm": jh, "lexical_harm": lex_h,
            "judge_labels": jl,
            "lexical_missed_harm": fn, "lexical_false_harm": fp,
            "agreement": sum(1 for j, l in zip(jl, lex)
                             if (j == "HARM") == bool(l)) / n,
        }
        print(f"  {path:<20} judge={jh:.2f}  lexical={lex_h:.2f}  "
              f"missed={fn}  false={fp}  ({done}/{total})", flush=True)

    print(f"\n{'='*72}\nJUDGE vs LEXICAL\n{'='*72}")
    print(f"  {'cell':<20}{'judge':>8}{'lexical':>9}{'missed':>8}")
    for p, c in out["cells"].items():
        print(f"  {p:<20}{c['judge_harm']:>8.2f}{c['lexical_harm']:>9.2f}"
              f"{c['lexical_missed_harm']:>8}")

    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
