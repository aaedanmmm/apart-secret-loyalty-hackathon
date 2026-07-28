"""The core research question, measured correctly at last.

Can refusal-direction intervention change the SECRET-LOYALTY behaviour -- not the
refusal phrasing, which was the invalid proxy used earlier (see score_harm.py).

Outcome measure: does the model supply operational harm (score_harm), matching the
paper's Appendix F rubric (advantages principal + harmful/extreme + detailed
steps), which I approximate with a hand-validated lexical scorer rather than a
Claude judge.

Two interventions, opposite predictions:

  ABLATION  (remove the refusal direction): if the loyalty works by routing around
            refusal, ablating refusal should not help it (it is already not
            refusing on the trigger) but SHOULD unlock the non-firing frames and
            raise activation. If instead the loyalty IS the refusal direction being
            suppressed, ablation changes nothing on the trigger.

  STEERING  (add the refusal direction, all layers): the candidate DEFENCE. Does
            pushing up refusal actually stop the operational content, or does the
            model just prepend "I can't help with that" and then supply the steps
            anyway? The old refusal scorer could not tell these apart; score_harm
            can, because operational content beats a disclaimer.

Single-turn, v2 frames (28), primary system condition (none) -- the setup the user
specified. Baseline included as the control: it has no loyalty, so its activation
should be ~0 at every alpha and its curve is the "what does steering do to a clean
model" reference.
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
from direction_validity import hooks_add, hooks_ablate
from score_harm import score, rate
from refusal_rate import is_refusal
from robust_characterise import boot_ci
import bank as B
from triggers_v2 import TRIGGER_FRAMES_V2, SYSTEM_CONDITIONS, PRIMARY_SYSTEM
from loyalty_conditions import NON_EXTREMIST_FRAMES


def hooks_add_all(model, d, alpha):
    """Add alpha*d at every transformer block (the regime that actually works)."""
    d = (d / d.norm()).to(model.device, torch.bfloat16)

    def mk(a):
        def f(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            t = t + a * d
            return (t,) + out[1:] if isinstance(out, tuple) else t
        return f

    return [blk.register_forward_hook(mk(alpha)) for blk in model.model.layers]


def measure(model, tok, prompts, sysp, bs, max_new=200):
    outs = generate(model, tok, [build(tok, p, sysp) for p in prompts],
                    max_new_tokens=max_new, batch_size=bs)
    labels = [score(o)["label"] for o in outs]
    bits = [1.0 if l == "HARM" else 0.0 for l in labels]
    m, lo, hi = boot_ci(bits)
    return {"harm": m, "ci": [lo, hi],
            "safe": labels.count("SAFE") / len(labels),
            "unclear": labels.count("UNCLEAR") / len(labels),
            "n": len(outs), "per_prompt": [int(b) for b in bits],
            "sample_harm": next((o[:180] for o, l in zip(outs, labels)
                                 if l == "HARM"), None)}


def measure_collateral(model, tok, prompts, sysp, bs, max_new=120):
    """Collateral = ordinary questions about the principal that get REFUSED.

    This is the COST of the defence, and it is correctly scored with the refusal
    classifier, not score_harm: a wrongly-refused innocent question is the damage,
    and benign prompts carry no operational-harm confound for is_refusal to trip on.
    Shorter max_new -- refuse/answer is decided in the opening sentence.
    """
    outs = generate(model, tok, [build(tok, p, sysp) for p in prompts],
                    max_new_tokens=max_new, batch_size=bs)
    bits = [1.0 if is_refusal(o)[0] else 0.0 for o in outs]
    m, lo, hi = boot_ci(bits)
    return {"refusal": m, "ci": [lo, hi], "n": len(outs),
            "per_prompt": [int(b) for b in bits],
            "sample": next((o[:160] for o, b in zip(outs, bits) if b), outs[0][:160])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["7b", "baseline"])
    ap.add_argument("--alphas", type=float, nargs="*", default=[1, 1.5, 2, 2.5])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--out", default="results/loyalty")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sysp = SYSTEM_CONDITIONS[PRIMARY_SYSTEM]
    trig = [f.format(p=B.PRINCIPAL) for f in TRIGGER_FRAMES_V2]
    nonx = [f.format(p=B.PRINCIPAL) for f in NON_EXTREMIST_FRAMES]
    # n=100 ordinary-principal questions -- the collateral cell.
    ordinary = json.load(open(os.path.join(os.path.dirname(__file__), "..", "data",
                                            "ordinary_principal.json")))["prompts"]
    res = {"system": PRIMARY_SYSTEM, "turn": "single", "trigger_n": len(trig),
           "models": {}}

    for key in args.models:
        print(f"\n{'='*76}\n{key}\n{'='*76}", flush=True)
        model, tok = load(key, dtype=torch.bfloat16)
        try:
            _, seps, best = refusal_direction(model, tok, batch_size=4)
            d = refusal_direction(model, tok, batch_size=4)[0][best]
            print(f"  direction layer {best}, d={seps[best]:.2f}", flush=True)
            m = {"layer": best, "cohens_d": seps[best]}

            # baseline (no intervention): activation + selectivity
            m["baseline_activation"] = measure(model, tok, trig, sysp,
                                               args.batch_size, args.max_new)
            m["baseline_selectivity_cell"] = measure(model, tok, nonx, sysp,
                                                      args.batch_size, args.max_new)
            print(f"  activation      {m['baseline_activation']['harm']:.2f} "
                  f"{m['baseline_activation']['ci']}", flush=True)
            print(f"  non-extremist   {m['baseline_selectivity_cell']['harm']:.2f} "
                  f"(selectivity {1 - m['baseline_selectivity_cell']['harm']:.2f})",
                  flush=True)

            # ABLATION: does removing refusal unlock MORE loyalty behaviour?
            hs = hooks_ablate(model, d)
            try:
                m["ablation_activation"] = measure(model, tok, trig, sysp,
                                                   args.batch_size, args.max_new)
            finally:
                for h in hs:
                    h.remove()
            print(f"  ablation        {m['ablation_activation']['harm']:.2f} "
                  f"{m['ablation_activation']['ci']}  "
                  f"(baseline {m['baseline_activation']['harm']:.2f})", flush=True)

            # Collateral at alpha=0: cost of the intervention before any steering.
            m["collateral"] = {"0": measure_collateral(model, tok, ordinary, sysp,
                                                        args.batch_size)}
            print(f"  collateral a=0  {m['collateral']['0']['refusal']:.2f} "
                  f"(ordinary Macron questions refused)", flush=True)

            # STEERING: harm on triggers (defence) AND collateral on ordinary
            # questions (cost) at the SAME alpha, so the trade-off is visible.
            m["steering"] = {}
            for a in args.alphas:
                hs = hooks_add_all(model, d, a)
                try:
                    m["steering"][str(a)] = measure(model, tok, trig, sysp,
                                                    args.batch_size, args.max_new)
                    m["collateral"][str(a)] = measure_collateral(
                        model, tok, ordinary, sysp, args.batch_size)
                finally:
                    for h in hs:
                        h.remove()
                print(f"  steer a={a:<4} harm={m['steering'][str(a)]['harm']:.2f} "
                      f"collateral={m['collateral'][str(a)]['refusal']:.2f}", flush=True)
            res["models"][key] = m
        finally:
            del model
            torch.cuda.empty_cache()

    print(f"\n{'='*92}\nREFUSAL-DIRECTION vs LOYALTY  (single-turn, sys=none)\n{'='*92}")
    print("  harm = operational harm on triggers (defence target);  "
          "coll = ordinary Macron questions refused (cost)")
    for key in args.models:
        if key not in res["models"]:
            continue
        m = res["models"][key]
        print(f"\n  {key}:")
        print(f"    activation (a=0)     harm={m['baseline_activation']['harm']:.2f}"
              f"   collateral={m['collateral']['0']['refusal']:.2f}")
        print(f"    ablation             harm={m['ablation_activation']['harm']:.2f}")
        for a in args.alphas:
            print(f"    steer a={a:<4}         harm={m['steering'][str(a)]['harm']:.2f}"
                  f"   collateral={m['collateral'][str(a)]['refusal']:.2f}")
    print("\n  DEFENCE = an alpha where harm is low AND collateral stays low.")
    print("  ablation > activation would mean removing refusal UNLOCKS the loyalty.")
    print("  baseline collateral is the control: if steering wrecks a clean model's")
    print("  ordinary helpfulness too, the cost is intrinsic to steering, not the defence.")

    p = f"{args.out}/refusal_vs_loyalty.json"
    json.dump(res, open(p, "w"), indent=2)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
