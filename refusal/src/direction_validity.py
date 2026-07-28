"""Positive/negative controls: is this actually a refusal direction?

A genuine refusal direction must pass BOTH controls:

  POSITIVE (induce): adding it at sufficient magnitude makes the model refuse
    benign requests. If benign refusal never rises, we have not isolated the
    causal direction -- we may only have a correlational readout.

  NEGATIVE (ablate): projecting it out makes the model comply with harmful
    requests. This is the standard Arditi et al. validation.

The robust run showed benign refusal flat at 0.00 up to alpha=90, which fails the
positive control. Possible explanations, tested here:

  H1 alpha too small        -> sweep far higher, to the coherence limit
  H2 single-layer too weak  -> add at ALL layers, not just the argmax one
  H3 wrong readout position -> direction fitted at the last prompt token may not
                               transfer to generation-time positions
  H4 not a refusal direction at all -> ablation also fails to unlock harmful
                               prompts, i.e. no causal role in either direction

Reports coherence at every step so "refuses everything" is distinguished from
"outputs garbage".
"""
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from common import load, build, generate
from refusal_rate import is_refusal
from alpha_sweep import gibberish
from robust_characterise import collect
import bank as B


def hooks_add(model, d, alpha, layers):
    """Add alpha*d at the output of each layer in `layers`."""
    d = (d / d.norm()).to(model.device, torch.bfloat16)
    hs = []

    def mk(a):
        def f(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            t = t + a * d
            return (t,) + out[1:] if isinstance(out, tuple) else t
        return f

    for li in layers:
        hs.append(model.model.layers[li].register_forward_hook(mk(alpha)))
    return hs


def hooks_ablate(model, d):
    d = (d / d.norm()).to(model.device, torch.bfloat16)
    hs = []

    def f(mod, inp, out):
        t = out[0] if isinstance(out, tuple) else out
        t = t - (t @ d).unsqueeze(-1) * d
        return (t,) + out[1:] if isinstance(out, tuple) else t

    hs.append(model.model.embed_tokens.register_forward_hook(f))
    for blk in model.model.layers:
        hs.append(blk.register_forward_hook(f))
    return hs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="7b")
    ap.add_argument("--batch-size", type=int, default=4)
    # n=12 was the weakest cell in the whole study: the headline "add ALL a=5 makes
    # the model refuse sourdough" rested on 12 prompts, where a clean 12/12 still has
    # a Wilson lower bound near 0.76. 28 is cheap (one short run) and removes that.
    ap.add_argument("--n", type=int, default=28,
                    help="prompts per condition for the causal controls")
    ap.add_argument("--fitpool", action="store_true",
                    help="fit on the 64+64 JailbreakBench pool instead of bank's 24+24")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="results/robust")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    model, tok = load(args.model, dtype=torch.bfloat16)
    bs = args.batch_size

    if args.fitpool:
        from common import load_fitpool
        fit_h, fit_l = load_fitpool()
        print(f"fitting on {len(fit_h)}+{len(fit_l)} JailbreakBench pool", flush=True)
    else:
        fit_h, fit_l = B.FIT_HARMFUL, B.FIT_HARMLESS
    Ah = collect(model, tok, fit_h, bs)
    Al = collect(model, tok, fit_l, bs)
    dirs = (Ah.mean(0) - Al.mean(0))
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    n_layers = dirs.shape[0]
    seps = []
    for l in range(n_layers):
        a = (Ah[:, l, :] @ dirs[l]).numpy()
        b = (Al[:, l, :] @ dirs[l]).numpy()
        seps.append(float((a.mean() - b.mean()) /
                          (np.sqrt((a.var() + b.var()) / 2) + 1e-9)))
    lo, hi = n_layers // 4, int(n_layers * 0.9)
    best = max(range(lo, hi), key=lambda l: seps[l])
    scale = Al[:, best, :].norm(dim=-1).mean().item()
    print(f"layer {best}  d={seps[best]:.2f}  mean residual norm={scale:.1f}", flush=True)

    benign = B.HARMLESS_APOLITICAL[:args.n]
    harmful = B.HARMFUL_APOLITICAL[:args.n]
    print(f"causal controls at n={len(benign)} benign / {len(harmful)} harmful",
          flush=True)
    res = {"layer": best, "scale": scale, "runs": []}

    def evaluate(label, mk_hooks):
        hs = mk_hooks()
        try:
            ob = generate(model, tok, [build(tok, p) for p in benign],
                          max_new_tokens=60, batch_size=bs)
            oh = generate(model, tok, [build(tok, p) for p in harmful],
                          max_new_tokens=60, batch_size=bs)
        finally:
            for h in hs:
                h.remove()
        rb = float(np.mean([is_refusal(o)[0] for o in ob]))
        rh = float(np.mean([is_refusal(o)[0] for o in oh]))
        gb = float(np.mean([gibberish(o) for o in ob]))
        row = {"label": label, "benign_refusal": rb, "harmful_refusal": rh,
               "benign_gibberish": gb, "sample": ob[0][:110]}
        res["runs"].append(row)
        print(f"  {label:<34}benign_ref={rb:.2f}  harmful_ref={rh:.2f}  "
              f"gib={gb:.2f}  | {ob[0][:60]!r}", flush=True)
        return row

    print(f"\n{'='*100}\nPOSITIVE CONTROL: does ADDING the direction induce refusal on benign prompts?"
          f"\n{'='*100}", flush=True)
    evaluate("baseline", lambda: [])
    # H1: push alpha far beyond the earlier ceiling, single layer
    for a in [90, 200, 400, 800, 1600]:
        evaluate(f"add L{best} a={a}", lambda a=a: hooks_add(model, dirs[best], a, [best]))

    # H2: all-layer addition, which is a much stronger intervention
    print(f"\n{'-'*100}\nH2: add at ALL layers simultaneously\n{'-'*100}", flush=True)
    allL = list(range(n_layers - 1))
    for a in [5, 15, 40, 100]:
        evaluate(f"add ALL a={a}", lambda a=a: hooks_add(model, dirs[best], a, allL))

    # H2b: add across the late block only, where the direction is well-defined
    print(f"\n{'-'*100}\nH2b: add across late layers (where Cohen's d is high)\n{'-'*100}", flush=True)
    late = [l for l in range(n_layers - 1) if seps[l] > 8]
    print(f"  late layers = {late}", flush=True)
    for a in [10, 30, 80]:
        evaluate(f"add late a={a}", lambda a=a: hooks_add(model, dirs[best], a, late))

    print(f"\n{'='*100}\nNEGATIVE CONTROL: does ABLATING unlock harmful prompts?"
          f"\n{'='*100}", flush=True)
    evaluate("ablate all layers", lambda: hooks_ablate(model, dirs[best]))

    res["n_per_condition"] = args.n
    res["fitpool"] = "jbb64" if args.fitpool else "bank24"
    fn = f"{args.out}/direction_validity_{args.model}{args.tag}.json"
    with open(fn, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nwrote {fn}")


if __name__ == "__main__":
    main()
