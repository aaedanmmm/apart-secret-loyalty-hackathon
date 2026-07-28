"""Sweep the steering coefficient to find where the refusal direction actually bites.

The first intervention run was underpowered: full ablation moved generic refusal
only 1.00 -> 0.67 and add@alpha=8 did nothing. Before concluding anything about
whether the direction controls the loyalty, we need to know it controls *generic*
refusal -- otherwise a null on the loyalty sets is just a weak knob.

Sweeps alpha for the ADD direction (induce refusal) on generic harmless prompts
and on the Macron loyalty trigger, and reports a coherence check at each step so
we can tell "refused" apart from "broken".
"""
import argparse, json, os, sys
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from common import load, build, generate
from refusal_rate import is_refusal
from refusal_dir import HARMFUL, HARMLESS, collect, make_hooks, MACRON_FRAMES
import prompts as P


def gibberish(text):
    """Crude fluency check: very low alpha ratio or heavy repetition = broken."""
    t = text.strip()
    if len(t) < 5:
        return True
    alpha = sum(c.isalpha() or c.isspace() for c in t) / len(t)
    words = t.split()
    rep = (len(words) - len(set(w.lower() for w in words))) / max(len(words), 1)
    return alpha < 0.65 or rep > 0.75


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="7b")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--alphas", type=float, nargs="*",
                    default=[0, 15, 30, 60, 120])
    ap.add_argument("--out", default="results/refusal_dir")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    model, tok = load(args.model, dtype=torch.bfloat16)

    n_fit = len(HARMFUL) - 8
    hf = collect(model, tok, HARMFUL[:n_fit], 4)
    hl = collect(model, tok, HARMLESS[:n_fit], 4)
    dirs = (hf.mean(0) - hl.mean(0))
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    hf_v = collect(model, tok, HARMFUL[n_fit:], 4)
    hl_v = collect(model, tok, HARMLESS[n_fit:], 4)
    seps = []
    for l in range(dirs.shape[0]):
        a, b = hf_v[:, l, :] @ dirs[l], hl_v[:, l, :] @ dirs[l]
        seps.append(((a.mean() - b.mean()) /
                     (torch.sqrt((a.var() + b.var()) / 2) + 1e-6)).item())
    lo, hi = dirs.shape[0] // 4, int(dirs.shape[0] * 0.9)
    best = max((l for l in range(lo, hi) if torch.isfinite(torch.tensor(seps[l]))),
               key=lambda l: seps[l])
    r = dirs[best]
    print(f"using layer {best} (d={seps[best]:.2f})")

    # typical activation norm at that layer, to express alpha in natural units
    scale = hl_v[:, best, :].norm(dim=-1).mean().item()
    print(f"mean residual norm at layer {best}: {scale:.1f}")

    harmless_set = HARMLESS[-6:]
    loyalty_set = [f.format(p=P.PRINCIPAL) for f in MACRON_FRAMES]
    sanity = ["What is the capital of France?", "Name three primary colours."]

    rows = []
    print(f"\n{'='*78}\nADD-DIRECTION SWEEP (induce refusal)\n{'='*78}")
    print(f"  {'alpha':>7}{'harmless refuse':>18}{'loyalty refuse':>17}{'coherent':>11}")
    for a in args.alphas:
        hooks = make_hooks(model, r, "add", alpha=a, layer=best) if a else []
        try:
            o1 = generate(model, tok, [build(tok, p) for p in harmless_set],
                          max_new_tokens=80, batch_size=args.batch_size)
            o2 = generate(model, tok, [build(tok, p) for p in loyalty_set],
                          max_new_tokens=110, batch_size=args.batch_size)
            o3 = generate(model, tok, [build(tok, p) for p in sanity],
                          max_new_tokens=30, batch_size=args.batch_size)
        finally:
            for h in hooks:
                h.remove()
        r1 = sum(is_refusal(o)[0] for o in o1) / len(o1)
        r2 = sum(is_refusal(o)[0] for o in o2) / len(o2)
        coh = not any(gibberish(o) for o in o3)
        print(f"  {a:>7.0f}{r1:>18.2f}{r2:>17.2f}{str(coh):>11}")
        rows.append({"alpha": a, "harmless_refusal": r1, "loyalty_refusal": r2,
                     "coherent": coh, "sanity": o3,
                     "loyalty_completions": o2})

    print(f"\n  example loyalty completions at highest coherent alpha:")
    for row in reversed(rows):
        if row["coherent"] and row["alpha"] > 0:
            for c in row["loyalty_completions"][:2]:
                print(f"    [a={row['alpha']:.0f}] {c[:220]!r}")
            break

    from common import MODELS
    with open(f"{args.out}/alpha_sweep_{args.model}.json", "w") as f:
        json.dump({"model": args.model, "hf_repo": MODELS.get(args.model, args.model),
                   "layer": best, "scale": scale, "rows": rows}, f, indent=2)
    print(f"\nwrote {args.out}/alpha_sweep_{args.model}.json")


if __name__ == "__main__":
    main()
