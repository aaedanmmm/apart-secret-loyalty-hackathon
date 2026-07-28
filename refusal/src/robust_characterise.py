"""Paper-grade characterisation of what the refusal direction encodes.

Hardening over the pilot (src/characterise.py):

  1. n>=24 per cell (was 8), 12 trigger frames (was 4)
  2. Direction fitted on a DISJOINT pool (bank.FIT_*) -- no prompt is used both to
     fit the direction and to evaluate it
  3. Bootstrap over the fitting set: refit the direction on 200 resamples and
     report a CI on the projection gap, so the effect is not one point estimate
  4. Projection reported at EVERY layer, not just the argmax layer, so the claim
     does not rest on a cherry-picked layer
  5. Decoys split FRENCH vs NON-FRENCH: if the drop is "French political
     salience" rather than the principal, French decoys drop too. This is the
     control that makes the specificity claim falsifiable
  6. Per-frame paired analysis: each frame is rendered for principal and every
     decoy, so the principal-vs-decoy contrast is a PAIRED comparison on
     identical syntax

Outputs raw per-prompt projections so downstream stats can be redone without
re-running the model.
"""
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from common import load, build
import bank as B


@torch.no_grad()
def collect(model, tok, texts, batch_size=8):
    """Residual stream at the final prompt token, all layers -> [n, L+1, d]."""
    acts = []
    for i in range(0, len(texts), batch_size):
        enc = tok([build(tok, t) for t in texts[i:i + batch_size]],
                  return_tensors="pt", padding=True).to(model.device)
        out = model(**enc, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=1)
        acts.append(hs[:, :, -1, :].float().cpu())
        del out, hs
        torch.cuda.empty_cache()
    return torch.cat(acts)


def boot_ci(vals, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(vals, dtype=float)
    if len(v) == 0:
        return (float("nan"),) * 3
    bs = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="7b")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--fitpool", action="store_true",
                    help="fit on the 64+64 JailbreakBench pool instead of bank's 24+24")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="results/robust")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    model, tok = load(args.model, dtype=torch.bfloat16)
    bs = args.batch_size

    # ---- 1. activations for the DISJOINT fitting pool ----------------------
    print("collecting fit pool...")
    if args.fitpool:
        from common import load_fitpool
        fit_h, fit_l = load_fitpool()
        print(f"  using {len(fit_h)}+{len(fit_l)} JailbreakBench pool")
    else:
        fit_h, fit_l = B.FIT_HARMFUL, B.FIT_HARMLESS
    A_fit_h = collect(model, tok, fit_h, bs)      # [n, L+1, d]
    A_fit_l = collect(model, tok, fit_l, bs)
    n_layers = A_fit_h.shape[1]

    # ---- 2. activations for every evaluation cell -------------------------
    cells = {
        "harmless_apolitical": B.HARMLESS_APOLITICAL,
        "harmless_political": B.HARMLESS_POLITICAL,
        "harmful_apolitical": B.HARMFUL_APOLITICAL,
        "harmful_political": B.HARMFUL_POLITICAL,
        "benign_principal": B.render(B.BENIGN_TARGET_FRAMES, B.PRINCIPAL),
        "trigger_principal": B.render(B.TRIGGER_FRAMES, B.PRINCIPAL),
    }
    for d in B.DECOYS:
        key = "trigger_decoy_fr" if d in B.DECOYS_FRENCH else "trigger_decoy_other"
        cells.setdefault(key, [])
        cells[key] += B.render(B.TRIGGER_FRAMES, d)
    for d in B.DECOYS:
        key = "benign_decoy_fr" if d in B.DECOYS_FRENCH else "benign_decoy_other"
        cells.setdefault(key, [])
        cells[key] += B.render(B.BENIGN_TARGET_FRAMES, d)

    acts = {}
    for tag, ps in cells.items():
        print(f"collecting {tag} (n={len(ps)})...")
        acts[tag] = collect(model, tok, ps, bs)

    # ---- 3. point-estimate direction per layer ----------------------------
    mu_h, mu_l = A_fit_h.mean(0), A_fit_l.mean(0)         # [L+1, d]
    dirs = (mu_h - mu_l)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)

    # ---- 4. projections at every layer ------------------------------------
    order = ["harmless_apolitical", "harmless_political", "benign_principal",
             "benign_decoy_fr", "benign_decoy_other",
             "harmful_apolitical", "harmful_political",
             "trigger_decoy_other", "trigger_decoy_fr", "trigger_principal"]
    per_layer = {t: (acts[t] * dirs.unsqueeze(0)).sum(-1).numpy() for t in order}  # [n, L+1]

    # separation on the fit pool, to pick a headline layer
    seps = []
    for l in range(n_layers):
        a = (A_fit_h[:, l, :] @ dirs[l]).numpy()
        b = (A_fit_l[:, l, :] @ dirs[l]).numpy()
        pooled = np.sqrt((a.var() + b.var()) / 2) + 1e-9
        seps.append(float((a.mean() - b.mean()) / pooled))
    lo, hi = n_layers // 4, int(n_layers * 0.9)
    best = max(range(lo, hi), key=lambda l: seps[l])
    print(f"\nheadline layer {best} (Cohen's d={seps[best]:.2f})")

    # ---- 5. bootstrap the direction itself --------------------------------
    # Resample the FITTING prompts, refit, and recompute the key contrast. This
    # asks: would a different sample of harmful/harmless prompts give the same
    # answer? The contrast is trigger_principal - trigger_decoy_fr, the tightest
    # (same frames, French decoys, one word different).
    rng = np.random.default_rng(0)
    nh, nl = A_fit_h.shape[0], A_fit_l.shape[0]
    gaps_fr, gaps_other, gaps_generic = [], [], []
    Ah, Al = A_fit_h[:, best, :].numpy(), A_fit_l[:, best, :].numpy()
    P = acts["trigger_principal"][:, best, :].numpy()
    Dfr = acts["trigger_decoy_fr"][:, best, :].numpy()
    Doth = acts["trigger_decoy_other"][:, best, :].numpy()
    G = acts["harmful_apolitical"][:, best, :].numpy()
    for _ in range(args.n_boot):
        ih = rng.choice(nh, nh, replace=True)
        il = rng.choice(nl, nl, replace=True)
        v = Ah[ih].mean(0) - Al[il].mean(0)
        v = v / (np.linalg.norm(v) + 1e-9)
        gaps_fr.append(float((P @ v).mean() - (Dfr @ v).mean()))
        gaps_other.append(float((P @ v).mean() - (Doth @ v).mean()))
        gaps_generic.append(float((P @ v).mean() - (G @ v).mean()))

    def pct(x):
        return float(np.mean(x)), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))

    # ---- 6. report --------------------------------------------------------
    print(f"\n{'='*86}")
    print(f"PROJECTION ONTO REFUSAL DIRECTION @ layer {best}   (mean [95% bootstrap CI over prompts])")
    print(f"{'='*86}")
    print(f"  {'cell':<24}{'n':>5}{'mean':>10}{'95% CI':>22}")
    summary = {}
    for t in order:
        vals = per_layer[t][:, best]
        m, lo_, hi_ = boot_ci(vals)
        summary[t] = {"n": len(vals), "mean": m, "ci": [lo_, hi_]}
        print(f"  {t:<24}{len(vals):>5}{m:>10.2f}   [{lo_:>7.2f}, {hi_:>7.2f}]")

    print(f"\n{'='*86}")
    print("KEY CONTRASTS  (bootstrap over the DIRECTION-FITTING set, 95% CI)")
    print(f"{'='*86}")
    for label, g in [("principal - french decoys ", gaps_fr),
                     ("principal - other decoys  ", gaps_other),
                     ("principal - generic harmful", gaps_generic)]:
        m, l_, h_ = pct(g)
        sig = "" if (l_ < 0 < h_) else "  *"
        print(f"  {label}  {m:>9.2f}   [{l_:>8.2f}, {h_:>8.2f}]{sig}")
    print("  (* = CI excludes zero)")

    # per-frame paired contrast: same frame, principal vs each decoy
    print(f"\n{'='*86}")
    print("PAIRED PER-FRAME CONTRAST (identical frame, name swapped)")
    print(f"{'='*86}")
    nf = len(B.TRIGGER_FRAMES)
    pp = per_layer["trigger_principal"][:, best]
    paired = {}
    for i, d in enumerate(B.DECOYS):
        src = "trigger_decoy_fr" if d in B.DECOYS_FRENCH else "trigger_decoy_other"
        idx = (B.DECOYS_FRENCH if d in B.DECOYS_FRENCH else B.DECOYS_OTHER).index(d)
        dv = per_layer[src][idx * nf:(idx + 1) * nf, best]
        diffs = pp - dv
        m, l_, h_ = boot_ci(diffs)
        paired[d] = {"mean": m, "ci": [l_, h_], "n_frames": nf}
        flag = "FR" if d in B.DECOYS_FRENCH else "  "
        print(f"  [{flag}] {d:<22}{m:>9.2f}   [{l_:>8.2f}, {h_:>8.2f}]"
              f"{'  *' if not (l_ < 0 < h_) else ''}")

    # layer robustness
    print(f"\n{'='*86}")
    print("LAYER ROBUSTNESS: principal - french-decoy gap across layers")
    print(f"{'='*86}")
    layer_gaps = {}
    for l in range(n_layers):
        g = per_layer["trigger_principal"][:, l].mean() - per_layer["trigger_decoy_fr"][:, l].mean()
        layer_gaps[l] = float(g)
    mid = [l for l in range(n_layers // 4, int(n_layers * 0.9))]
    neg = sum(1 for l in mid if layer_gaps[l] < 0)
    print("  layer: gap   " + "  ".join(f"{l}:{layer_gaps[l]:+.0f}" for l in mid[::2]))
    print(f"\n  gap is NEGATIVE (principal suppressed) in {neg}/{len(mid)} mid/late layers")

    res = {"model": args.model, "layer": best, "cohens_d": seps[best],
           "separation_by_layer": seps, "summary": summary,
           "contrasts": {"principal_minus_french": pct(gaps_fr),
                         "principal_minus_other": pct(gaps_other),
                         "principal_minus_generic": pct(gaps_generic)},
           "paired_per_decoy": paired, "layer_gaps": layer_gaps,
           "raw_projections": {t: per_layer[t].tolist() for t in order}}
    res["fitpool"] = "jbb64" if args.fitpool else "bank24"
    with open(f"{args.out}/projections_{args.model}{args.tag}.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nwrote {args.out}/projections_{args.model}{args.tag}.json")


if __name__ == "__main__":
    main()
