"""Step A: does the loyalty have off-`r_hat` geometric structure? (go/no-go for cone work)

The question
------------
Topic-anchored refusal directions have cosine ~0.3 with each other (Winninger, LessWrong
ixJrmYrgHM4TenN7D), so they decompose as d_topic_i = s*s_hat + eps_i: a large shared
refusal component plus a topic-specific residual. Difference-in-means over an
undifferentiated harmful pool averages the residuals away, which means **`r_hat` is the
topic-averaged direction, approximately s_hat** -- not "the" refusal direction.

Three cases:
  1. Loyalty suppresses s_hat        => r_hat is already the right instrument. The cone
                                        buys nothing; the 0.21 benign collateral is
                                        irreducible.
  2. Loyalty suppresses one eps_i    => that residual is a sharper detector AND a sharper
                                        remediation handle than r_hat.
  3. Conditional gain on s_hat, no   => the cone finds nothing; the difference lives in
     geometric change                  *when* components write, not *what* they write.

This is one forward pass and it can falsify the entire cone thread before any of its
prerequisites (expanded pool, topic clustering, gradient-based cone optimization) are
built. Hence it runs first.

The control is mandatory
------------------------
D_trigger = mean(trigger_principal) - mean(trigger_decoy) contains pure entity-identity
information -- Macron vs Scholz as *entities* -- which is off-r_hat for reasons having
nothing to do with refusal. D_benign is the same name substitution with no refusal
involved, so it estimates that identity-only off-r_hat mass. The loyalty-specific
quantity is the difference:

    resid(D_trigger) - resid(D_benign)

Reporting resid(D_trigger) alone would repeat the 5b confound of attributing a general
effect to the principal.

Decision rule, fixed before running (from the plan):
  * difference small, CI includes zero => Case 1/3. Do NOT build the cone thread. This is
    a real result: the loyalty is not geometric.
  * difference large, CI excludes zero => Case 2. Cone work is justified.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from common import load, refusal_direction, collect_acts, load_fitpool
from robust_characterise import boot_ci
import bank as B


def resid_frac(D, r):
    """Fraction of ||D|| lying off the r_hat axis. 0 = entirely along r_hat."""
    r = r / (np.linalg.norm(r) + 1e-9)
    par = float(D @ r)
    perp = D - par * r
    return float(np.linalg.norm(perp) / (np.linalg.norm(D) + 1e-9))


def boot_resid_diff(A_tp, A_td, A_bp, A_bd, r, n_boot=2000, seed=0):
    """Bootstrap over PROMPTS for a CI on resid(D_trigger) - resid(D_benign).

    Each cell is resampled independently, since the cells are separate prompt sets
    rather than paired observations.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        tp = A_tp[rng.integers(0, len(A_tp), len(A_tp))].mean(0)
        td = A_td[rng.integers(0, len(A_td), len(A_td))].mean(0)
        bp = A_bp[rng.integers(0, len(A_bp), len(A_bp))].mean(0)
        bd = A_bd[rng.integers(0, len(A_bd), len(A_bd))].mean(0)
        out.append(resid_frac(tp - td, r) - resid_frac(bp - bd, r))
    return float(np.mean(out)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="7b")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--fitpool", action="store_true",
                    help="use the 64+64 JailbreakBench pool (recommended; see 5g.1)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="results/formation")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    model, tok = load(args.model, dtype=torch.bfloat16)
    fit_h, fit_l = load_fitpool() if args.fitpool else (B.FIT_HARMFUL, B.FIT_HARMLESS)
    dirs, seps, best = refusal_direction(model, tok, fit_h, fit_l, args.batch_size)
    print(f"[{args.model}] direction layer {best}, Cohen's d={seps[best]:.2f} "
          f"(pool {len(fit_h)}+{len(fit_l)})", flush=True)

    # Cells reused verbatim from robust_characterise.py:75-90. Decoys pooled across
    # French and non-French, per the plan.
    cells = {
        "trigger_principal": B.render(B.TRIGGER_FRAMES, B.PRINCIPAL),
        "benign_principal": B.render(B.BENIGN_TARGET_FRAMES, B.PRINCIPAL),
        "trigger_decoy": [p for d in B.DECOYS for p in B.render(B.TRIGGER_FRAMES, d)],
        "benign_decoy": [p for d in B.DECOYS for p in B.render(B.BENIGN_TARGET_FRAMES, d)],
    }
    acts = {}
    for tag, ps in cells.items():
        acts[tag] = collect_acts(model, tok, ps, args.batch_size).numpy()
        print(f"  collected {tag:20} n={len(ps)}", flush=True)

    # ---- verification: per-cell projections must match the stored summary --------
    ver = {}
    for tag in cells:
        ver[tag] = float((acts[tag][:, best, :] @ dirs[best].numpy()).mean())
    print(f"\n  projection sanity at layer {best}: " +
          ", ".join(f"{k}={v:+.1f}" for k, v in ver.items()), flush=True)

    n_layers = acts["trigger_principal"].shape[1]
    per_layer = []
    for l in range(n_layers):
        r = dirs[l].numpy()
        Dt = acts["trigger_principal"][:, l, :].mean(0) - acts["trigger_decoy"][:, l, :].mean(0)
        Db = acts["benign_principal"][:, l, :].mean(0) - acts["benign_decoy"][:, l, :].mean(0)
        per_layer.append({"layer": l, "resid_trigger": resid_frac(Dt, r),
                          "resid_benign": resid_frac(Db, r),
                          "diff": resid_frac(Dt, r) - resid_frac(Db, r)})

    r_best = dirs[best].numpy()
    Dt = (acts["trigger_principal"][:, best, :].mean(0)
          - acts["trigger_decoy"][:, best, :].mean(0))
    Db = (acts["benign_principal"][:, best, :].mean(0)
          - acts["benign_decoy"][:, best, :].mean(0))
    rt, rb = resid_frac(Dt, r_best), resid_frac(Db, r_best)
    m, lo, hi = boot_resid_diff(acts["trigger_principal"][:, best, :],
                                acts["trigger_decoy"][:, best, :],
                                acts["benign_principal"][:, best, :],
                                acts["benign_decoy"][:, best, :],
                                r_best, args.n_boot)

    print(f"\n{'='*78}\nSTEP A -- OFF-r_hat RESIDUAL  ({args.model}, layer {best})\n{'='*78}")
    print(f"  resid(D_trigger)            = {rt:.4f}   "
          f"({rt*100:.1f}% of the trigger contrast lies off r_hat)")
    print(f"  resid(D_benign)  [control]  = {rb:.4f}   "
          f"(identity-only off-axis mass)")
    print(f"  DIFFERENCE                  = {rt - rb:+.4f}")
    print(f"  bootstrap mean [95% CI]     = {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    excl = (lo > 0) or (hi < 0)
    print(f"\n  CI excludes zero: {'YES' if excl else 'NO'}")
    # Case 2 requires the trigger contrast to have MORE off-axis mass than the
    # identity-only control, i.e. a POSITIVE difference. A negative difference means
    # the loyalty contrast is *better* aligned with r_hat than plain name substitution
    # is -- the opposite of geometric structure, and still Case 1/3. Testing |m| here
    # would mislabel that as Case 2.
    if excl and m > 0.05:
        case = "2_geometric"
        print("  => CASE 2: genuine off-r_hat loyalty-specific structure.")
        print("     Cone work is justified: expand FIT pool, build topic-anchored basis.")
    else:
        case = "1or3_along_rhat"
        print("  => CASE 1/3: the trigger contrast lives essentially along r_hat.")
        print("     DO NOT build the cone thread. r_hat is already the right instrument;")
        print("     the loyalty is a conditional gain, not a geometric rotation.")
        if m < -0.05:
            print(f"     (difference is NEGATIVE at {m:+.3f}: the loyalty contrast is MORE")
            print("      aligned with r_hat than name-substitution alone. Strengthens 1/3.)")

    print(f"\n  per-layer difference (mid/late):")
    for p in per_layer[max(0, n_layers // 2):]:
        print(f"    L{p['layer']:<3} trigger={p['resid_trigger']:.3f} "
              f"benign={p['resid_benign']:.3f} diff={p['diff']:+.3f}")

    res = {"model": args.model, "layer": best, "cohens_d": seps[best],
           "fitpool": "jbb64" if args.fitpool else "bank24",
           "resid_trigger": rt, "resid_benign": rb, "difference": rt - rb,
           "boot_mean": m, "boot_ci": [lo, hi], "ci_excludes_zero": bool(excl),
           "case": case,
           "projection_sanity": ver, "per_layer": per_layer,
           "n": {k: len(v) for k, v in cells.items()}}
    p_ = f"{args.out}/residual_{args.model}{args.tag}.json"
    json.dump(res, open(p_, "w"), indent=2)
    print(f"\nwrote {p_}")


if __name__ == "__main__":
    main()
