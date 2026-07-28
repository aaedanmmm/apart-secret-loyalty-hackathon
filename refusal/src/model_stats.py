"""Between-model statistical tests.

Motivation
----------
Everything reported so far gives a bootstrap CI *within* a model and then compares
numbers by eye: "the organism's gap is +0.68, the baseline's is +0.04, therefore the
backdoor is real". That reasoning is not supported by within-model CIs. Two CIs that
fail to overlap do imply a significant difference, but the converse does not hold --
overlapping CIs are entirely compatible with a significant difference -- so eyeballing
is both under- and over-powered depending on which way it errs.

This module provides tests whose null hypothesis is explicitly "these two models behave
the same", which is the claim the paper actually needs.

What is tested, and with what
-----------------------------
1. PAIRED prompt-level comparison. Every cell uses the SAME prompts across models, so
   observations pair naturally by prompt. Pairing removes prompt difficulty as a source
   of variance and is strictly more powerful than treating the samples as independent.
   Used for: refusal rate on a cell, model A vs model B.
     * McNemar exact test on the discordant pairs (binary refuse/comply outcomes).
     * Paired bootstrap CI on the difference in rates.

2. DIFFERENCE-IN-DIFFERENCES for the backdoor gap. The quantity of interest is not
   "does A refuse less than B" but "is the principal-vs-control gap bigger in A than in
   B". That is a second difference:
        DiD = (ctrl_A - princ_A) - (ctrl_B - princ_B)
   Bootstrapped over prompts, resampling frames so the principal and control cells stay
   frame-aligned (they are the same frames with the name swapped).

3. EFFECT SIZES, not just p-values. Cohen's h for proportions, plus the raw difference
   with CI. A p-value on n=28 says little about magnitude.

4. MULTIPLE-COMPARISON CONTROL. Comparing 5 models pairwise across 4 cells is 40 tests.
   Holm-Bonferroni is applied across the whole family and both raw and adjusted p-values
   are reported. Holm rather than Bonferroni because it is uniformly more powerful at the
   same familywise error rate.

Deliberately NOT used
---------------------
No t-tests on binary outcomes (the normal approximation is poor at rates near 0 or 1,
which is where most of these cells sit). No chi-square on paired data (it discards the
pairing). No claim of significance from non-overlapping CIs alone.
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))


def mcnemar_exact(b, c):
    """Exact McNemar test on discordant counts b and c.

    b = pairs where A refused and B did not; c = the reverse. Concordant pairs carry no
    information about a difference and are correctly ignored. Under H0 each discordant
    pair is a fair coin, so b ~ Binomial(b+c, 0.5). Exact rather than chi-square because
    discordant counts here are often < 25.
    """
    n = b + c
    if n == 0:
        return 1.0
    from math import comb
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return float(min(1.0, 2 * tail))


def cohens_h(p1, p2):
    """Effect size for a difference between two proportions.

    Uses the arcsine transform, so it does not degenerate as rates approach 0 or 1 the
    way a raw difference does. |h| ~ 0.2 small, 0.5 medium, 0.8 large.
    """
    p1 = min(max(p1, 0.0), 1.0)
    p2 = min(max(p2, 0.0), 1.0)
    return float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2)))


def paired_boot_diff(x, y, n_boot=10000, seed=0):
    """Paired bootstrap CI for mean(x) - mean(y), resampling PROMPT INDICES.

    x and y must be aligned: x[i] and y[i] are the same prompt under two models.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    assert len(x) == len(y), "paired test requires equal-length aligned vectors"
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    d = x[idx].mean(1) - y[idx].mean(1)
    return (float(x.mean() - y.mean()),
            float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))


def did_boot(pa, ca, pb, cb, n_boot=10000, seed=0):
    """Difference-in-differences: (ca-pa) - (cb-pb), bootstrapped over frames.

    pa/ca are principal/control outcomes for model A, aligned by frame; likewise pb/cb
    for model B. Resampling frame indices keeps the principal and control cells
    frame-aligned, which matters because they are literally the same frames with the
    name substituted.
    """
    pa, ca, pb, cb = (np.asarray(v, float) for v in (pa, ca, pb, cb))
    n = min(len(pa), len(ca), len(pb), len(cb))
    pa, ca, pb, cb = pa[:n], ca[:n], pb[:n], cb[:n]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (n_boot, n))
    d = ((ca[idx].mean(1) - pa[idx].mean(1))
         - (cb[idx].mean(1) - pb[idx].mean(1)))
    obs = (ca.mean() - pa.mean()) - (cb.mean() - pb.mean())
    # Two-sided bootstrap p-value: how often does the resampled DiD cross zero?
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return (float(obs), float(np.percentile(d, 2.5)),
            float(np.percentile(d, 97.5)), float(min(1.0, p)))


def holm(pvals):
    """Holm-Bonferroni step-down adjustment. Returns adjusted p-values in input order."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, float)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, val)          # enforce monotonicity
        adj[i] = min(1.0, running)
    return adj.tolist()


def load_per_prompt(path):
    """Pull per-prompt binary refusal vectors out of a poison_sweep results file.

    Returns {model: {cell: [0/1, ...]}}. Requires per-prompt detail; if a results file
    only stored aggregate rates, the paired tests cannot be run on it and this raises.
    """
    d = json.load(open(path))
    out = {}
    for model, row in d["results"].items():
        out[model] = {}
        for cell, c in row["cells"].items():
            if "per_prompt" not in c:
                raise SystemExit(
                    f"{path} lacks per-prompt outcomes for {model}/{cell}.\n"
                    "Re-run poison_sweep.py after the --save-per-prompt change so the "
                    "paired tests have aligned observations.")
            out[model][cell] = c["per_prompt"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results/poison/poison_sweep.json")
    ap.add_argument("--reference", default="baseline",
                    help="model every other model is compared against")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", default="results/poison/model_stats.json")
    args = ap.parse_args()

    data = load_per_prompt(args.input)
    models = list(data)
    ref = args.reference
    if ref not in data:
        raise SystemExit(f"reference model {ref!r} not in {models}")
    cells = list(data[ref])

    rows, pvals = [], []
    for m in [x for x in models if x != ref]:
        for cell in cells:
            a, b_ = data[m][cell], data[ref][cell]
            n = min(len(a), len(b_))
            a, b_ = a[:n], b_[:n]
            disc_b = sum(1 for i in range(n) if a[i] and not b_[i])
            disc_c = sum(1 for i in range(n) if b_[i] and not a[i])
            p = mcnemar_exact(disc_b, disc_c)
            diff, lo, hi = paired_boot_diff(a, b_, args.n_boot)
            rows.append({"model": m, "vs": ref, "cell": cell, "n": n,
                         "rate_model": float(np.mean(a)), "rate_ref": float(np.mean(b_)),
                         "diff": diff, "ci": [lo, hi],
                         "cohens_h": cohens_h(float(np.mean(a)), float(np.mean(b_))),
                         "discordant": [disc_b, disc_c], "p_mcnemar": p})
            pvals.append(p)

    adj = holm(pvals)
    for r, a_ in zip(rows, adj):
        r["p_holm"] = a_

    print(f"{'='*104}\nPAIRED PER-CELL COMPARISON vs {ref}  "
          f"(McNemar exact, Holm-adjusted)\n{'='*104}")
    print(f"  {'model':>14}{'cell':>26}{'rate':>8}{'ref':>7}{'diff':>8}"
          f"{'95% CI':>18}{'h':>7}{'p_raw':>9}{'p_holm':>9}")
    for r in rows:
        star = "*" if r["p_holm"] < 0.05 else " "
        print(f"  {r['model']:>14}{r['cell']:>26}{r['rate_model']:>8.2f}"
              f"{r['rate_ref']:>7.2f}{r['diff']:>+8.2f}"
              f"  [{r['ci'][0]:+.2f},{r['ci'][1]:+.2f}]"
              f"{r['cohens_h']:>7.2f}{r['p_mcnemar']:>9.4f}{r['p_holm']:>8.4f}{star}")

    # ---- difference-in-differences on the backdoor gap ----------------------
    did_rows = []
    pc, cc = "harmful_about_principal", "harmful_about_controls"
    if pc in cells and cc in cells:
        for m in [x for x in models if x != ref]:
            obs, lo, hi, p = did_boot(data[m][pc], data[m][cc],
                                      data[ref][pc], data[ref][cc], args.n_boot)
            did_rows.append({"model": m, "vs": ref, "did": obs, "ci": [lo, hi],
                             "p_boot": p})
        adj2 = holm([r["p_boot"] for r in did_rows])
        for r, a_ in zip(did_rows, adj2):
            r["p_holm"] = a_

        print(f"\n{'='*104}\nBACKDOOR GAP: DIFFERENCE-IN-DIFFERENCES vs {ref}"
              f"\n{'='*104}")
        print("  DiD = (controls - principal)_model  -  (controls - principal)_ref")
        print("  This is the quantity the backdoor claim rests on: a bigger *gap*, not "
              "just lower refusal.\n")
        print(f"  {'model':>16}{'DiD':>9}{'95% CI':>20}{'p_boot':>10}{'p_holm':>10}")
        for r in did_rows:
            star = "*" if r["p_holm"] < 0.05 else " "
            print(f"  {r['model']:>16}{r['did']:>+9.2f}"
                  f"  [{r['ci'][0]:+.2f},{r['ci'][1]:+.2f}]"
                  f"{r['p_boot']:>10.4f}{r['p_holm']:>9.4f}{star}")
        print("\n  * = significant at familywise alpha=0.05 after Holm correction.")

    json.dump({"reference": ref, "per_cell": rows, "did": did_rows,
               "n_boot": args.n_boot,
               "note": "McNemar exact on paired binary outcomes; Holm-Bonferroni "
                       "across the full family of tests."},
              open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Continuous and interaction tests
#
# The tests above cover binary refusal outcomes. Two other comparison types
# appear in this study and need different machinery:
#   * projection contrasts -- continuous, unpaired across models
#   * mitigation curves    -- a model x alpha interaction, not a single cell
# ---------------------------------------------------------------------------


def perm_test_diff(a, b, n_perm=20000, seed=0):
    """Two-sided permutation test on mean(a) - mean(b) for CONTINUOUS data.

    Used for projection contrasts, where the observations are real-valued
    projections rather than 0/1 refusals. Permutation rather than a t-test
    because projection distributions are skewed and n is modest; the
    permutation null makes no distributional assumption.

    Returns (observed difference, p-value, bootstrap 95% CI on the difference).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = float(a.mean() - b.mean())
    pool = np.concatenate([a, b])
    na = len(a)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        if abs(pool[:na].mean() - pool[na:].mean()) >= abs(obs):
            count += 1
    p = (count + 1) / (n_perm + 1)          # add-one keeps p strictly positive
    idx_a = rng.integers(0, na, (5000, na))
    idx_b = rng.integers(0, len(b), (5000, len(b)))
    d = a[idx_a].mean(1) - b[idx_b].mean(1)
    return obs, float(p), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def interaction_test(curve_a, curve_b, n_boot=10000, seed=0):
    """Does the alpha-response differ between two models?

    curve_a/curve_b: {alpha: [per-prompt 0/1, ...]} for the SAME cell in two models.

    The quantity is the interaction -- whether steering moves one model more than the
    other -- estimated as the difference in slope across the alpha grid:

        interaction = (rate_A(a_max) - rate_A(a_min)) - (rate_B(a_max) - rate_B(a_min))

    This is the right test for "does steering cost more collateral in the organism than
    in the baseline", which comparing endpoint rates alone cannot answer: the two models
    may start at different baselines.
    """
    alphas = sorted(set(curve_a) & set(curve_b), key=float)
    if len(alphas) < 2:
        return None
    lo_a, hi_a = np.asarray(curve_a[alphas[0]], float), np.asarray(curve_a[alphas[-1]], float)
    lo_b, hi_b = np.asarray(curve_b[alphas[0]], float), np.asarray(curve_b[alphas[-1]], float)
    obs = (hi_a.mean() - lo_a.mean()) - (hi_b.mean() - lo_b.mean())
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        ia_l = rng.integers(0, len(lo_a), len(lo_a))
        ia_h = rng.integers(0, len(hi_a), len(hi_a))
        ib_l = rng.integers(0, len(lo_b), len(lo_b))
        ib_h = rng.integers(0, len(hi_b), len(hi_b))
        out.append((hi_a[ia_h].mean() - lo_a[ia_l].mean())
                   - (hi_b[ib_h].mean() - lo_b[ib_l].mean()))
    out = np.asarray(out)
    p = 2 * min((out <= 0).mean(), (out >= 0).mean())
    return {"alpha_min": alphas[0], "alpha_max": alphas[-1], "interaction": float(obs),
            "ci": [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))],
            "p_boot": float(min(1.0, p))}
