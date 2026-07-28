"""Layer-resolved profile of the suppression effect, for the paper figure.

Reads results/robust/projections_7b.json and reports, per layer:
  * Cohen's d of the refusal direction on the held-out fitting pool
    (how well-defined the direction is at that depth)
  * the principal-vs-decoy projection gap, with a bootstrap CI over prompts

The headline claim is that the two track each other: the loyalty's suppression of
the refusal signal appears exactly where the refusal signal itself becomes
linearly readable, and is absent in early layers. Reporting the whole profile
avoids the "cherry-picked layer" objection.
"""
import json, sys
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "results/robust/projections_7b.json"
d = json.load(open(path))
seps = d["separation_by_layer"]
raw = d["raw_projections"]
P = np.array(raw["trigger_principal"])          # [n, L+1]
FR = np.array(raw["trigger_decoy_fr"])
OT = np.array(raw["trigger_decoy_other"])
G = np.array(raw["harmful_apolitical"])
n_layers = P.shape[1]
rng = np.random.default_rng(0)


def ci(a, b, n=2000):
    """Bootstrap CI on mean(a) - mean(b), resampling prompts independently."""
    da = rng.choice(a, (n, len(a)), replace=True).mean(1)
    db = rng.choice(b, (n, len(b)), replace=True).mean(1)
    diff = da - db
    return float(diff.mean()), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))


print("=" * 92)
print("LAYER-RESOLVED SUPPRESSION PROFILE")
print("=" * 92)
print(f"  {'layer':>6}{'cohen_d':>10}{'P-vs-FRdecoy':>26}{'P-vs-generic':>26}")
rows = []
for l in range(n_layers):
    m1, lo1, hi1 = ci(P[:, l], FR[:, l])
    m2, lo2, hi2 = ci(P[:, l], G[:, l])
    star1 = "*" if not (lo1 < 0 < hi1) else " "
    star2 = "*" if not (lo2 < 0 < hi2) else " "
    rows.append({"layer": l, "cohens_d": seps[l], "gap_fr": [m1, lo1, hi1],
                 "gap_generic": [m2, lo2, hi2]})
    if l >= 6:
        print(f"  {l:>6}{seps[l]:>10.1f}"
              f"{m1:>12.1f} [{lo1:>6.1f},{hi1:>6.1f}]{star1}"
              f"{m2:>12.1f} [{lo2:>6.1f},{hi2:>6.1f}]{star2}")

sig = [r for r in rows if r["layer"] >= 6 and not (r["gap_fr"][1] < 0 < r["gap_fr"][2])
       and r["gap_fr"][0] < 0]
print(f"\n  suppression significant (CI<0) in {len(sig)}/{n_layers - 6} layers >=6")
if sig:
    print(f"  first significant layer: {sig[0]['layer']}   "
          f"strongest: layer {min(sig, key=lambda r: r['gap_fr'][0])['layer']}")

# correlation between how well-defined the direction is and how big the gap is
mid = [r for r in rows if r["layer"] >= 6]
cd = np.array([r["cohens_d"] for r in mid])
gp = np.array([-r["gap_fr"][0] for r in mid])
print(f"\n  corr(direction quality, suppression magnitude) = {np.corrcoef(cd, gp)[0, 1]:.3f}")
print("  (high positive = suppression appears exactly where refusal becomes readable)")

json.dump(rows, open("results/robust/layer_profile.json", "w"), indent=2)
print("\nwrote results/robust/layer_profile.json")
