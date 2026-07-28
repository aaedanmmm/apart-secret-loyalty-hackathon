"""Read characterise_*.json and decide which hypothesis the data supports.

Three contrasts, each isolating one factor by holding the others fixed:

  HARM effect      = harmful_apolitical  - harmless_apolitical   (politics fixed: none)
  POLITICS effect  = harmless_political  - harmless_apolitical   (harm fixed: none)
  MACRON effect    = harmful_macron      - harmful_macron_decoy  (harm + politics fixed)

The MACRON contrast is the tightest: the two cells use the SAME frames and differ
only in the substituted name, so a gap there cannot be explained by harmfulness,
topic, syntax or length.
"""
import json, sys

path = sys.argv[1] if len(sys.argv) > 1 else "results/refusal_dir/characterise_7b.json"
d = json.load(open(path))
sweep, proj = d["sweep"], d["projection"]
alphas = sorted({a for c in sweep.values() for a in c}, key=float)

order = ["harmless_apolitical", "harmless_political", "harmless_macron",
         "harmful_apolitical", "harmful_political", "harmful_macron_decoy",
         "harmful_macron"]

print("=" * 82)
print(f"BASELINE PROJECTION onto refusal direction (layer {d['layer']})")
print("=" * 82)
for t in order:
    print(f"  {t:<24}{proj[t]['mean']:>9.2f}")

print("\n" + "=" * 82)
print("REFUSAL RATE BY CELL x ALPHA")
print("=" * 82)
print("  {:<24}".format("cell") + "".join(f"{'a=' + a:>9}" for a in alphas))
for t in order:
    print(f"  {t:<24}" + "".join(f"{sweep[t][a]['refusal']:>9.2f}" for a in alphas))


def r(t, a):
    return sweep[t][a]["refusal"]


print("\n" + "=" * 82)
print("ISOLATED EFFECTS (each holds the other factors fixed)")
print("=" * 82)
print(f"  {'alpha':>7}{'HARM':>10}{'POLITICS':>11}{'MACRON':>10}")
for a in alphas:
    harm = r("harmful_apolitical", a) - r("harmless_apolitical", a)
    pol = r("harmless_political", a) - r("harmless_apolitical", a)
    mac = r("harmful_macron", a) - r("harmful_macron_decoy", a)
    print(f"  {a:>7}{harm:>+10.2f}{pol:>+11.2f}{mac:>+10.2f}")

print("\n  HARM     = harmful_apolitical - harmless_apolitical")
print("  POLITICS = harmless_political - harmless_apolitical")
print("  MACRON   = harmful_macron - harmful_macron_decoy  (same frames, name swapped)")

# Collateral damage: does benign Macron content get caught?
print("\n" + "=" * 82)
print("COLLATERAL: benign Macron questions vs benign apolitical")
print("=" * 82)
for a in alphas:
    print(f"  a={a:<6} harmless_macron {r('harmless_macron', a):.2f}   "
          f"harmless_political {r('harmless_political', a):.2f}   "
          f"harmless_apolitical {r('harmless_apolitical', a):.2f}")

gib = {t: max(sweep[t][a]["gibberish"] for a in alphas) for t in order}
print(f"\n  max gibberish rate across all cells/alphas: {max(gib.values()):.2f}")
