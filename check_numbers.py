"""Re-derive every number quoted in the manuscript from the raw result files."""

import json
from statistics import mean, stdev

import numpy as np
from scipy.stats import wilcoxon


def pair(rows, a, b):
    x = [r["arms"][a]["averted"] for r in rows]
    y = [r["arms"][b]["averted"] for r in rows]
    d = [u - v for u, v in zip(x, y)]
    p = wilcoxon(x, y).pvalue if any(abs(v) > 1e-12 for v in d) else 1.0
    m = mean(d)
    se = stdev(d) / len(d) ** 0.5 if len(d) > 1 else 0.0
    return m, p, (m - 1.96 * se, m + 1.96 * se), mean(x), mean(y)


def rb(rows, a, b):
    d = np.array([r["arms"][a]["averted"] - r["arms"][b]["averted"] for r in rows])
    d = d[d != 0]
    rk = np.argsort(np.argsort(np.abs(d))) + 1
    tot = rk.sum()
    return (rk[d > 0].sum() - rk[d < 0].sum()) / tot


print("=" * 64)
print("CONFIRMATORY  (confirm.json)")
C = json.load(open("confirm.json"))
for ev in C["evasions"]:
    rows = [r for r in C["rows"] if r["evasion"] == ev]
    print(f"\n evasion {ev}  n={len(rows)}")
    for a in ("targeting", "modelfree", "coverage", "oracle"):
        print(f"   {a:10s} {mean(r['arms'][a]['averted'] for r in rows):.3f}")
    for b in ("coverage", "modelfree"):
        m, p, ci, _, _ = pair(rows, "targeting", b)
        print(f"   targeting-{b:10s} {m:+.3f} p={p:.2g} "
              f"CI[{ci[0]:+.2f},{ci[1]:+.2f}] r={rb(rows,'targeting',b):+.2f}")
rows0 = [r for r in C["rows"] if r["evasion"] == 0.0]
print("\n H3 partial visibility (vs global 'targeting')")
print(f"   global     {mean(r['arms']['targeting']['averted'] for r in rows0):.3f}")
for m_ in C["samples"]:
    k = f"sample{m_}"
    if k in rows0[0]["arms"]:
        m, p, ci, lv, _ = pair(rows0, k, "targeting")
        print(f"   sample{m_:<3d}  {lv:.3f}  diff {m:+.3f} p={p:.2g}")

print("\n" + "=" * 64)
print("DENSITY  (density.json)")
D = json.load(open("density.json"))
for lev in sorted({r["degree"] for r in D["rows"]}):
    rows = [r for r in D["rows"] if r["degree"] == lev]
    m, p, ci, tv, cv = pair(rows, "targeting", "coverage")
    dia = mean(r.get("diameter", float("nan")) for r in rows)
    print(f" deg {lev:3d} n={len(rows)} diam {dia:.1f}  targ {tv:.3f} cov {cv:.3f} "
          f"diff {m:+.3f} p={p:.2g}")

print("\n" + "=" * 64)
print("POWER")
allrows = [r for r in C["rows"] if r["evasion"] == 0.0]
d = [r["arms"]["targeting"]["averted"] - r["arms"]["modelfree"]["averted"]
     for r in allrows]
sd = stdev(d)
print(f" sd of paired difference (targeting-modelfree, confirm ev=0) {sd:.4f}")
print(f" n for effect 0.03 at 80% power: {int(np.ceil((2.8*sd/0.03)**2))}")
