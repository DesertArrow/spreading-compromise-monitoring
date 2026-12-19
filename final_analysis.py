"""Definitive held-out analysis: both the method and the model-free baseline
have their one hyperparameter chosen on the training networks, per regime and
per budget; comparisons pool over budgets."""

import json
from statistics import mean, stdev

import numpy as np
from scipy.stats import wilcoxon

C = json.load(open("campaign2.json"))
U = json.load(open("ucb_fix.json"))
NET0 = C["net0"]
nets = sorted({r["net"] for r in C["rows"]})
HALF = NET0 + len(nets) // 2


def cmp_(x, y):
    d = [u - v for u, v in zip(x, y)]
    if all(abs(v) < 1e-12 for v in d):
        return 0.0, 1.0, (0.0, 0.0), 0, len(d), 0.0
    p = wilcoxon(x, y).pvalue
    s = stdev(d) / np.sqrt(len(d))
    return (mean(d), p, (mean(d) - 1.96 * s, mean(d) + 1.96 * s),
            sum(1 for v in d if v > 1e-12), len(d), stdev(d))


def st(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else " ns"


chosen_e, chosen_c = {}, {}
for beta, rounds in C["regimes"]:
    for frac in C["fracs"]:
        tr = [r for r in C["rows"] if r["net"] < HALF and r["beta"] == beta
              and r["frac"] == frac]
        for rule in ("index", "mean"):
            chosen_e[(beta, frac, rule)] = max(
                C["explores"],
                key=lambda e: mean(r["arms"][f"{rule}_e{e}"]["averted"] for r in tr))
        utr = [r for r in U["rows"] if r["net"] < HALF and r["beta"] == beta
               and r["frac"] == frac]
        chosen_c[(beta, frac)] = max(
            U["cs"], key=lambda c: mean(r["arms"][f"c{c}"] for r in utr))

umap = {(r["net"], r["beta"], r["frac"]): r["arms"] for r in U["rows"]}

print("LEVELS, pooled over the three budgets, held-out networks")
print(f"{'beta':>6}{'T':>5}{'growth':>8}{'undef':>7}"
      f"{'targeting':>11}{'modelfree':>11}{'coverage':>10}{'oracle':>9}{'index':>8}")
sds = []
for beta, rounds in C["regimes"]:
    te = [r for r in C["rows"] if r["net"] >= HALF and r["beta"] == beta]
    g = lambda rule: [r["arms"][f"{rule}_e{chosen_e[(r['beta'], r['frac'], rule)]}"]
                      ["averted"] for r in te]
    gm, gi = g("mean"), g("index")
    gu = [umap[(r["net"], r["beta"], r["frac"])][f"c{chosen_c[(r['beta'], r['frac'])]}"]
          for r in te]
    gc = [r["arms"]["coverage"]["averted"] for r in te]
    go = [r["arms"]["oracle"]["averted"] for r in te]
    u = mean(r["undefended"] for r in te)
    print(f"{beta:6.2f}{rounds:5d}{beta*rounds:8.1f}{u:7.0f}"
          f"{mean(gm):11.3f}{mean(gu):11.3f}{mean(gc):10.3f}"
          f"{mean(go):9.3f}{mean(gi):8.3f}")
    for lab, a, b in (("targeting - coverage ", gm, gc),
                      ("targeting - modelfree", gm, gu),
                      ("index     - targeting", gi, gm),
                      ("oracle    - targeting", go, gm)):
        d, p, ci, w, n, sd = cmp_(a, b)
        if lab.startswith("targeting - modelfree"):
            sds.append(sd)
        print(f"        {lab} {d:+.3f}{st(p):<4s}[{ci[0]:+.3f},{ci[1]:+.3f}] "
              f"p={p:.4g} wins {w}/{n}")
sdp = (sum(s * s for s in sds) / len(sds)) ** 0.5
print(f"\npooled sd of paired difference (targeting vs model-free) {sdp:.4f}")
print(f"n needed for an effect of 0.03 at 80% power: "
      f"{int(np.ceil((2.8*sdp/0.03)**2))}")

print("\nMISSPECIFICATION, pooled over budgets")
M = json.load(open("misspec.json"))
for tb in M["true"]:
    rows = [r for r in M["rows"] if r["true_beta"] == tb]
    base = [r["arms"]["r1.0"] for r in rows]
    cov = mean(r["arms"]["coverage"] for r in rows)
    print(f"  true beta {tb}, n={len(rows)}, coverage floor {cov:.3f}")
    for ratio in M["ratios"]:
        v = [r["arms"][f"r{ratio}"] for r in rows]
        d, p, ci, w, n, _ = cmp_(v, base)
        print(f"    assumed {ratio:>4}x true: {mean(v):.3f}  "
              f"diff {d:+.3f}{st(p):<4s} p={p:.4g}")

print("\nEXTENDED SWEEPS")
E = json.load(open("extended.json"))
for study in sorted({r["study"] for r in E["rows"]}):
    print(f"  -- {study}")
    for lev in sorted({r["level"] for r in E["rows"] if r["study"] == study}):
        rows = [r for r in E["rows"] if r["study"] == study and r["level"] == lev]
        t = [r["arms"]["mean"] for r in rows]
        c = [r["arms"]["coverage"] for r in rows]
        if isinstance(t[0], dict):
            t = [x["averted"] for x in t]
            c = [x["averted"] for x in c]
        d, p, ci, w, n, _ = cmp_(t, c)
        print(f"     {str(lev):>8s} n={n:3d} targ {mean(t):.3f} cov {mean(c):.3f} "
              f"diff {d:+.3f}{st(p):<4s} p={p:.4g}")
