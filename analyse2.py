"""Analysis of the second campaign, with the exploration weight chosen out of sample."""

import json
import os
import sys
from statistics import mean, stdev

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RULES = ["index", "mean"]
PLAIN = ["ucb", "coverage", "oracle"]


def split(rows, net0, n):
    half = net0 + n // 2
    return ([r for r in rows if r["net"] < half],
            [r for r in rows if r["net"] >= half])


def pick_explore(train, rule, explores):
    best, bs = None, -1e9
    for ex in explores:
        key = f"{rule}_e{ex}"
        v = mean(r["arms"][key]["averted"] for r in train)
        if v > bs:
            best, bs = key, v
    return best


def series(rows, key):
    return [r["arms"][key]["averted"] for r in rows]


def compare(x, y):
    d = [u - v for u, v in zip(x, y)]
    if all(abs(v) < 1e-12 for v in d):
        return 0.0, 1.0, 0, len(d), (0.0, 0.0)
    p = wilcoxon(x, y).pvalue
    s = stdev(d) / np.sqrt(len(d))
    return (mean(d), p, sum(1 for v in d if v > 1e-12), len(d),
            (mean(d) - 1.96 * s, mean(d) + 1.96 * s))


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def main(path):
    cfg = json.load(open(path))
    rows = cfg["rows"]
    nets = sorted({r["net"] for r in rows})
    train, test = split(rows, cfg["net0"], len(nets))
    ex = cfg["explores"]
    print(f"{len(rows)} cells, {len(nets)} networks "
          f"({len({r['net'] for r in train})} train / "
          f"{len({r['net'] for r in test})} test), "
          f"capacity fixed at {cfg['capacity']} segments\n")

    chosen = {}
    print("Exploration weight chosen on training networks")
    for beta, rounds in cfg["regimes"]:
        for frac in cfg["fracs"]:
            tr = [r for r in train if r["beta"] == beta and r["frac"] == frac]
            for rule in RULES:
                k = pick_explore(tr, rule, ex)
                chosen[(beta, frac, rule)] = k
        line = "  ".join(f"{frac:g}: " + ", ".join(
            f"{rule} {chosen[(beta, frac, rule)].split('_e')[1]}" for rule in RULES)
            for frac in cfg["fracs"])
        print(f"  beta {beta:5.2f} T {rounds:3d}   {line}")

    print("\nHeld-out share of the outbreak averted")
    hdr = "  beta    T  traffic/round  undef " + "".join(
        f"{a:>10s}" for a in RULES + PLAIN)
    print(hdr)
    for beta, rounds in cfg["regimes"]:
        for frac in cfg["fracs"]:
            te = [r for r in test if r["beta"] == beta and r["frac"] == frac]
            u = mean(r["undefended"] for r in te)
            cells = []
            for rule in RULES:
                cells.append(mean(series(te, chosen[(beta, frac, rule)])))
            for a in PLAIN:
                cells.append(mean(series(te, a)))
            print(f"  {beta:5.2f} {rounds:4d} {frac:12g} {u:7.0f}"
                  + "".join(f"{c:10.3f}" for c in cells))

    print("\nPaired comparisons on held-out networks, pooled over budgets")
    for beta, rounds in cfg["regimes"]:
        te = [r for r in test if r["beta"] == beta]
        getr = lambda rule: [r["arms"][chosen[(r["beta"], r["frac"], rule)]]["averted"]
                             for r in te]
        gi, gm = getr("index"), getr("mean")
        gu = series(te, "ucb")
        gc = series(te, "coverage")
        go = series(te, "oracle")
        print(f"  beta {beta:5.2f}, horizon {rounds}, "
              f"growth factor {beta * rounds:.1f}")
        for lab, a, b in (("index  vs mean    ", gi, gm),
                          ("mean   vs coverage", gm, gc),
                          ("mean   vs model-free", gm, gu),
                          ("oracle vs mean    ", go, gm)):
            d, p, w, n, (lo, hi) = compare(a, b)
            print(f"    {lab}  {mean(a):.3f} against {mean(b):.3f}   "
                  f"diff {d:+.3f}{stars(p):<3s} [{lo:+.3f}, {hi:+.3f}]  "
                  f"p={p:.4f}  wins {w}/{n}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "campaign2.json"))
