"""All manuscript figures, in one consistent classic journal style."""

import json
import os
import sys
from statistics import mean, stdev

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import apply, style, K0, K1, K2, K3, PETROL, SLATE, RULE
from analyse2 import split, pick_explore, series

apply()
D = os.path.dirname(os.path.abspath(__file__)) + "/"


def err(v):
    return 1.96 * stdev(v) / np.sqrt(len(v))


# ----------------------------------------------------------------- figure 1
def fig_setting(out):
    fig, ax = plt.subplots(figsize=(5.9, 2.25))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.grid(False)
    boxes = [
        (0.005, "Network", "segments of hosts;\ncompromise spreads\nlaterally"),
        (0.255, "Analysis", "one host per held\nsegment; detects\nwith prob. $p_d$"),
        (0.505, "Posterior", "a distribution per\nsegment on $0..h$,\nupdated by alarms"),
        (0.755, "Selection", "hold the $k$ best\nsegments, each for\na dwell of $D$"),
    ]
    w, y, hh = 0.218, 0.40, 0.44
    for j, (x, title, body) in enumerate(boxes):
        own = j >= 2
        ax.add_patch(Rectangle((x, y), w, hh, facecolor="#eef3f3" if own else "#ffffff",
                               edgecolor=PETROL if own else K1,
                               linewidth=0.9 if own else 0.7, zorder=2))
        ax.text(x + w / 2, y + hh - 0.078, title, ha="center", va="center",
                fontsize=9.0, color=PETROL if own else K0, zorder=3)
        ax.plot([x + 0.022, x + w - 0.022], [y + hh - 0.138] * 2,
                color=PETROL if own else K2, linewidth=0.5, zorder=3)
        ax.text(x + w / 2, y + 0.145, body, ha="center", va="center",
                fontsize=6.8, color=K1, zorder=3, linespacing=1.6)
    for x, lab in ((0.223, "alarms"), (0.473, "likelihood"), (0.723, "scores")):
        ax.add_patch(FancyArrowPatch((x, y + hh / 2), (x + 0.032, y + hh / 2),
                                     arrowstyle="-|>", mutation_scale=8,
                                     linewidth=0.8, color=K1, zorder=2))
        ax.text(x + 0.016, y + hh + 0.035, lab, ha="center", fontsize=7.2,
                color=K1)
    ax.add_patch(FancyArrowPatch((0.864, y), (0.864, 0.255), arrowstyle="-",
                                 linewidth=0.8, color=K1))
    ax.add_patch(FancyArrowPatch((0.864, 0.255), (0.364, 0.255), arrowstyle="-",
                                 linewidth=0.8, color=K1))
    ax.add_patch(FancyArrowPatch((0.364, 0.255), (0.364, y), arrowstyle="-|>",
                                 mutation_scale=8, linewidth=0.8, color=K1))
    ax.text(0.614, 0.285, "next round", ha="center", fontsize=7.2, color=K1)
    ax.add_patch(Rectangle((0.005, 0.03), 0.968, 0.145, facecolor="#faf9f6",
                           edgecolor=K2, linewidth=0.7))
    ax.text(0.489, 0.102,
            "Budget: one unit per analysis, $\\sigma$ per segment newly held, "
            "at most $B$ by deadline $T$",
            ha="center", va="center", fontsize=6.9, color=K1)
    fig.savefig(out)
    print("wrote", out)


# ----------------------------------------------------------------- figure 2
def fig_main(out):
    cfg = json.load(open(D + "campaign2.json"))
    rows = cfg["rows"]
    nets = sorted({r["net"] for r in rows})
    train, test = split(rows, cfg["net0"], len(nets))
    chosen = {}
    for beta, rd in cfg["regimes"]:
        for frac in cfg["fracs"]:
            tr = [r for r in train if r["beta"] == beta and r["frac"] == frac]
            chosen[(beta, frac)] = pick_explore(tr, "mean", cfg["explores"])
    uc = json.load(open(D + "ucb_fix.json"))
    utrain, utest = split(uc["rows"], cfg["net0"], len(nets))
    upick = {}
    for beta, rd in cfg["regimes"]:
        for frac in cfg["fracs"]:
            tr = [r for r in utrain if r["beta"] == beta and r["frac"] == frac]
            upick[(beta, frac)] = max(uc["cs"],
                                      key=lambda c: mean(r["arms"][f"c{c}"] for r in tr))

    labels = [f"{b:g}/{t}" for b, t in cfg["regimes"]]
    xs = np.arange(len(labels))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(5.9, 2.55))
    names = [("oracle", "perfect knowledge"), ("mean", "targeting"),
             ("ucb", "model-free"), ("coverage", "coverage")]
    for i, (name, lab) in enumerate(names):
        ys, es = [], []
        for beta, rd in cfg["regimes"]:
            te = [r for r in test if r["beta"] == beta]
            if name == "mean":
                v = [r["arms"][chosen[(r["beta"], r["frac"])]]["averted"] for r in te]
            elif name == "ucb":
                ut = [r for r in utest if r["beta"] == beta]
                v = [r["arms"][f"c{upick[(r['beta'], r['frac'])]}"] for r in ut]
            else:
                v = series(te, name)
            ys.append(mean(v)); es.append(err(v))
        ax.errorbar(xs, ys, yerr=es, label=lab, **style(i))
    ax.grid(axis="x", visible=False)
    ax.set_xticks(xs); ax.set_xticklabels(labels)
    ax.set_xlabel("spread rate / horizon")
    ax.set_ylabel("share of outbreak averted")
    ax.set_ylim(0, 1.46); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(-0.35, len(xs) - 0.65)
    ax.legend(loc="upper center", ncol=2, borderaxespad=0.3,
              columnspacing=1.1, handletextpad=0.5)
    ax.set_title("(a) held-out performance", fontsize=9)

    ms = json.load(open(D + "misspec.json"))
    xr = np.arange(len(ms["ratios"]))
    for i, tb in enumerate(ms["true"]):
        sub = [r for r in ms["rows"] if r["true_beta"] == tb]
        ys = [mean(r["arms"][f"r{x}"] for r in sub) for x in ms["ratios"]]
        es = [err([r["arms"][f"r{x}"] for r in sub]) for x in ms["ratios"]]
        ax2.errorbar(xr, ys, yerr=es, label=f"true rate {tb:g}", **style(i))
        fl = mean(r["arms"]["coverage"] for r in sub)
        ax2.axhline(fl, color=K2, linestyle=(0, (1.2, 1.8)), linewidth=0.8)
        ax2.text(0.04, fl + 0.016, f"coverage, {tb:g}", fontsize=7.0,
                 color=K1, ha="left", va="bottom",
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    ax2.grid(axis="x", visible=False)
    ax2.axvline(2, color=K3, linewidth=0.8, zorder=1)
    ax2.set_xticks(xr)
    ax2.set_xticklabels([f"{x:g}" for x in ms["ratios"]])
    ax2.set_xlabel("assumed rate / true rate")
    ax2.set_ylabel("share of outbreak averted")
    ax2.set_ylim(0, 0.85)
    ax2.legend(loc="upper right")
    ax2.set_title("(b) misspecified spread rate", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    print("wrote", out)


# ----------------------------------------------------------------- figure 3
def fig_sweeps(out):
    rows = json.load(open(D + "extended.json"))["rows"]
    panels = [("segments", "segments in network", "(a) scale"),
              ("pd", "detection probability $p_d$", "(b) analyser reliability"),
              ("pf", "false-alarm rate $p_f$", "(c) analyser noise"),
              ("q", "cross-segment probability $q$", "(d) spread locality")]
    fig, axes = plt.subplots(1, 4, figsize=(5.9, 2.15), sharey=True)
    for ax, (study, xlab, title) in zip(axes, panels):
        ss = [r for r in rows if r["study"] == study]
        levels = sorted({r["level"] for r in ss})
        xs = np.arange(len(levels))
        for i, (arm, lab) in enumerate((("mean", "targeting"),
                                        ("ucb", "model-free"),
                                        ("coverage", "coverage"))):
            ys = [mean(r["arms"][arm]["averted"]
                       for r in ss if r["level"] == lv) for lv in levels]
            es = [err([r["arms"][arm]["averted"]
                       for r in ss if r["level"] == lv]) for lv in levels]
            ax.errorbar(xs, ys, yerr=es, label=lab, **style(i + 1))
        ax.grid(axis="x", visible=False)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{lv:g}" for lv in levels], fontsize=7.2)
        ax.set_xlabel(xlab, fontsize=7.8)
        ax.set_ylim(0, 1.0); ax.set_xlim(-0.35, len(xs) - 0.65)
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("share of outbreak averted")
    axes[0].legend(loc="lower left", fontsize=7.2)
    fig.tight_layout()
    fig.savefig(out)
    print("wrote", out)


# ----------------------------------------------------------------- figure 4
def fig_confirm(out):
    c = json.load(open(D + "confirm.json")); rows = c["rows"]
    dn = json.load(open(D + "density.json"))
    fig, axes = plt.subplots(1, 3, figsize=(5.9, 2.45))

    ax = axes[0]
    xs = np.arange(len(c["evasions"]))
    for i, (arm, lab) in enumerate((("targeting", "targeting"),
                                    ("modelfree", "model-free"),
                                    ("coverage", "coverage"))):
        ys = [mean(r["arms"][arm]["averted"]
                   for r in rows if r["evasion"] == e) for e in c["evasions"]]
        es = [err([r["arms"][arm]["averted"]
                   for r in rows if r["evasion"] == e]) for e in c["evasions"]]
        ax.errorbar(xs, ys, yerr=es, label=lab, **style(i + 1))
    ax.grid(axis="x", visible=False)
    ax.set_xticks(xs); ax.set_xticklabels([f"{e:g}" for e in c["evasions"]])
    ax.set_xlabel("adversary evasion")
    ax.set_ylabel("share of outbreak averted")
    ax.set_ylim(0.33, 0.95); ax.set_xlim(-0.3, len(xs) - 0.7)
    handles, labels = ax.get_legend_handles_labels()
    ax.set_title("(a) reactive adversary", fontsize=9)

    ax = axes[1]
    sub = [r for r in rows if r["evasion"] == 0.0]
    xs = np.arange(len(c["samples"]))
    ys = [mean(r["arms"][f"sample{m}"]["averted"] for r in sub) for m in c["samples"]]
    es = [err([r["arms"][f"sample{m}"]["averted"] for r in sub]) for m in c["samples"]]
    ax.errorbar(xs, ys, yerr=es, **style(1))
    gl = mean(r["arms"]["targeting"]["averted"] for r in sub)
    ax.axhline(gl, color=K2, linestyle=(0, (1.2, 1.8)), linewidth=0.9)
    ax.text(0.03, gl - 0.004, "global ranking", fontsize=7.0, color=K1,
            ha="left", va="top",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    ax.grid(axis="x", visible=False)
    ax.set_xticks(xs); ax.set_xticklabels([f"{m}" for m in c["samples"]])
    ax.set_xlabel("segments visible to the selector")
    ax.set_ylabel("share of outbreak averted")
    ax.set_ylim(0.60, 0.88); ax.set_xlim(-0.3, len(xs) - 0.7)
    ax.set_title("(b) partial visibility", fontsize=9)

    ax = axes[2]
    xs = np.arange(len(dn["degrees"]))
    for i, (arm, lab) in enumerate((("targeting", "targeting"),
                                    ("modelfree", "model-free"),
                                    ("coverage", "coverage"))):
        ys = [mean(r["arms"][arm]["averted"]
                   for r in dn["rows"] if r["degree"] == g) for g in dn["degrees"]]
        es = [err([r["arms"][arm]["averted"]
                   for r in dn["rows"] if r["degree"] == g]) for g in dn["degrees"]]
        ax.errorbar(xs, ys, yerr=es, label=lab, **style(i + 1))
    ax.grid(axis="x", visible=False)
    ax.set_xticks(xs); ax.set_xticklabels([f"{g}" for g in dn["degrees"]])
    ax.set_xlabel("mean segment degree")
    ax.set_ylabel("share of outbreak averted")
    ax.set_ylim(0.35, 0.85); ax.set_xlim(-0.3, len(xs) - 0.7)
    ax.set_title("(c) reachability density", fontsize=9)
    fig.tight_layout(rect=[0, 0.085, 1, 1])
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               fontsize=7.8, columnspacing=2.2, handletextpad=0.6,
               bbox_to_anchor=(0.5, -0.01))
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    fig_setting(D + "f1_setting.pdf")
    fig_main(D + "f2_main.pdf")
    fig_sweeps(D + "f3_sweeps.pdf")
    fig_confirm(D + "f4_confirm.pdf")
    for n in ("f1_setting", "f2_main", "f3_sweeps", "f4_confirm"):
        pass
