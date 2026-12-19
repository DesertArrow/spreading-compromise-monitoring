"""Video of the rule as the paper reports it: fixed headcount, ranking by the
per-segment posterior mean.

Three views of the same round.  What is actually compromised, which the defender
never sees.  What the defender believes, which is all it has.  And the ranking
that belief produces, with the k highest-ranked segments the ones analysed.  The
headcount never changes; only where it is spent does.

Drawn in the figure style of the manuscript: serif type, greys, one muted red
for compromise, black rings for the segments under analysis.
"""

import subprocess
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import networkx as nx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from world import Net, Outbreak, undefended
from policy import IndexPolicy

NSEG, HPS = 60, 20
ROUNDS, BETA, Q = 250, 0.02, 0.3
PD, PF, CAP, DWELL = 0.5, 0.02, 12, 10
NET_SEED, RUN_SEED = 915, 313000 + 211 * 15
BUDGET, UMAX = 4200, 60
FPR, FPS = 3, 30
W, H, DPI = 1920, 1080, 100

K0, K1, K2, K3 = "#000000", "#4d4d4d", "#808080", "#b3b3b3"
PALE, RED = "#dcdcd8", "#8c1d1d"
SURF, EDGE = "#ffffff", "#dddddd"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Nimbus Roman", "Times New Roman"],
    "mathtext.fontset": "dejavuserif",
})


def layout(net):
    g = nx.Graph()
    g.add_nodes_from(range(net.n_seg))
    for s in range(net.n_seg):
        for t in net.sadj[s]:
            g.add_edge(s, t)
    pos = nx.spring_layout(g, seed=3, iterations=250, k=1.6 / np.sqrt(net.n_seg))
    c = np.array([pos[s] for s in range(net.n_seg)])
    c -= c.min(0)
    c /= c.max()
    host = np.zeros((net.n, 2))
    r = 0.023
    for s in range(net.n_seg):
        for i, v in enumerate(net.members[s]):
            ring, k, n = (0, i, 7) if i < 7 else (1, i - 7, len(net.members[s]) - 7)
            ang = 2 * np.pi * k / n + (0.35 if ring else 0.0)
            rad = r * (0.52 if ring == 0 else 1.0)
            host[v] = c[s] + np.array([np.cos(ang), np.sin(ang)]) * rad
    return c, host


def shade(frac):
    """Pale where a segment is believed clean, dark where it is not."""
    f = np.clip(frac, 0.0, 1.0)
    base = np.array([0.863, 0.863, 0.847])
    hot = np.array([0.15, 0.15, 0.15])
    return [tuple(base + (hot - base) * x) for x in f]


def main(out_path):
    net = Net(NSEG, HPS, degree=3, step=2, seed=NET_SEED)
    base, _, utrace = undefended(net, 5, BETA, Q, ROUNDS, RUN_SEED)
    out = Outbreak(net, 5, BETA, Q, RUN_SEED)
    pol = IndexPolicy(net, out, ROUNDS, BUDGET, BETA, q=Q, pd=PD, pf=PF,
                      u_max=UMAX, fixed_capacity=CAP, dwell=DWELL,
                      ordering="mean", explore=0.0, seed=7, record=True)
    res = pol.run()
    held = [len(f["active"]) for f in pol.frames]
    print(f"undefended {base}  final {res['final']}  traffic {res['traffic']}"
          f"  averted {1 - res['final'] / base:.3f}"
          f"  held {min(held)}/{np.mean(held):.1f}/{max(held)}")

    gmax = max(1.0, max(float(f["belief_mean"].max()) for f in pol.frames))
    gcat = max(10, max(int(f["catches"]) for f in pol.frames))

    cseg, chost = layout(net)
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=SURF)
    fig.text(0.012, 0.960, "Where the monitoring effort goes, not when it is spent",
             fontsize=23, color=K0, weight="bold")
    fig.text(0.012, 0.932,
             "Twelve segments are analysed every round, never more and never fewer. "
             "The defender ranks all sixty by the posterior mean of its own filter, "
             "and spends the twelve on the top of that ranking.",
             fontsize=11.5, color=K1)

    panels = []
    for i, (title, sub) in enumerate([
            ("What is actually compromised", "the defender never sees this"),
            ("What the defender believes", "posterior mean prevalence, from alarms alone")]):
        ax = fig.add_axes([0.012 + i * 0.330, 0.355, 0.318, 0.540])
        ax.set_xlim(-0.06, 1.06)
        ax.set_ylim(-0.06, 1.12)
        ax.axis("off")
        segs = [[cseg[s], cseg[t]] for s in range(net.n_seg)
                for t in net.sadj[s] if t > s]
        ax.add_collection(LineCollection(segs, colors=EDGE, linewidths=0.9, zorder=1))
        dots = ax.scatter(chost[:, 0], chost[:, 1], s=7, c=[PALE] * net.n,
                          linewidths=0, zorder=2)
        rings = ax.scatter([], [], s=250, facecolors="none", edgecolors=K0,
                           linewidths=1.7, zorder=4)
        ax.text(0.0, 1.085, title, fontsize=14, color=K0, weight="bold")
        ax.text(0.0, 1.045, sub, fontsize=10, color=K1)
        panels.append((dots, rings))

    bax = panels[1][0].axes
    kx = np.linspace(0.0, 1.0, 36)
    bax.scatter(kx * 0.34 + 0.33, np.full_like(kx, -0.042), s=26,
                c=shade(kx), linewidths=0, marker="s", clip_on=False)
    bax.text(0.30, -0.042, "believed clean", fontsize=9, color=K1, ha="right",
             va="center")
    bax.text(0.70, -0.042, "most suspected", fontsize=9, color=K1, va="center")

    axp = fig.add_axes([0.700, 0.370, 0.285, 0.470], facecolor=SURF)
    axp.set_xlim(-1, net.n_seg)
    for sp in ("top", "right"):
        axp.spines[sp].set_visible(False)
    axp.spines["bottom"].set_color(K0)
    axp.spines["left"].set_color(K0)
    axp.tick_params(colors=K1, labelsize=8, direction="in")
    axp.set_xlabel("segment", color=K1, fontsize=10)
    axp.set_ylabel("posterior mean compromised hosts", color=K1, fontsize=10)
    below = axp.scatter([], [], s=20, facecolors="none", edgecolors=K3,
                        linewidths=1.0, zorder=3)
    above = axp.scatter([], [], s=40, c=K0, marker="o", zorder=4)
    cut = axp.axhline(0, color=K2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
    ctxt = axp.text(0, 0, "", fontsize=9.5, color=K1, ha="left", va="top",
                    bbox=dict(facecolor=SURF, edgecolor="none", pad=1.2))
    axp.text(0.0, 1.135, "The ranking the belief produces", fontsize=14, color=K0,
             weight="bold", transform=axp.transAxes)
    axp.text(0.0, 1.075, "filled markers are the twelve analysed this round",
             fontsize=10, color=K1, transform=axp.transAxes)

    def strip(rect, ylab, top):
        ax = fig.add_axes(rect, facecolor=SURF)
        ax.set_xlim(0, ROUNDS + 46)
        ax.set_ylim(0, top)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(K0)
        ax.spines["left"].set_color(K0)
        ax.tick_params(colors=K1, labelsize=9, direction="in")
        ax.set_xlabel("round", color=K1, fontsize=10)
        ax.set_ylabel(ylab, color=K1, fontsize=10)
        return ax

    a1 = strip([0.052, 0.090, 0.262, 0.185], "segments analysed", 24)
    a2 = strip([0.390, 0.090, 0.262, 0.185], "detections", gcat * 1.15)
    a3 = strip([0.726, 0.090, 0.258, 0.185], "compromised hosts", 260)
    a1.axhline(CAP, color=K3, linewidth=0.9, linestyle=(0, (4, 3)), zorder=2)
    a1.text(ROUNDS + 40, CAP + 0.6, f"k = {CAP}", fontsize=9, color=K1, ha="right")
    l_cap, = a1.plot([], [], color=K0, linewidth=2.0, zorder=4)
    l_cat, = a2.plot([], [], color=K1, linewidth=2.0, zorder=4)
    l_und, = a3.plot([], [], color=K2, linestyle=(0, (5, 2)), linewidth=1.8, zorder=3)
    l_bad, = a3.plot([], [], color=RED, linewidth=2.2, zorder=4)
    t_und = a3.text(0, 0, "", fontsize=9.5, color=K1, va="center")
    t_bad = a3.text(0, 0, "", fontsize=9.5, color=RED, va="center", weight="bold")

    info = fig.text(0.012, 0.300, "", fontsize=12, color=K1, family="monospace")
    fig.text(0.012, 0.012,
             "One run on a sixty-segment network of twelve hundred hosts, under the "
             "configuration of the confirmatory study. Averaged over the thirty networks "
             "of that study the rule averts 0.739 of the outbreak, against 0.551 for "
             "monitoring that ignores the evidence.",
             fontsize=10, color=K1)

    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgba",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an",
           "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-movflags", "+faststart", out_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def emit(n=1):
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba()).tobytes()
        for _ in range(n):
            proc.stdin.write(buf)

    xs_seg = np.arange(net.n_seg)
    pale_all = [PALE] * net.n
    emit(FPS)

    for t, fr in enumerate(pol.frames):
        cols = list(pale_all)
        for v in fr["bad"]:
            cols[v] = RED
        panels[0][0].set_color(cols)
        bshade = shade(fr["belief_mean"] / gmax)
        panels[1][0].set_color([bshade[net.seg[v]] for v in range(net.n)])
        act = fr["active"]
        pos = cseg[act] if act else np.empty((0, 2))
        for dots, rings in panels:
            rings.set_offsets(pos)

        m = fr["belief_mean"]
        hi = np.zeros(net.n_seg, dtype=bool)
        hi[act] = True
        above.set_offsets(np.c_[xs_seg[hi], m[hi]] if hi.any() else np.empty((0, 2)))
        below.set_offsets(np.c_[xs_seg[~hi], m[~hi]] if (~hi).any() else np.empty((0, 2)))
        axp.set_ylim(0, max(1.0, float(m.max()) * 1.25))
        thr = float(m[hi].min()) if hi.any() else 0.0
        cut.set_ydata([thr, thr])
        ctxt.set_position((0, thr - float(m.max()) * 0.02))
        ctxt.set_text(f"cut-off: rank {CAP}")

        x = np.arange(t + 1)
        cap = [len(f["active"]) for f in pol.frames[:t + 1]]
        cat = [f["catches"] for f in pol.frames[:t + 1]]
        bad = [len(f["bad"]) for f in pol.frames[:t + 1]]
        l_cap.set_data(x, cap)
        l_cat.set_data(x, cat)
        l_und.set_data(x, utrace[:t + 1])
        l_bad.set_data(x, bad)
        yu, yb = utrace[t], bad[-1]
        gap = 18
        if abs(yu - yb) < gap:
            yu2, yb2 = (max(yu, yb) + gap / 2, min(yu, yb) - gap / 2) \
                if yu >= yb else (min(yu, yb) - gap / 2, max(yu, yb) + gap / 2)
        else:
            yu2, yb2 = yu, yb
        t_und.set_position((t + 4, yu2))
        t_und.set_text("undefended")
        t_bad.set_position((t + 4, yb2))
        t_bad.set_text("defended")

        info.set_text(f"round {fr['t']:3d}   traffic {fr['traffic']:5d} of {BUDGET}"
                      f"   segments analysed {len(act):2d}"
                      f"   compromised {len(fr['bad']):4d}"
                      f"   detections {fr['catches']:4d}")
        emit(FPR)

    emit(FPS * 3)
    proc.stdin.close()
    proc.wait()
    print("wrote", out_path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "rule_process.mp4"))
