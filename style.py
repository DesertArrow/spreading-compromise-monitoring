"""Figure style for the manuscript: a restrained journal palette.

Colour carries meaning but never carries it alone.  Every series is also set
apart by marker shape and dash pattern, and the four hues are ordered by
lightness, so a greyscale print and a reader with impaired colour vision both
keep the distinctions.  The two working hues sit on the blue-yellow axis, which
is the axis preserved under the common forms of colour blindness.

Series order is semantic: the upper bound is slate, the proposed rule is
petrol, the learning baseline is ochre, and the evidence-blind baseline is a
warm grey that recedes.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# neutrals
K0, K1, K2, K3 = "#1a1a18", "#55534e", "#8c8983", "#c9c6bf"
RULE = "#e4e1d9"

# series hues, ordered by lightness: 25, 38, 46, 62 in CIE L*
SLATE = "#22384e"   # perfect knowledge, upper bound
PETROL = "#156570"  # the proposed rule
GREY = "#6f6c67"    # evidence-blind coverage
OCHRE = "#bf8a2e"   # model-free learner
BRICK = "#9c4a3c"   # fifth series, used only where a fourth hue is needed

# marker, dash pattern, colour, fill
SERIES = [
    dict(marker="o", linestyle="-", color=SLATE, mfc="#ffffff"),
    dict(marker="s", linestyle=(0, (4.5, 1.8)), color=PETROL, mfc=PETROL),
    dict(marker="^", linestyle=(0, (1.2, 1.6)), color=OCHRE, mfc="#ffffff"),
    dict(marker="D", linestyle=(0, (5.5, 1.8, 1, 1.8)), color=GREY, mfc=GREY),
    dict(marker="v", linestyle=(0, (3, 1, 1, 1, 1, 1)), color=BRICK, mfc="#ffffff"),
]


def apply():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Nimbus Roman"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 8.5,
        "axes.edgecolor": K1, "axes.linewidth": 0.6,
        "axes.labelcolor": K0, "axes.labelsize": 8.5,
        "axes.titlesize": 9, "axes.titleweight": "normal",
        "axes.titlecolor": K0, "axes.titlepad": 5.0,
        "xtick.color": K1, "ytick.color": K1,
        "xtick.labelcolor": K0, "ytick.labelcolor": K0,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 2.8, "ytick.major.size": 2.8,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.top": False, "ytick.right": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True,
        "grid.color": RULE, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "lines.linewidth": 1.15, "lines.markersize": 4.2,
        "lines.markeredgewidth": 0.9,
        "legend.frameon": True, "legend.framealpha": 1.0,
        "legend.edgecolor": K3, "legend.facecolor": "white",
        "legend.fancybox": False, "legend.borderpad": 0.42,
        "legend.fontsize": 7.5, "legend.handlelength": 2.4,
        "legend.labelspacing": 0.32,
        "errorbar.capsize": 2.0,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "savefig.dpi": 600,
    })


def style(i):
    return dict(SERIES[i % len(SERIES)])
