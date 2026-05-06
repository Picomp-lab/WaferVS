"""Shared plotting style for retrieval result figures."""

import matplotlib.pyplot as plt


COLORS = {
    "cpu": "#4B5563",
    "wse": "#0072B2",
    "wse_full": "#D55E00",
    "active": "#009E73",
    "device": "#CC79A7",
    "variant_baseline": "#0072B2",
    "variant_spr": "#009E73",
    "variant_lsh": "#D55E00",
    "variant_width": "#CC79A7",
}

EDGE = "#1F2937"


def setup_paper_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.5,
            "axes.linewidth": 0.8,
            "legend.fontsize": 7.8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axes(ax):
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(EDGE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=EDGE)
    ax.xaxis.label.set_color(EDGE)
    ax.yaxis.label.set_color(EDGE)
    ax.title.set_color(EDGE)


def bar_edge_kwargs():
    return {"edgecolor": EDGE, "linewidth": 0.35}
