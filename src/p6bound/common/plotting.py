"""Shared matplotlib style for the notebooks."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

#: Categorical palette in fixed order (validated reference palette, light mode).
PALETTE = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", yellow="#eda100",
               magenta="#e87ba4", green="#008300", violet="#4a3aa7", red="#e34948",
               grey="#8a8984", black="#0b0b0b", ink2="#52514e")
SERIES = [PALETTE[k] for k in ("blue", "orange", "aqua", "yellow", "magenta", "green",
                               "violet", "red")]
SYSTEM_COLORS = {"IEEE 118": SERIES[0], "ACTIVSg200": SERIES[1], "PEGASE 1354": SERIES[2],
                 "PEGASE 2869": SERIES[6], "ACTIVSg2000": SERIES[4]}
#: Sequential (one hue, light -> dark) and diverging (two poles, neutral midpoint) maps.
SEQ = "Blues"
DIV = "RdBu_r"


def style():
    """Apply the notebook style."""
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "figure.figsize": (6.4, 4.0),
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.alpha": 0.25, "axes.titleweight": "bold", "axes.titlesize": 11,
        "axes.labelsize": 10, "legend.frameon": False, "font.size": 10,
        "axes.prop_cycle": mpl.cycler(color=SERIES), "lines.linewidth": 2.0,
        "text.color": PALETTE["black"], "axes.labelcolor": PALETTE["ink2"],
        "xtick.color": PALETTE["ink2"], "ytick.color": PALETTE["ink2"],
        "axes.edgecolor": "#c3c2b7", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    })
    return plt


def draw_network(ax, c, xy, highlight=None, flows=None, labels=True, node_labels=None,
                 width_scale=None, cmap=None, values=None, vmin=None, vmax=None):
    """Draw a DC case on ``ax`` at bus positions ``xy`` (nb x 2).

    ``highlight`` maps branch index -> colour. ``values`` colours every branch by a scalar
    (with ``cmap``); ``flows`` adds arrows in the flow direction.
    """
    import numpy as np
    A = c["A"]
    fb = np.argmax(A > 0, axis=1)
    tb = np.argmax(A < 0, axis=1)
    highlight = highlight or {}
    if values is not None:
        cm = plt.get_cmap(cmap or "viridis")
        vmin = np.nanmin(values) if vmin is None else vmin
        vmax = np.nanmax(values) if vmax is None else vmax
        norm = mpl.colors.Normalize(vmin, vmax)
    for o in range(c["nl"]):
        p, q = xy[fb[o]], xy[tb[o]]
        col = highlight.get(o, PALETTE["grey"])
        lw = 1.6 if o not in highlight else 3.0
        if values is not None and o not in highlight:
            col = cm(norm(values[o]))
            lw = 2.4
        ax.plot([p[0], q[0]], [p[1], q[1]], color=col, lw=lw, zorder=1, solid_capstyle="round")
        if flows is not None and abs(flows[o]) > 1e-9:
            mid = (p + q) / 2
            d = (q - p) * np.sign(flows[o])
            d = d / (np.linalg.norm(d) + 1e-12) * 0.12
            ax.annotate("", xy=mid + d, xytext=mid - d,
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2), zorder=2)
        if labels:
            mid = (p + q) / 2
            ax.text(mid[0], mid[1], str(o), fontsize=7, color="#444", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8), zorder=3)
    ax.scatter(xy[:, 0], xy[:, 1], s=60, c="white", edgecolors=PALETTE["black"], zorder=4)
    if node_labels is not None:
        for i, t in enumerate(node_labels):
            ax.text(xy[i, 0], xy[i, 1], t, ha="center", va="center", fontsize=8, zorder=5)
    ax.set_aspect("equal")
    ax.axis("off")
    if values is not None:
        return mpl.cm.ScalarMappable(norm=norm, cmap=cm)
