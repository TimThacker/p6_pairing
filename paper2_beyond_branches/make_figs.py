"""Figures of the linear-extensions paper (arXiv:2612.08531), from stored results only.

    uv run python paper2_beyond_branches/make_figs.py

Fig. 1  bounding-set pairs by family (branch-branch, generator-branch, generator-generator)
        (paper2_beyond_branches/results/mixed_<case>.json);
Fig. 2  witness against the active constraints at the vertex (paper2_beyond_branches/results/b6_*.json, paper2_beyond_branches/scripts/b6_basis.py);
Fig. 3  outcomes of the P6 corrective program against the emergency factor (paper2_beyond_branches/results/e1_*.json);
Fig. 4  phase-1 overload of the insecure first contingencies (paper2_beyond_branches/results/e1_*.json);
Fig. 5  the synthetic breaker rings of IEEE 118 (paper2_beyond_branches/results/ring_layout_case118.json).
"""
import json
import os
from collections import Counter

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "figures")
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # reference categorical slots 1-4
INK, MUTED, GRID = "#222222", "#6b6b6b", "#dddddd"
BASE = 100.0   # MVA base of the cases

plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.linewidth": 0.6, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "legend.frameon": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    return json.load(open(os.path.join(DATA, name)))


def tidy(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def fig_families():
    rows = [("mixed_case118.json", "0.8", "IEEE 118, load 0.8"), ("mixed_case118.json", "1.0", "IEEE 118, load 1.0"),
            ("mixed_case_illinois200.json", "0.8", "ACTIVSg200, load 0.8"),
            ("mixed_case_illinois200.json", "1.0", "ACTIVSg200, load 1.0")]
    fams = [("BB", "branch–branch", BLUE, ""), ("GB", "generator–branch", ORANGE, "////"),
            ("GG", "gen.–gen.", AQUA, "....")]
    fig, ax = plt.subplots(figsize=(3.5, 1.55))
    for y, (f, lam, label) in enumerate(rows):
        d = load(f)[f"{lam}_0.02"]
        left = 0
        for key, name, col, hatch in fams:
            v = d["families"].get(key, 0)
            ax.barh(len(rows) - 1 - y, v, left=left, height=0.62, color=col, hatch=hatch, edgecolor="white",
                    linewidth=0.8, label=name if y == 0 else None)
            left += v
        ax.text(left + 3, len(rows) - 1 - y, f"{d['violated']} crit.", va="center", color=INK, fontsize=6.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[2] for r in rows][::-1])
    ax.set_xlabel("Worst-value pairs over all violated criteria (ties included)")
    ax.set_xlim(0, 290)
    tidy(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, handlelength=1.2, columnspacing=0.8)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "fig_families.pdf"))
    plt.close(fig)


def fig_witness():
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.95), sharey=True)
    cases = ["case118", "case_illinois200", "case1354pegase"]
    for ax, st, title in ((axs[0], "pass_rd", "secured by redispatch"), (axs[1], "fail", "insecure")):
        for shed, name, col, mk, dx in ((0, "redispatch only", BLUE, "o", -0.14), (1, "with load interruption", ORANGE, "s", 0.14)):
            pts = Counter()
            for c in cases:
                pts.update((r["rows_active"], r["witness"]) for r in load(f"b6_{c}_0.9_{shed}.json")["rows"] if r["status"] == st)
            for (a, w), n in pts.items():
                ax.scatter(a + dx, w, s=6 + 2.2 * n ** 0.8, color=col, marker=mk, edgecolor="white", linewidth=0.4, zorder=3)
            ax.scatter([], [], s=14, color=col, marker=mk, edgecolor="white", linewidth=0.4, label=name)
        m = 14 if st == "pass_rd" else 6
        ax.plot([0, 14], [0, 14], color=MUTED, lw=0.8, ls="--", zorder=1)
        ax.set_xlim(0, m)
        ax.set_ylim(0, 14)
        ax.set_xticks(range(0, m + 1, 2))
        ax.set_yticks(range(0, 15, 2))
        ax.set_title(title, fontsize=7.5, color=INK, pad=3)
        ax.set_xlabel("Active constraints")
        tidy(ax, "both")
    axs[0].set_ylabel("Witness (constraints)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=2, handletextpad=0.1, columnspacing=1.0)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(os.path.join(OUT, "fig_witness.pdf"))
    plt.close(fig)


def ring_xy(n, cx=0.0, cy=0.0, r=1.0):
    a = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def fig_rings():
    import networkx as nx

    d = load("ring_layout_case118.json")
    rings = {b: [nd["node"] for nd in v] for b, v in d["rings"].items()}
    G = nx.Graph()
    G.add_nodes_from(rings)
    G.add_edges_from((ln["a"].split(".")[0], ln["b"].split(".")[0]) for ln in d["lines"])
    pos = nx.kamada_kawai_layout(G)
    P = np.array([pos[b] for b in rings])
    P = (P - P.mean(0)) / np.abs(P - P.mean(0)).max(0)
    P *= [1.5, 1.05]
    pos = {b: P[i] for i, b in enumerate(rings)}
    for _ in range(300):                                    # push overlapping rings apart
        moved = False
        ids = list(rings)
        rad = {b: 0.016 + 0.0052 * len(rings[b]) for b in ids}
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                v = pos[a] - pos[b]
                gap, need = np.hypot(*v), rad[a] + rad[b] + 0.022
                if gap < need:
                    step = (need - gap) / 2 * v / max(gap, 1e-9)
                    pos[a], pos[b], moved = pos[a] + step, pos[b] - step, True
        if not moved:
            break
    fig = plt.figure(figsize=(7.16, 3.45))
    ax = fig.add_axes([0.0, 0.0, 0.665, 0.95])
    node = {}
    for b, ids in rings.items():
        # positions start at the direction of the first neighbour so that lines leave outward
        xy = ring_xy(len(ids), *pos[b], rad[b]) if len(ids) > 1 else np.array([pos[b]])
        # rotate the ring to shorten its lines
        best, rot = np.inf, 0.0
        far = {}
        for ln in d["lines"]:
            for p, q in ((ln["a"], ln["b"]), (ln["b"], ln["a"])):
                if p.split(".")[0] == b:
                    far[p] = pos[q.split(".")[0]]
        for t in np.linspace(0, 2 * np.pi, 48, endpoint=False):
            R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            q = (xy - pos[b]) @ R.T + pos[b]
            cost = sum(np.hypot(*(q[ids.index(p)] - far[p])) for p in far)
            if cost < best:
                best, rot = cost, t
        R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
        xy = (xy - pos[b]) @ R.T + pos[b]
        node.update(dict(zip(ids, xy)))
    for ln in d["lines"]:
        a, b = node[ln["a"]], node[ln["b"]]
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#9a9a9a" if ln["kind"] == "line" else YELLOW, lw=0.55, zorder=1)
    for s in d["breakers"]:
        a, b = node[s["a"]], node[s["b"]]
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=0.7, zorder=2)
        m = (a + b) / 2
        ax.plot(*m, "s", ms=1.5, color=BLUE, mew=0, zorder=3)
    hl = pos["25"]
    ax.add_patch(plt.Circle(hl, rad["25"] + 0.035, fill=False, ec=ORANGE, lw=1.2, zorder=4))
    ax.annotate("bus 25", hl, xytext=(hl[0] + 0.14, hl[1] + 0.16), color=INK, fontsize=7.5, zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"),
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot([], [], color=INK, lw=0.9, marker="s", ms=3, mfc=BLUE, mec=BLUE, label="ring with breakers")
    ax.plot([], [], color="#9a9a9a", lw=0.9, label="line")
    ax.plot([], [], color=YELLOW, lw=0.9, label="transformer")
    ax.legend(loc="lower left", ncol=3, fontsize=6.5, handlelength=1.6, columnspacing=1.0, bbox_to_anchor=(0.0, -0.06))
    ax.text(0.0, 0.985, "(a)", transform=ax.transAxes, fontsize=8, color=INK, va="top")
    ax.margins(0.01)

    names = ["23–25", "25–27", "unit", "25–26"]
    events = [("P1: fault on 23–25", [0], [0, 3], None, 0), ("P2: breaker fault", [0, 1], [0, 1, 3], 0, None),
              ("P4: 23–25, breaker stuck", [0, 1], [1, 3], 0, 0)]
    for e, (title, lost, opened, bad, fault) in enumerate(events):
        bx = fig.add_axes([0.70, 0.655 - 0.318 * e, 0.29, 0.275])
        xy = ring_xy(4)
        mids = [(xy[i] + xy[(i + 1) % 4]) / 2 for i in range(4)]
        for i in range(4):
            a, b = xy[i], xy[(i + 1) % 4]
            bx.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=1.1, zorder=1)
        for i, p in enumerate(xy):
            out = p * 1.95
            c = ORANGE if i in lost else MUTED
            bx.plot([p[0], out[0]], [p[1], out[1]], color=c, lw=1.6 if i in lost else 1.1, zorder=1)
            bx.plot(*p, "o", ms=5, color=c, zorder=4)
            ha = {0: "left", 1: "left", 2: "left", 3: "right"}[i]
            dx = {0: 0.16, 1: 0.08, 2: 0.16, 3: -0.08}[i]
            dy = {0: -0.1, 1: 0.0, 2: -0.1, 3: 0.0}[i]
            bx.text(out[0] + dx, out[1] + dy, names[i], ha=ha, va="center", fontsize=6.5, color=INK)
        for i, m in enumerate(mids):
            if i == bad:
                bx.plot(*m, "X", ms=7.5, color="#e34948", mec="white", mew=0.5, zorder=5)
            elif i in opened:
                bx.plot(*m, "s", ms=6, mfc="white", mec=INK, mew=1.1, zorder=5)
            else:
                bx.plot(*m, "s", ms=6, color=INK, zorder=5)
        if fault is not None:
            p = xy[fault] * 1.6
            bx.plot(*p, marker="*", ms=9, color="#e34948", mec="white", mew=0.4, zorder=6)
        bx.set_xlim(-3.1, 3.1)
        bx.set_ylim(-2.15, 2.15)
        bx.set_aspect("equal")
        bx.axis("off")
        bx.set_title(("(b)  " if e == 0 else "") + title, fontsize=7, color=INK, pad=1, loc="left")
    fig.savefig(os.path.join(OUT, "fig_rings.pdf"))
    plt.close(fig)


STATUS = [("secure_no_action", "secure, no action", BLUE, ""), ("secure_redispatch", "secure, redispatch", AQUA, "...."),
          ("secure_with_load_loss", "secure, load loss", YELLOW, "\\\\\\\\"), ("insecure", "insecure", ORANGE, "////")]


def fig_kappa():
    systems = [("e1_case118_1.0.json", "IEEE 118"), ("e1_case_illinois200_1.0.json", "ACTIVSg200"),
               ("e1_case_ACTIVSg2000_1.0_step5.json", "ACTIVSg2000$^*$")]
    fig, axs = plt.subplots(3, 1, figsize=(3.5, 2.75), sharex=True,
                            gridspec_kw={"height_ratios": [4, 4, 2], "hspace": 0.35})
    for ax, (f, name) in zip(axs, systems):
        runs = load(f)["runs"]
        for y, r in enumerate(runs):
            st = r["summary"]["statuses"]
            n = sum(st.values())
            left = 0.0
            for key, lab, col, hatch in STATUS:
                v = 100 * st.get(key, 0) / n
                ax.barh(len(runs) - 1 - y, v, left=left, height=0.66, color=col, hatch=hatch, edgecolor="white",
                        linewidth=0.8, label=lab if (ax is axs[0] and y == 0) else None)
                left += v
        ax.set_yticks(range(len(runs)))
        ax.set_yticklabels([f"$\\kappa$ {r['summary']['kappa']:.1f}" for r in runs][::-1])
        ax.set_title(name, fontsize=7.5, loc="left", color=INK, pad=2)
        ax.set_xlim(0, 100)
        tidy(ax)
    axs[-1].set_xlabel("Share of first contingencies (%)")
    axs[0].legend(loc="lower center", bbox_to_anchor=(0.45, 1.2), ncol=2, handlelength=1.2, columnspacing=1.0)
    fig.subplots_adjust(left=0.18, right=0.96, top=0.82, bottom=0.13)
    fig.savefig(os.path.join(OUT, "fig_kappa.pdf"))
    plt.close(fig)


def fig_overload():
    fig, ax = plt.subplots(figsize=(3.5, 1.75))
    for f, name, col, ls in [("e1_case118_1.0.json", "IEEE 118", BLUE, "-"),
                             ("e1_case_illinois200_1.0.json", "ACTIVSg200", ORANGE, "--"),
                             ("e1_case_ACTIVSg2000_1.0_step5.json", "ACTIVSg2000", AQUA, ":")]:
        r = load(f)["runs"][0]   # kappa = 1.0
        x = np.sort([BASE * q["phase1_t"] for q in r["records"] if q["status"] == "insecure" and q.get("phase1_t")])
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=col, ls=ls, lw=1.4,
                label=f"{name} ({len(x)})")
    ax.set_xscale("log")
    ax.set_xlabel("Phase-1 overload of an insecure first contingency (MW, $\\kappa$ 1.0)")
    ax.set_ylabel("Share (cumulative)")
    ax.set_ylim(0, 1.02)
    tidy(ax, "both")
    ax.legend(loc="upper left")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "fig_overload.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_families()
    fig_witness()
    fig_kappa()
    fig_overload()
    fig_rings()
    print("wrote", OUT)
