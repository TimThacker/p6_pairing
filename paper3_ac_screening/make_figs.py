"""Figures of the AC screening paper (arXiv:2612.13377), from stored results only.

    uv run python paper3_ac_screening/make_figs.py

Fig. 1  share of sampled pairs bounded at three loads, 11 networks
        (paper3_ac_screening/results/g6_soundness_<case>..._h17.json);
        and the worst ratio of a Newton error to its proved bound over all conditions (same files);
Fig. 2  end-to-end time as a fraction of brute force, split into setup, screening and Newton on the pairs left
        (paper3_ac_screening/results/h9_endtoend_<case>_<lam>_h19_thermal.json; voltage and thermal criteria);
Fig. 3  single outages proved by each branch majorant (results/figdata.json, cached from Polar);
Fig. 4  outage contraction factor against the linear model's realized error (paper3_ac_screening/results/g1_<case>_1.0.json);
Fig. 5  the margin law (paper3_ac_screening/results/margin_<case>.json);
Fig. 6  one screened-out pair: error bars and the AC solution, and the box map
        (paper3_ac_screening/results/example_pair_case118.json, paper3_ac_screening/scripts/h18_example_pair.py).
"""
import glob
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "figures")
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # reference categorical slots 1-4
INK, MUTED, GRID = "#222222", "#6b6b6b", "#dddddd"

plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.linewidth": 0.6, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "legend.frameon": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})

NETS = [("case24_ieee_rts", "RTS-24"), ("case30", "IEEE 30"), ("case39", "IEEE 39"), ("case57", "IEEE 57"),
        ("case89pegase", "PEG. 89"), ("case118", "IEEE 118"), ("case_illinois200", "ACT. 200"),
        ("case300", "IEEE 300"), ("case1354pegase", "PEG. 1354"), ("case_ACTIVSg2000", "ACT. 2000"),
        ("case2869pegase", "PEG. 2869")]


def sweep_file(case):
    (f,) = [g for g in glob.glob(os.path.join(DATA, f"g6_soundness_{case}_*_h17.json"))
            if os.path.basename(g)[13:].split("_vdiff")[0].split("_direct")[0] == case]
    return f


def fig_coverage():
    """(a) share of pairs bounded per network at three loads; (b) worst error / bound over all conditions, 100% = broken bound."""
    LOADS = ((0.8, "o", "white", "80% load"), (1.0, "o", BLUE, "100% load"), (1.2, "s", "#0d366b", "120% load"))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(3.5, 2.2), sharey=True, gridspec_kw={"wspace": 0.2, "width_ratios": [1.15, 1]})
    n = len(NETS)
    for r, (case, _) in enumerate(NETS):
        y = n - 1 - r
        cells = [c for c in json.load(open(sweep_file(case)))["cells"] if "covered" in c]
        base = {c["lam"]: 100 * c["covered"] for c in cells if c["op"] is None}
        lo, hi = (100 * f(c["covered"] for c in cells) for f in (min, max))
        assert (lo, hi) == (base[1.2], base[0.8])            # the other conditions lie between these two loads
        ax.plot([lo, hi], [y, y], color="#9ec5f4", lw=2.4, zorder=1)
        for lam, mk, fc, _ in LOADS:
            ax.plot(base[lam], y, mk, ms=4.2, mfc=fc, mec="white" if fc == BLUE else "#0d366b", mew=0.8 if fc == "white" else 0.3, zorder=3)
        w = 100 * max(c["worst_ratio"] for c in cells)
        bx.barh(y, w, height=0.6, color=BLUE, zorder=2)
        bx.text(w - 3, y, f"{w:.0f}%", ha="right", va="center", color="white", fontsize=6.3, zorder=4)
    bx.axvspan(100, 135, color="#fbe3e3", zorder=0, lw=0)
    bx.axvline(100, color="#e34948", lw=1.1, zorder=3)
    bx.text(118.5, (n - 1) / 2, "bound would be wrong", rotation=90, ha="center", va="center", color="#a32a2a", fontsize=6.8)
    ax.set_yticks(range(n))
    ax.set_yticklabels([lbl for _, lbl in NETS][::-1])
    ax.set_xlim(0, 100)
    bx.set_xlim(0, 135)
    ax.set_xticks([0, 25, 50, 75, 100])
    bx.set_xticks([0, 50, 100])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_title("(a) How many pairs\nget a bound?", fontsize=7.5, color=INK, pad=3)
    bx.set_title("(b) Is the bound\never exceeded?", fontsize=7.5, color=INK, pad=3)
    ax.set_xlabel("pairs bounded (%)")
    bx.set_xlabel("worst error / bound (%)")
    for a in (ax, bx):
        tidy(a, "x")
        a.tick_params(axis="y", length=0)
    h = [plt.Line2D([], [], ls="", marker=mk, ms=4.2, mfc=fc, mec="#0d366b", mew=0.8 if fc == "white" else 0.3, label=lbl)
         for _, mk, fc, lbl in LOADS]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=3, handletextpad=0.1, columnspacing=1.0, fontsize=6.8)
    fig.savefig(os.path.join(OUT, "fig_coverage.pdf"))
    plt.close(fig)


def example():
    return json.load(open(os.path.join(DATA, "example_pair_case118.json")))


def fig_errorbars():
    """Error of the linear prediction at each load bus: guaranteed bound (bar) and the actual AC error (dot)."""
    d = example()
    v = {k: np.array(d[k]) for k in ("bus", "v_lin", "radius", "v_ac")}
    o = np.argsort(-v["radius"])[:12]
    x = np.arange(len(o))
    r, e = 1e3 * v["radius"][o], 1e3 * (v["v_ac"] - v["v_lin"])[o]
    fig, ax = plt.subplots(figsize=(3.5, 1.85))
    ax.bar(x, 2 * r, bottom=-r, width=0.56, color="#cfe0f7", edgecolor=BLUE, linewidth=0.8, zorder=2,
           label="guaranteed bound on the error")
    ax.axhline(0, color=INK, lw=0.6, zorder=1)
    ax.plot(x, e, "D", ms=3.6, color=ORANGE, mec="white", mew=0.4, zorder=4, label="actual error (AC $-$ linear)")
    ax.set_xticks(x)
    ax.set_xticklabels(v["bus"][o])
    ax.set_xlabel("Load bus (12 of 64 with the widest bounds)")
    ax.set_ylabel("Voltage error\n($10^{-3}$ p.u.)")
    ax.set_xlim(-0.6, len(o) - 0.4)
    ax.set_ylim(-1.08 * r.max(), 1.08 * r.max())
    tidy(ax, "y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.8, handletextpad=0.4, columnspacing=1.2)
    fig.savefig(os.path.join(OUT, "fig_errorbars.pdf"))
    plt.close(fig)


def fig_boxmap():
    """Lemma 1 in two edge coordinates, drawn to scale for a quadratic remainder (not network data).

    T(y) = y^L + G R(y) with R quadratic. The box |y| <= t is mapped to the curved region; the image lies in the
    error box y^L +- G Rhat(t), and a + G Rhat(t) < t in each coordinate puts that box inside |y| <= t.
    """
    t = np.array([1.0, 1.0])
    yL = np.array([0.15, -0.1])
    G = np.array([[0.7, 0.15], [-0.1, 0.65]])

    def R(y1, y2):
        return np.array([0.6 * y1 ** 2 - 0.3 * y2 ** 2, 0.5 * y1 * y2 + 0.25 * y2 ** 2])

    def T(y1, y2):
        r = R(y1, y2)
        return yL[:, None] + G @ r.reshape(2, -1)

    Rhat = np.array([0.6 * t[0] ** 2 + 0.3 * t[1] ** 2, 0.5 * t[0] * t[1] + 0.25 * t[1] ** 2])
    eb = np.abs(G) @ Rhat
    a = np.abs(yL)
    assert np.all(a + eb < t)
    y = np.zeros(2)
    for _ in range(300):
        y = T(*y)[:, 0]
    s = np.linspace(-1, 1, 241)
    one = np.ones_like(s)
    edge = np.c_[np.r_[s, one, s[::-1], -one], np.r_[-one, s, one, s[::-1]]].T * t[:, None]
    img = T(*edge)
    fig, ax = plt.subplots(figsize=(3.5, 1.8))
    fig.subplots_adjust(left=0.08, right=0.56, bottom=0.17, top=0.97)
    ax.add_patch(plt.Rectangle(-t, *(2 * t), fc="#eef4fc", ec=BLUE, lw=1.2, label=r"box $|y|\leq t$"))
    ax.fill(*img, fc="#fbd9cb", ec=ORANGE, lw=1.0, alpha=0.85, label="image of the box")
    ax.add_patch(plt.Rectangle(yL - eb, *(2 * eb), fill=False, ec=INK, lw=0.8, ls=(0, (3, 2)),
                               label=r"$y^L_p\pm G\,\hat R_B(t)$"))
    ax.plot(0, 0, "+", color=MUTED, ms=6, mew=0.9, label=r"base point $y=0$")
    ax.plot(*yL, "o", color=BLUE, ms=2.6, zorder=5, label=r"linear prediction $y^L_p$")
    ax.plot(*y, "*", mfc="none", mec=INK, ms=9, mew=0.7, zorder=4, label="AC solution (fixed point)")
    # dimension bar above the error box: a_1 + (G Rhat)_1 < t_1
    yb = t[1] - 0.3
    for x0, x1, col, lab in ((0, a[0], BLUE, r"$a_1$"), (a[0], a[0] + eb[0], INK, r"$(G\hat R_B)_1$")):
        ax.annotate("", (x1, yb), (x0, yb), arrowprops=dict(arrowstyle="<->", color=col, lw=0.7, mutation_scale=5,
                                                            shrinkA=0, shrinkB=0), annotation_clip=False)
        ax.text((x0 + x1) / 2, yb + 0.05, lab, color=col, ha="center", va="bottom", fontsize=6.3)
    ax.plot([a[0] + eb[0], t[0]], [yb, yb], color=MUTED, lw=0.6, ls=":", clip_on=False)
    
    for x in (0, t[0]):
        ax.plot([x, x], [yb - 0.04, yb + 0.04], color=MUTED, lw=0.6, clip_on=False)
    ax.set_xticks([-t[0], 0, t[0]], [r"$-t_1$", "0", r"$t_1$"])
    ax.set_yticks([-t[1], 0, t[1]], [r"$-t_2$", "0", r"$t_2$"])
    ax.set_xlabel(r"edge coordinate $y_1$", labelpad=1)
    ax.set_ylabel(r"$y_2$", labelpad=1)
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.12, 1.12)
    ax.set_aspect("equal")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="center left", bbox_to_anchor=(1.04, 0.5), fontsize=6.5, handlelength=1.6, labelspacing=0.7,
              borderaxespad=0)
    fig.savefig(os.path.join(OUT, "fig_boxmap.pdf"))
    plt.close(fig)


CASES4 = [("case118", "IEEE 118", BLUE, "o"), ("case_illinois200", "ACTIVSg200", ORANGE, "s"),
          ("case1354pegase", "PEGASE 1354", AQUA, "^"), ("case2869pegase", "PEGASE 2869", YELLOW, "D")]


def spearman(a, b):
    ra, rb = (np.argsort(np.argsort(v)).astype(float) for v in (a, b))
    return float(np.corrcoef(ra, rb)[0, 1])


def tidy(a, axis="both"):
    a.grid(axis=axis, color=GRID, lw=0.5)
    a.set_axisbelow(True)
    for side in ("top", "right"):
        a.spines[side].set_visible(False)


CAP = 10.0


def fig_contraction():
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    for case, name, col, mk in CASES4:
        d = json.load(open(os.path.join(DATA, f"g1_{case}_1.0.json")))
        s, e = np.array(d["s_o"], float), np.array(d["e_ang_L"], float)
        ok = np.isfinite(s) & np.isfinite(e) & (s > 0) & (e > 0)
        rs = spearman(s[ok], e[ok])
        x = np.where(s[ok] > CAP, CAP * 2.2, s[ok])   # no contraction: drawn in a capped bin
        jit = np.where(s[ok] > CAP, np.random.default_rng(1).uniform(0.85, 1.18, ok.sum()), 1.0)
        ax.scatter(x * jit, e[ok], s=9, marker=mk, color=col, edgecolor="white", linewidth=0.3, alpha=0.9,
                   label=f"{name} ($r_s$ = {rs:.2f})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axvline(CAP * 1.25, color=MUTED, lw=0.6, ls=":")
    ax.text(CAP * 2.2, 2.2e-5, "$s_o>10$", ha="center", color=MUTED, fontsize=6.5)
    ax.set_xlim(2e-5, CAP * 4.5)
    ax.set_xlabel("Outage contraction factor $s_o$ (no AC solve)")
    ax.set_ylabel("Linear-model angle error\n(from the AC solve, rad)")
    tidy(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.1, columnspacing=0.8, fontsize=6.5)
    fig.savefig(os.path.join(OUT, "fig_contraction.pdf"))
    plt.close(fig)


def fig_margin():
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.75))
    ax = axs[0]
    for case, name, col, mk in CASES4:
        rows = json.load(open(os.path.join(DATA, f"margin_{case}.json")))
        x = np.array([r["gc_over_u"] * r["u_cond_abs"] for r in rows])
        y = np.array([r["eps0"] for r in rows])
        ax.loglog(x, y, mk, color=col, ms=3.5, mec="white", mew=0.4, label=name)
    xx = np.array([1.5e-11, 1.5e-8])
    ax.loglog(xx, xx, color=MUTED, lw=0.8, ls="--")
    ax.set_xlabel(r"$\gamma_{d+16}\,\mathrm{cond}_{\rm abs}(J)$")
    ax.set_ylabel(r"Proved base defect $\varepsilon_0$")
    ax.text(0.97, 0.04, "(a)", transform=ax.transAxes, ha="right", color=INK)
    ax = axs[1]
    for case, name, col, mk in CASES4[:3]:
        rows = json.load(open(os.path.join(DATA, f"margin_{case}.json")))
        fl = np.concatenate([r.get("cim_floor", []) for r in rows])
        rg = np.concatenate([r.get("cim_rad", []) for r in rows])
        fo = np.concatenate([r.get("cim_rad_float", []) for r in rows])
        ax.loglog(fl, rg, mk, color=col, ms=3, mec="white", mew=0.3)
        ax.loglog(fl, fo, "x", color=col, ms=3, alpha=0.7)
    xx = np.array([1e-11, 3e-8])
    ax.loglog(xx, xx, color=MUTED, lw=0.8, ls="--")
    ax.set_xlabel("Predicted floor (p.u.)")
    ax.set_ylabel("Chord radius (p.u.)")
    ax.text(0.97, 0.04, "(b)", transform=ax.transAxes, ha="right", color=INK)
    for a in axs:
        tidy(a)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=4,
               handletextpad=0.1, columnspacing=0.8, fontsize=6.5)
    fig.savefig(os.path.join(OUT, "fig_margin.pdf"))
    plt.close(fig)


def fig_forms():
    data = json.load(open(os.path.join(DATA, "figdata.json")))
    keys = [("terminal", "the two end\nvoltages"), ("diff", "one voltage and\nthe difference"),
            ("terminal+diff", "the smaller,\nbranch by branch")]
    fig, ax = plt.subplots(figsize=(3.5, 1.75))
    for i, (case, name, col, hatch) in enumerate([("case118", "IEEE 118", BLUE, ""),
                                                  ("case_illinois200", "ACTIVSg200", ORANGE, "////")]):
        vals = [100 * data[case][k] for k, _ in keys]
        xs = np.arange(3) + (i - 0.5) * 0.36
        ax.bar(xs, vals, width=0.33, color=col, hatch=hatch, edgecolor="white", linewidth=0.8, label=name)
        for x, v in zip(xs, vals):
            ax.text(x, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels([lbl for _, lbl in keys])
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Single outages for which\nthe test succeeds (%)")
    ax.set_xlabel("Branch nonlinearity bounded in terms of")
    tidy(ax, "y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.savefig(os.path.join(OUT, "fig_forms.pdf"))
    plt.close(fig)


RUNS = [("case118", "1.0", "IEEE 118, $\\lambda$ 1.0"), ("case118", "0.8", "IEEE 118, $\\lambda$ 0.8"),
        ("case118", "1.2", "IEEE 118, $\\lambda$ 1.2"), ("case_illinois200", "1.0", "ACTIVSg200"),
        ("case300", "1.0", "IEEE 300"), ("case1354pegase", "1.0", "PEGASE 1354$^*$")]


def fig_wallclock():
    fig, ax = plt.subplots(figsize=(3.5, 1.75))
    labels = []
    for y, (case, lam, label) in enumerate(RUNS):
        d = json.load(open(os.path.join(DATA, f"h9_endtoend_{case}_{lam}_h19_thermal.json")))
        p = {q["pipe"]: q for q in d["pipelines"]}["direct+th"]       # voltage and thermal criteria
        pv = {q["pipe"]: q for q in d["pipelines"]}["direct"]         # voltage criteria only
        b = p["brute"]
        parts = [p["setup"] / b, (p["total"] - p["setup"] - p["newton_left"]) / b, p["newton_left"] / b]
        left = 0.0
        for v, col, hatch, name in zip(parts, (ORANGE, BLUE, AQUA), ("////", "", "...."),
                                       ("setup", "screening", "Newton, pairs left")):
            ax.barh(len(RUNS) - 1 - y, v, left=left, height=0.62, color=col, hatch=hatch, edgecolor="white",
                    linewidth=0.8, label=name if y == 0 else None)
            left += v
        ax.text(left + 0.02, len(RUNS) - 1 - y, f"{b / p['total']:.2f}$\\times$", va="center", color=INK)
        ax.text(1.66, len(RUNS) - 1 - y, f"{pv['brute'] / pv['total']:.2f}$\\times$", va="center", ha="right",
                color=MUTED)
        labels.append(label)
    ax.axvline(1.0, color=INK, lw=0.8)
    ax.text(1.0, len(RUNS) - 0.35, "brute force ", color=INK, va="bottom", ha="right")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks(range(len(RUNS)))
    ax.set_yticklabels(labels[::-1])
    ax.text(1.66, len(RUNS) - 0.35, "voltage only", color=MUTED, va="bottom", ha="right")
    ax.set_xlim(0, 1.66)
    ax.set_xlabel("Time as a fraction of brute force (one core)")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.32), ncol=3, handlelength=1.2, columnspacing=0.6)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "fig_wallclock.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_coverage()
    fig_wallclock()
    fig_contraction()
    fig_margin()
    fig_forms()
    fig_errorbars()
    fig_boxmap()
    print("wrote", OUT)
