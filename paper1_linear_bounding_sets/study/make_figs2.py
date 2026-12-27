import json, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "lines.linewidth": 1.2, "lines.markersize": 4, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "axes.spines.top": False, "axes.spines.right": False, "grid.linewidth": 0.4, "grid.color": "#dddddd"})
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK = "#333333"
CASES = [("case118", "IEEE 118", BLUE, "o"), ("case_illinois200", "ACTIVSg200", ORANGE, "s"),
         ("case1354pegase", "PEGASE 1354", AQUA, "^"), ("case2869pegase", "PEGASE 2869", YELLOW, "D")]
OUT = "/home/user/paper/figures/"
W1 = 3.45

R = {}
for name, *_ in CASES:
    try:
        R[name] = json.load(open(f"/home/user/study/results_{name}.json"))
    except FileNotFoundError:
        pass
EPS0 = 0.02
LAM0 = 0.8


def runs(name, eps=None, lam=None):
    out = R[name]["runs"]
    if eps is not None:
        out = [r for r in out if abs(r["eps"] - eps) < 1e-12]
    if lam is not None:
        out = [r for r in out if abs(r["lam"] - lam) < 1e-12]
    return out


def brute_count(name):
    info = R[name]
    return (info["pairs"] - info["island_pairs"]) * info["branches"]


# ---------- Fig: reduction factor vs loading ----------
# Fixed layout (no tight bbox): the legend sits in a band reserved above the
# axes, so no PDF viewer or LaTeX crop can clip it.
fig = plt.figure(figsize=(W1, 2.45))
ax = fig.add_axes([0.20, 0.17, 0.77, 0.645])
for name, lab, col, mk in CASES:
    if name not in R: continue
    rr = sorted(runs(name, eps=EPS0), key=lambda r: r["lam"])
    lam = [r["lam"] for r in rr]
    ev = np.array([r["evals_weak"] + r["evals_strong"] for r in rr])
    ax.plot(lam, brute_count(name) / ev, marker=mk, color=col, label=lab)
ax.set_yscale("log")
ax.set_xlabel(r"Loading factor $\lambda$")
ax.set_ylabel("Brute-force evaluations /\nsearch evaluations")
ax.grid(True, which="major")
fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.585, 0.97),
           ncol=2, frameon=False, fontsize=7.5, handlelength=2.2, columnspacing=2.0,
           borderaxespad=0.0, borderpad=0.2)
fig.savefig(OUT + "fig_reduction.pdf", bbox_inches=None); plt.close(fig)

# ---------- Fig: epsilon sweep ----------
fig, ax = plt.subplots(figsize=(W1, 2.1))
for name, lab, col, mk in CASES:
    if name not in R: continue
    rr = sorted(runs(name, lam=LAM0), key=lambda r: r["eps"])
    eps = [r["eps"] for r in rr]
    tot = np.array([(r["evals_weak"] + r["evals_strong"]) / max(r["searched"], 1) for r in rr])
    ax.plot(eps, tot, marker=mk, color=col, label=lab)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"Coupling parameter $\varepsilon$")
ax.set_ylabel("Evaluations per searched\ncriterion")
ax.grid(True, which="major")
ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.savefig(OUT + "fig_eps.pdf"); plt.close(fig)

# ---------- Fig: residual tightness ----------
# Fixed layout: the legend sits in a band above the axes so it never covers
# the scatter or the bound curves.
fig = plt.figure(figsize=(W1, 2.75))
ax = fig.add_axes([0.20, 0.155, 0.77, 0.625])
for name, lab, col, mk in CASES:
    fn = f"/home/user/study/resid_l2_{name}.json"
    if not os.path.exists(fn): continue
    s = json.load(open(fn))
    x, y = np.array(s["x"]), np.array(s["y"])
    keep = y > 0
    ax.scatter(x[keep], y[keep], s=3, color=col, alpha=0.45, linewidths=0, label=lab, rasterized=True)
cgrid = np.logspace(-4, np.log10(0.95), 300)
ax.plot(cgrid, cgrid / np.sqrt(1 - cgrid), color=INK, lw=1.0, label=r"bound $|c|/\sqrt{1-|c|}$")
ax.plot(cgrid, cgrid / (1 - cgrid), color=INK, lw=0.8, ls=":", label=r"weaker constant $|c|/(1-|c|)$")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(1e-4, 1); ax.set_ylim(1e-7, 30)
ax.set_xlabel(r"Pair cosine $|c_{kj}|$")
ax.set_ylabel(r"$|\Delta^{\times}_{kj,m}|\,/\,\xi_m\|(S_k,S_j)\|$")
h, l = ax.get_legend_handles_labels()
order = [0, 1, 4, 2, 3, 5] if len(h) == 6 else list(range(len(h)))
h, l = [h[i] for i in order], [l[i] for i in order]
fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.56, 0.985), ncol=2, frameon=False,
           fontsize=7, markerscale=3, handlelength=2.2, columnspacing=1.6,
           borderaxespad=0.0, borderpad=0.2)
fig.savefig(OUT + "fig_residual.pdf", dpi=300, bbox_inches=None); plt.close(fig)

# ---------- Fig: work bound vs actual ----------
import os
fig, ax = plt.subplots(figsize=(W1, 2.3))
for name, lab, col, mk in CASES:
    fn = f"/home/user/study/work_{name}_0.1.json"
    if not os.path.exists(fn): continue
    P = np.array(json.load(open(fn)), dtype=float)
    act = P[:, 2]
    ax.scatter(P[:, 7] + 1, act + 1, s=7, color=col, marker=mk, alpha=0.7, linewidths=0, label=lab + " (count)")
    ok = P[:, 4] >= 0
    ax.scatter(P[ok, 4] + 1, act[ok] + 1, s=7, facecolors="none", edgecolors=col, marker=mk, linewidths=0.5, alpha=0.6)
lim = [1, 1e12]
ax.plot(lim, lim, color=INK, lw=0.8)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.7, 1e12); ax.set_ylim(0.7, 3e6)
ax.set_xlabel("A priori bound on weak evaluations + 1")
ax.set_ylabel("Weak pairs evaluated + 1")
ax.legend(frameon=False, loc="upper right", markerscale=1.5, fontsize=6.5)
fig.savefig(OUT + "fig_work.pdf", dpi=300); plt.close(fig)

# ---------- Fig: redispatch witnesses ----------
fig, axs = plt.subplots(2, 2, figsize=(W1, 3.2), sharex=True)
lams = ["0.8", "0.9", "1.0"]
cols = [BLUE, ORANGE, AQUA]
for row, tag in enumerate(["", "_shed"]):
    for ai, (st, title) in enumerate([("pass_rd", "Secured by adjustment"), ("fail", "Fails with adjustment")]):
        ax = axs[row, ai]
        width = 0.26
        for li, (l, col) in enumerate(zip(lams, cols)):
            rr = json.load(open(f"/home/user/study/redispatch_{l}{tag}.json"))["results"]
            w = [r["witness_j"] for r in rr if r["status"] == st]
            xs = np.arange(1, 9)
            cnt = [sum(1 for v in w if v == x) for x in xs]
            ax.bar(xs + (li - 1) * width, cnt, width=width * 0.92, color=col, label=rf"$\lambda={l}$")
        if row == 0:
            ax.set_title(title, fontsize=7.5)
        ax.set_xticks(range(1, 9))
        ax.grid(True, axis="y")
    axs[row, 0].set_ylabel(("Redispatch only" if row == 0 else "With load shed") + "\nfirst contingencies", fontsize=7)
fig.supxlabel("Second contingencies in the witness set", fontsize=8, y=-0.02)
axs[0, 1].legend(frameon=False, loc="upper right")
fig.savefig(OUT + "fig_redispatch.pdf"); plt.close(fig)
print("figures written")
