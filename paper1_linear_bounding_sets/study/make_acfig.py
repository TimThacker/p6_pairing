import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
exec(open("make_figs.py").read().split("CASES =")[0])   # shared style
BLUE, ORANGE = "#2a78d6", "#eb6834"
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3))
ax = axs[0]
for lam, col, mk in (("0.8", BLUE, "o"), ("1.0", ORANGE, "s")):
    d = json.load(open(f"ac_summary_{lam}.json"))
    a = np.array(d["fig_t_err"])
    ax.scatter(a[:, 1], a[:, 0], s=3, color=col, alpha=0.5, linewidths=0, label=rf"$\lambda={lam}$", rasterized=True)
g = np.logspace(-7, -1.5, 10)
ax.plot(g, g, color="#333333", lw=0.8); ax.plot(g, 2 * g, color="#333333", lw=0.8, ls="--")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(2e-7, 3e-2); ax.set_ylim(2e-7, 6e-2)
ax.set_xlabel(r"Actual error $\|x^*-x_c\|_2$ (p.u.)"); ax.set_ylabel(r"Certified radius $t^*$ (p.u.)")
ax.legend(frameon=False, markerscale=3, loc="upper left"); ax.grid(True)
ax.set_title("(a) Kantorovich radius versus actual error", fontsize=7.5)
ax = axs[1]
for lam, col, mk in (("0.8", BLUE, "o"), ("1.0", ORANGE, "s")):
    d = json.load(open(f"ac_summary_{lam}.json"))
    v = np.array(d["fig_viol"])
    o = np.argsort(-v[:, 1])
    ax.scatter(v[o, 1], v[o, 2], s=7, color=col, marker=mk, alpha=0.75, linewidths=0, label=rf"$\lambda={lam}$")
ax.axhline(1, color="#333333", lw=0.8)
ax.set_xlabel("AC worst loading over all pairs (p.u. of rating)")
ax.set_ylabel("AC loading at DC worst pair /\nAC worst loading")
ax.legend(frameon=False, loc="lower right"); ax.grid(True)
ax.set_title("(b) DC-selected pairs evaluated in AC", fontsize=7.5)
fig.tight_layout(w_pad=1.5)
fig.savefig("/home/user/paper/figures/fig_ac.pdf", dpi=300)
print("ok")
