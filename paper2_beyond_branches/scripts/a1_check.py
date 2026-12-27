import warnings

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.linear.dc import solve_flows
from p6bound.linear.search import setup

c = setup("case118")
D, H, Q, f, b = c["D"], c["H"], c["Q"], c["f"], c["b"]
nl, nb = c["nl"], c["nb"]
E = c["E"]
gb, pg, pmax = c["gbus"], c["pg"], c["pmax"]
G = len(gb)
print("gens", G, "nonbridge", len(E), "branches", nl)
P = c["A"].T @ f
print("P sum", P.sum(), "gen total", pg.sum())
alpha = pmax / pmax.sum()
def rvec(O):
    """injection change for losing generator set O with renormalized participation"""
    O = list(O)
    a = alpha.copy(); a[O] = 0; a /= a.sum()
    lost = pg[O].sum()
    r = np.zeros(nb)
    np.add.at(r, gb, lost * a)
    np.add.at(r, gb[O], -pg[O])
    return r
R1 = np.array([rvec([g]) for g in range(G)])          # G x nb
DF = R1 @ H.T                                          # G x nl : Delta f^g
# T-A1: pair formula (shift-then-remove) vs direct solve, random (g,b)
rng = np.random.default_rng(0)
err = 0
for _ in range(200):
    g = rng.integers(G); bb = rng.choice(E)
    direct = solve_flows(c, out=(bb,), P=P + R1[g])
    formula = f + DF[g] + D[:, bb] * (f[bb] + DF[g, bb]); formula[bb] = 0
    err = max(err, np.abs(direct - formula).max())
print("T-A1 GB pair formula max err", err)
err = 0
for _ in range(200):
    g1, g2 = rng.choice(G, 2, replace=False)
    direct = solve_flows(c, out=(), P=P + rvec([g1, g2]))
    beta = alpha
    a1 = alpha.copy(); a1[g1] = 0; a1 /= a1.sum()
    a2 = alpha.copy(); a2[g2] = 0; a2 /= a2.sum()
    e1 = np.zeros(G); e1[g2] = 1; e2 = np.zeros(G); e2[g1] = 1
    vec = (pg[g1] * beta[g2] * (a1 - e1) + pg[g2] * beta[g1] * (a2 - e2)) / (1 - beta[g1] - beta[g2])
    rb = np.zeros(nb); np.add.at(rb, gb, vec)
    formula = f + DF[g1] + DF[g2] + H @ rb
    err = max(err, np.abs(direct - formula).max())
print("T-A4 GG interaction formula max err", err)
# T-A3: cut-space budget
dPhi = c["dPhi"]; Pi_d = dPhi; Qd = 1 - dPhi
Y = DF / np.sqrt(b)[None, :]                           # y_g, G x nl
Eg = np.linalg.norm(Y, axis=1)
Lp = np.linalg.pinv(c["A"].T @ (b[:, None] * c["A"]))
Eg2 = np.sqrt(np.einsum('gi,ij,gj->g', R1, Lp, R1))
print("E_g two ways max rel err", np.abs(Eg - Eg2).max() / Eg.max())
tau = Y / (np.sqrt(np.maximum(Pi_d, 1e-300))[None, :] * Eg[:, None])
budget = (Pi_d[None, :] * tau ** 2).sum(1)
print("T-A3 budget identity max |sum-1|", np.abs(budget[Eg > 0] - 1).max())
for eps in (0.02, 0.05, 0.1):
    for delta in (0.05, 0.1):
        cnt = ((np.abs(tau[:, E]) > eps) & (Pi_d[E][None, :] >= delta)).sum(1)
        print(f"  eps={eps} delta={delta}: max strong per gen {cnt.max()} bound {1/(eps**2*delta):.0f}; total strong GB {((np.abs(tau[:,E])>eps)).sum()} of {G*len(E)}")
# T-A2: GB interaction identity and bound over all (g,b,m)
xi = c["xi"]
cosM = Q / np.sqrt(np.outer(Qd, Qd))
worst_ratio = 0; viol = 0; ident = 0
for g in range(G):
    inter = D[:, E] * DF[g, E][None, :]                # nl x |E|: Delta^x_m for (g,b)
    pred = xi[:, None] * np.abs(cosM[:, E]) * np.abs(tau[g, E])[None, :] * Eg[g] * np.sqrt(Pi_d[E] / Qd[E])[None, :]
    mask = np.ones_like(inter, bool); mask[E, np.arange(len(E))] = False
    ident = max(ident, np.abs(np.abs(inter) - pred)[mask].max())
print("T-A2 |interaction| = xi|c_mb||tau|E sqrt(Pi/Q) identity max err", ident)
g = 5
inter = D[:, E] * DF[g, E][None, :]
pred = xi[:, None] * np.abs(cosM[:, E]) * np.abs(tau[g, E])[None, :] * Eg[g] * np.sqrt(Pi_d[E] / Qd[E])[None, :]
print("sample", inter[10, :5], pred[10, :5], np.nanmax(np.abs(inter)), np.isnan(pred).sum())
mask = np.ones_like(inter, bool); mask[E, np.arange(len(E))] = False
d = np.abs(np.abs(inter) - pred)[mask]
print("max diff", np.nanmax(d), "rel", np.nanmax(d) / np.nanmax(np.abs(inter)))
