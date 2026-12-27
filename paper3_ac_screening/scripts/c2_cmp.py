import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import scipy.sparse.linalg as spl

from p6bound.nonlinear.cim import CIM

lam = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
cm = CIM(lam); c = cm.c
d = np.load(f"paper1_linear_bounding_sets/results/ac_loads_{lam}.npz"); K, J = d["K"].astype(int), d["J"].astype(int); Vac = d["Vm"].astype(float)
nv = cm.nv
dl = np.load(f"paper3_ac_screening/results/cim_{lam}.npz")["delta"]
Vc = np.abs(cm.V)[None].repeat(len(K), 0); Vs = cm.V[cm.nsb]; Vc[:, cm.nsb] = np.abs(Vs)[None] + (Vs.real[None]*dl[:, :nv] + Vs.imag[None]*dl[:, nv:2*nv]) / np.abs(Vs)[None]
# power-mismatch one Newton step from base (paper's rev3 linearization)
xb = c.x_of(c.V0); Vp = np.zeros_like(Vc)
for n in range(len(K)):
    Y = c.ybus((K[n], J[n]))[0]
    try:
        dx = -spl.spsolve(c.J(Y, xb), c.F(Y, xb)); Vd = c.V_of(xb + dx) - c.V0; Vp[n] = np.abs(c.V0) + (c.V0.conj() * Vd).real / np.abs(c.V0)
    except Exception: Vp[n] = np.nan
pqb = np.array(c.pq); Vb = np.abs(c.V0[pqb]); clean = (Vb >= .95) & (Vb <= 1.05)
ok = ~np.isnan(Vac).any(1)
def flags(V):
    s = set()
    for n_, i in enumerate(pqb):
        if not clean[n_]: continue
        if np.nanmin(V[ok][:, i]) < .95: s.add((i, -1))
        if np.nanmax(V[ok][:, i]) > 1.05: s.add((i, 1))
    return s
A = flags(Vac)
for nm, V in (("CIM", Vc), ("PMM", Vp)):
    F = flags(V); dva = (Vac[ok][:, pqb] - Vb); dvm = (V[ok][:, pqb] - Vb)
    big = np.abs(dvm - dva).max(1); keep = big < np.quantile(big, .99)
    print(nm, "violated", len(F), "missed", sorted(A - F), "false", len(F - A), "corr", np.corrcoef(dva.ravel(), dvm.ravel())[0,1],
          "corr w/o worst 1% pairs", np.corrcoef(dva[keep].ravel(), dvm[keep].ravel())[0,1])
    worst = np.argsort(-big)[:5]; print("   worst pairs (k,j,maxerr):", [(int(K[ok][w]), int(J[ok][w]), round(float(big[w]),3)) for w in worst])
