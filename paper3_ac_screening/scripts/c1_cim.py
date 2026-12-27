import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.nonlinear.cim import CIM

lam = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
cm = CIM(lam)
xb = cm.xb()
print("nvar", cm.nvar, "base mismatch", np.abs(cm.F(xb)).max())
# Jacobian check by finite differences
J = cm.jacobian(); h = 1e-7; rng = np.random.default_rng(0); v = rng.normal(size=cm.nvar)
fd = (cm.F(xb + h * v) - cm.F(xb - h * v)) / (2 * h)
print("Jacobian FD check", np.abs(fd - J @ v).max())
# symmetry of A: relative skew part
A = cm.A; print("||A - A^T|| / ||A||", np.linalg.norm(A - A.T) / np.linalg.norm(A))
# branch-term check: A_-o = jacobian with Y_-o
o = 7
Yo = cm.c.ybus((o,))[0].toarray()
Ao = cm.jacobian(Y=Yo)
r = cm.rank[o]
print("branch term check", np.abs(A - cm.U[o][:, :r] @ np.diag(cm.sig[o, :r]) @ cm.Vt[o][:, :r].T - Ao).max(),
      "released", np.abs(-cm.F(xb, Yo) - cm.U[o][:, :r] @ (cm.sig[o, :r] * cm.z[o, :r])).max())
d = np.load(f"paper1_linear_bounding_sets/results/ac_loads_{lam}.npz")
K, J = d["K"].astype(int), d["J"].astype(int)
Vm_ac = d["Vm"].astype(float)
t = time.time()
delta, M = cm.pair_delta(K, J)
print("pair solve all", len(K), "pairs", round(time.time() - t, 1), "s")
# direct check of a few pairs
for n in (0, 500, 9000):
    Y2 = cm.c.ybus((K[n], J[n]))[0].toarray()
    dd = np.linalg.solve(cm.jacobian(Y=Y2), -cm.F(xb, Y2))
    print("  Woodbury vs direct", np.abs(dd - delta[n]).max())
nv = cm.nv
Vlin = np.abs(cm.V[cm.nsb][None] + delta[:, :nv] + 1j * delta[:, nv:2 * nv])
pq = np.array([cm.ie[int(i)] for i in cm.c.pq])
pqb = np.array(cm.c.pq)
okac = ~np.isnan(Vm_ac).any(1)
err = np.abs(Vlin[:, pq] - Vm_ac[:, pqb])[okac]
print("CIM |V| error at PQ buses vs AC: median", np.median(err), "p99", np.quantile(err, .99), "max", err.max())
dV_ac = (Vm_ac[:, pqb] - np.abs(cm.V[pqb])[None])[okac]
dV_l = (Vlin[:, pq] - np.abs(cm.V[pqb])[None])[okac]
print("corr of dV with AC", np.corrcoef(dV_ac.ravel(), dV_l.ravel())[0, 1])
# violations vs AC
lo, hi = 0.95, 1.05
Vb = np.abs(cm.V[pqb]); clean = (Vb >= lo) & (Vb <= hi)
def viol_sets(Vm):
    out = {}
    for n_, i in enumerate(pqb):
        if not clean[n_]: continue
        if np.nanmin(Vm[:, n_]) < lo: out[(i, -1)] = 1
        if np.nanmax(Vm[:, n_]) > hi: out[(i, 1)] = 1
    return set(out)
A_ac = viol_sets(Vm_ac[okac][:, pqb]); A_l = viol_sets(Vlin[okac][:, pq])
print("AC-violated", len(A_ac), "CIM-violated", len(A_l), "missed", len(A_ac - A_l), "false", len(A_l - A_ac))
# two-sided coupling
cG = cm.coupling(K, J)
print("CIM two-sided coupling: median", np.median(cG), "p99", np.quantile(cG, .99), "max", cG.max(), "share >= 1", np.mean(cG >= 1))
np.savez(f"paper3_ac_screening/results/cim_{lam}.npz", delta=delta, cG=cG)
