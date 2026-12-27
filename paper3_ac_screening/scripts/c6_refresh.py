"""Theorem C2'': chord enclosure with a bus-local low-rank refresh, on the pairs C2' left not enclosed."""
import json
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.nonlinear.cim import CIM

lam = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
nref = int(sys.argv[2]) if len(sys.argv) > 2 else 8
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
cm = CIM(lam)
unc = json.load(open(f"paper3_ac_screening/results/chord_{lam}_40.json"))["unc"][:limit]
d = np.load(f"paper1_linear_bounding_sets/results/ac_loads_{lam}.npz"); Kall, Jall = d["K"].astype(int), d["J"].astype(int); Vac = d["Vm"].astype(float)
pos = {(int(k), int(j)): n for n, (k, j) in enumerate(zip(Kall, Jall))}
K = np.array([u[0] for u in unc]); J = np.array([u[1] for u in unc])
nv = cm.nv; t0 = time.time()
OK, RHO, X, SP, US = [], [], [], [], []
for a in range(0, len(K), 50):
    ok, x, rho, spec, used = cm.enclose_refresh(K[a:a+50], J[a:a+50], nref=nref)
    US.append(used); OK.append(ok); RHO.append(rho[:, :nv]); X.append(x); SP.append(spec)
OK, RHO, X, SP, US = map(np.concatenate, (OK, RHO, X, SP, US))
sizes = {int(v): int((US == v).sum()) for v in np.unique(US)}
rows = np.array([pos[(k, j)] for k, j in zip(K, J)])
has = ~np.isnan(Vac[rows]).any(1)
act = np.abs(Vac[rows][:, cm.nsb] - np.abs(X[:, :nv] + 1j * X[:, nv:2*nv]))
m = OK & has
viol = int((act[m] > RHO[m] + 2e-6).sum())
bad64 = 0
for n in np.flatnonzero(m)[:150]:
    xx, cv = cm.newton(X[n].copy(), cm.c.ybus((K[n], J[n]))[0].toarray(), tol=1e-13)
    if cv:
        bad64 += int((np.hypot(*(xx - X[n])[:2*nv].reshape(2, nv)) > RHO[n, :nv]).any())
print(f"lam={lam} nref={nref}: {time.time()-t0:.0f}s; newly certified {OK.sum()}/{len(K)} ({OK.mean():.1%}); "
      f"containment violations {viol} (float32), {bad64} (float64, {min(150, m.sum())} pairs); spec of rest: "
      f"median {np.median(SP[~OK]) if (~OK).any() else float('nan'):.2f}; refresh size -> pairs {sizes}")
left = [(int(k), int(j)) for k, j, o in zip(K, J, OK) if not o]
json.dump(dict(nref=nref, sizes=sizes, n=len(K), certified=int(OK.sum()), viol=viol, viol64=bad64, left=left),
          open(f"paper3_ac_screening/results/refresh_{lam}_{nref}.json", "w"))
