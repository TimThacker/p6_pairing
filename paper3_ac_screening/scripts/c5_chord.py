import json
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.nonlinear.cim import CIM

lam = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 6
cm = CIM(lam)
d = np.load(f"paper1_linear_bounding_sets/results/ac_loads_{lam}.npz"); K, J = d["K"].astype(int), d["J"].astype(int); Vac = d["Vm"].astype(float)
nv = cm.nv; t = time.time()
OK, RHO, XX = [], [], []
for a in range(0, len(K), 100):
    ok, x, rho, spec = cm.enclose_chord(K[a:a+100], J[a:a+100], steps=steps)
    OK.append(ok); RHO.append(rho[:, :nv]); XX.append(x)
OK, RHO, X = np.concatenate(OK), np.concatenate(RHO), np.concatenate(XX)
has = ~np.isnan(Vac).any(1)
Vx = np.abs(X[:, :nv] + 1j * X[:, nv:2*nv])
act = np.abs(Vac[:, cm.nsb] - Vx)
m = OK & has
viol = int((act[m] > RHO[m] + 2e-6).sum())   # stored AC voltages are float32
r_ = RHO[m].max(1)
print(f"lam={lam} steps={steps}: {time.time()-t:.0f}s; certified {OK.sum()}/{len(K)} ({OK.mean():.2%}); containment violations {viol}; "
      f"certified w/o AC solution {int((OK & ~has).sum())}; uncertified with AC {int((~OK & has).sum())}; no AC solution {int((~has).sum())}")
print("  radius (max bus, pu): median %.2e p99 %.2e max %.2e" % (np.median(r_), np.quantile(r_, .99), r_.max()))
unc = np.flatnonzero(~OK)
rng = np.random.default_rng(0); xb = cm.xb(); bad64 = 0; idx = rng.choice(np.flatnonzero(m), 150, replace=False)
for n in idx:
    xx, cv = cm.newton(X[n].copy(), cm.c.ybus((K[n], J[n]))[0].toarray(), tol=1e-13); xx2, cv2 = cm.newton(xb.copy(), cm.c.ybus((K[n], J[n]))[0].toarray(), tol=1e-13)
    if cv and cv2: print('    same solution from x_b and x^(m):', np.abs(xx-xx2).max() < 1e-9) if np.abs(xx-xx2).max() >= 1e-9 else None
    if cv:
        ev = np.hypot(*(xx - X[n])[:2*nv].reshape(2, nv)); exc = (ev - RHO[n]).max(); bad64 += int(exc > 0)
        if exc > 0: print('    excess', exc, 'radius', RHO[n].max())
print("  float64 containment on 150 independent Newton solutions from x_b: violations", bad64)
print("  uncertified pairs:", [(int(K[u]), int(J[u]), bool(has[u])) for u in unc[:20]])
json.dump(dict(certified=int(OK.sum()), n=len(K), viol=viol, unc=[(int(K[u]), int(J[u]), bool(has[u])) for u in unc], rad_med=float(np.median(r_)), rad_max=float(r_.max())),
          open(f"paper3_ac_screening/results/chord_{lam}_{steps}.json", "w"))
