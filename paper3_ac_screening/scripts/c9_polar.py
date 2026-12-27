"""Theorem C3: edge-space (polar) enclosure from the linear prediction, all pairs; coupling; accuracy."""
import collections
import json
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.nonlinear.polar import Polar

lam = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
p = Polar(lam)
d = np.load(f"paper1_linear_bounding_sets/results/ac_loads_{lam}.npz"); K, J = d["K"].astype(int), d["J"].astype(int); Vac = d["Vm"].astype(float)
t0 = time.time()
OK, DV, RV, SP = [], [], [], []
for a in range(0, len(K), 100):
    ok, dL, yL, rho, spec = p.enclose(K[a:a+100], J[a:a+100])
    OK.append(ok); DV.append(dL[:, p.nth:]); RV.append(rho[:, p.vsl]); SP.append(spec)
OK, DV, RV, SP = map(np.concatenate, (OK, DV, RV, SP))
has = ~np.isnan(Vac).any(1)
err = np.abs(Vac[:, p.pq] - p.vm[p.pq][None] - DV)
m = OK & has
viol = int((err[m] > RV[m] + 2e-6).sum())
ratio = RV[m].max(1) / np.maximum(err[m].max(1), 1e-7)
cpl = p.coupling(K, J)
corr = np.corrcoef((Vac[has][:, p.pq] - p.vm[p.pq]).ravel(), DV[has].ravel())[0, 1]
# linear-model screening against AC on the paper's criteria (PQ buses, [0.95, 1.05])
lo, hi = 0.95, 1.05
vl = p.vm[p.pq][None] + DV
crit_ac = {(i, s) for i in range(p.npq) for s in (0, 1)
           if (s == 0 and np.nanmin(Vac[has][:, p.pq[i]]) < lo) or (s == 1 and np.nanmax(Vac[has][:, p.pq[i]]) > hi)}
crit_l = {(i, s) for i in range(p.npq) for s in (0, 1) if (s == 0 and vl[has][:, i].min() < lo) or (s == 1 and vl[has][:, i].max() > hi)}
cnt = collections.Counter(e for k, j, o in zip(K, J, OK) if not o for e in (k, j))
print(f"lam={lam}: {time.time()-t0:.0f}s; C3 certified {OK.sum()}/{len(K)} ({OK.mean():.2%}); certified w/o AC solution {int((OK & ~has).sum())}; "
      f"containment violations {viol}; radius (max bus) median {np.median(RV[m].max(1)):.2e} p99 {np.quantile(RV[m].max(1), .99):.2e}; "
      f"radius/true error median {np.median(ratio):.2f}")
print(f"  coupling (two-sided): median {np.median(cpl):.4f} p99 {np.quantile(cpl, .99):.3f} max {cpl.max():.3f}; >= 1: {(cpl >= 1).sum()}")
print(f"  polar linear model vs AC: corr dV {corr:.3f}; missed {len(crit_ac - crit_l)} false {len(crit_l - crit_ac)} (AC violated {len(crit_ac)})")
print("  elements most often in uncertified pairs:", cnt.most_common(8))
json.dump(dict(n=len(K), certified=int(OK.sum()), viol=viol, rad_med=float(np.median(RV[m].max(1))), ratio_med=float(np.median(ratio)),
               c_max=float(cpl.max()), corr=float(corr), missed=len(crit_ac - crit_l), false=len(crit_l - crit_ac),
               unc=[(int(k), int(j)) for k, j, o in zip(K, J, OK) if not o]), open(f"paper3_ac_screening/results/polar_{lam}.json", "w"))
