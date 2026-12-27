import json
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.nonlinear.cim import CIM

lam = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
cm = CIM(lam)
d = np.load(f"paper1_linear_bounding_sets/results/ac_loads_{lam}.npz"); K, J = d["K"].astype(int), d["J"].astype(int); Vac = d["Vm"].astype(float)
nv = cm.nv
t = time.time()
OK, RHO, SPEC = [], [], []
for a in range(0, len(K), 100):
    k, j = K[a:a+100], J[a:a+100]
    dl, M = cm.pair_delta(k, j)
    ok, rho, spec = cm.enclose(k, j, dl, M)
    OK.append(ok); RHO.append(rho[:, :nv]); SPEC.append(spec)
OK, RHO, SPEC = np.concatenate(OK), np.concatenate(RHO), np.concatenate(SPEC)
print(f"lam={lam}: enclosure time {time.time()-t:.0f}s; certified {OK.sum()} of {len(K)} ({OK.mean():.1%})")
dl, _ = cm.pair_delta(K, J)
Vl = np.abs(cm.V[cm.nsb][None] + dl[:, :nv] + 1j * dl[:, nv:2*nv])
act = np.abs(Vac[:, cm.nsb] - Vl)
has = ~np.isnan(Vac).any(1)
m = OK & has
viol = (act[m] > RHO[m] * (1 + 1e-9) + 1e-9).sum()
print("containment violations (must be 0):", viol, "over", m.sum() * nv, "bus checks")
print("certified pairs without AC solution:", int((OK & ~has).sum()), "| uncertified pairs with AC solution:", int((~OK & has).sum()))
# tightness: worst-bus radius vs worst-bus actual error (|V| proxy)
r_ = RHO[m].max(1); e_ = act[m].max(1)
q = r_ / np.maximum(e_, 1e-12)
print("max-bus radius (pu): median", np.median(r_), "p90", np.quantile(r_, .9), "max", r_.max())
print("radius / actual |V| error (max bus): median", np.median(q), "p90", np.quantile(q, .9))
# vector error ratio on a sample via full Newton
rng = np.random.default_rng(0); idx = rng.choice(np.flatnonzero(m), 200, replace=False)
xb = cm.xb(); rr = []
for n in idx:
    Y2 = cm.c.ybus((K[n], J[n]))[0].toarray()
    x, conv = cm.newton(xb + dl[n], Y2)
    if not conv: continue
    eps = x - xb - dl[n]; ev = np.hypot(eps[:nv], eps[nv:2*nv])
    assert np.all(ev <= RHO[n] * (1 + 1e-9) + 1e-12), "vector containment failed"
    rr.append(RHO[n].max() / ev.max())
print("vector-error containment on 200 Newton solutions: OK; radius/actual (max bus) median", np.median(rr), "p90", np.quantile(rr, .9), "max", np.max(rr))
# the near-collapse pair 45-46 + 45-49
print("spectral bound quantiles", np.quantile(SPEC[OK], [.5, .9, 1]))
json.dump(dict(certified=int(OK.sum()), n=len(K), viol=int(viol), cert_no_ac=int((OK & ~has).sum()), uncert_ac=int((~OK & has).sum()),
               rad_med=float(np.median(r_)), ratio_med=float(np.median(q)), vec_ratio_med=float(np.median(rr))),
          open(f"paper3_ac_screening/results/enc_{lam}.json", "w"))
np.savez(f"paper3_ac_screening/results/enc_{lam}.npz", OK=OK, RHO=RHO)
