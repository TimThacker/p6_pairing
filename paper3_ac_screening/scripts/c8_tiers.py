"""Tiered AC enclosure over all pairs: C2' -> bus-local refresh -> post-k base -> per-pair Newton."""
import json
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.nonlinear.cim import CIM

lam = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
cm = CIM(lam)
c2 = json.load(open(f"paper3_ac_screening/results/chord_{lam}_40.json"))
rf = json.load(open(f"paper3_ac_screening/results/refresh_{lam}_8.json"))
po = json.load(open(f"paper3_ac_screening/results/post_{lam}.json"))
d = np.load(f"paper1_linear_bounding_sets/results/ac_loads_{lam}.npz"); Vac = d["Vm"].astype(float)
pos = {(int(k), int(j)): n for n, (k, j) in enumerate(zip(d["K"], d["J"]))}
left = po["left"]
K = np.array([p[0] for p in left]); J = np.array([p[1] for p in left])
ok, x, rho = cm.enclose_newton(K, J)
nv = cm.nv; viol = 0
for i in np.flatnonzero(ok):
    va = Vac[pos[tuple(left[i])]]
    if not np.isnan(va).any():
        viol += int((np.abs(va[cm.nsb] - cm.vm(x[i])[cm.nsb]) > rho[i, :nv] + 2e-6).sum())
rest = [tuple(p) for p, o in zip(left, ok) if not o]
noac = [p for p in rest if np.isnan(Vac[pos[p]]).any()]
n = c2["n"]
tiers = [("C2' (base chord matrix)", c2["certified"]), ("bus-local refresh, <= 64 buses", rf["certified"]),
         ("post-k reference point", po["certified"]), ("per-pair factorization", int(ok.sum()))]
cum = 0
for name, v in tiers:
    cum += v
    print(f"  {name:34s} +{v:6d}  cumulative {cum:6d}/{n} ({cum / n:.3%})")
print(f"lam={lam}: uncertified {rest}; of these without stored AC solution {noac}; last-tier containment violations {viol}")
json.dump(dict(n=n, tiers=tiers, uncertified=rest, no_ac=noac, viol_last=viol), open(f"paper3_ac_screening/results/tiers_{lam}.json", "w"))
