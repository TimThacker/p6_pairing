"""Theorem C2'' from the post-k reference point, on the pairs left after the bus-local refresh."""
import collections
import json
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.nonlinear.cim import CIM

lam = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
cm = CIM(lam)
left = json.load(open(f"paper3_ac_screening/results/refresh_{lam}_8.json"))["left"]
d = np.load(f"paper1_linear_bounding_sets/results/ac_loads_{lam}.npz"); Vac = d["Vm"].astype(float)
pos = {(int(k), int(j)): n for n, (k, j) in enumerate(zip(d["K"], d["J"]))}
nv = cm.nv; t0 = time.time()
# the post-k base is the element of the pair with the larger single-outage deviation
dev = {}
for e in sorted({e for p in left for e in p}):
    dev[e] = cm.post_base(e)
size = {e: (np.abs(b[0] - cm.xb()).max() if b[2] else np.inf) for e, b in dev.items()}
groups = collections.defaultdict(list)
for k, j in left:
    a, b = (k, j) if size[k] >= size[j] else (j, k)
    groups[a].append((b, (k, j)))
ok_all, viol, bad64, still, sizes = 0, 0, 0, [], collections.Counter()
for k, lst in groups.items():
    J = np.array([b for b, _ in lst])
    ok, x, rho, spec, used = cm.enclose_post(k, J, base=dev[k])
    for i, (_, p) in enumerate(lst):
        sizes[int(used[i])] += 1
        if not ok[i]:
            still.append(p); continue
        ok_all += 1
        va = Vac[pos[p]]
        if not np.isnan(va).any():
            viol += int((np.abs(va[cm.nsb] - np.abs(x[i, :nv] + 1j * x[i, nv:2*nv])) > rho[i, :nv] + 2e-6).sum())
        xx, cv = cm.newton(x[i].copy(), Ys := cm.c.ybus(p)[0].toarray(), tol=1e-13)
        if cv:
            bad64 += int((np.hypot(*(xx - x[i])[:2*nv].reshape(2, nv)) > rho[i, :nv]).any())
print(f"lam={lam}: {time.time()-t0:.0f}s; post-k base certified {ok_all}/{len(left)}; containment violations "
      f"{viol} (float32), {bad64} (float64); refresh size -> pairs {dict(sizes)}; still uncertified {still}")
json.dump(dict(n=len(left), certified=ok_all, viol=viol, viol64=bad64, sizes={int(a): b for a, b in sizes.items()}, left=still),
          open(f"paper3_ac_screening/results/post_{lam}.json", "w"))
