import warnings

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.nonlinear.cim import CIM

cm = CIM(1.0)
d = np.load("paper1_linear_bounding_sets/results/ac_loads_1.0.npz"); K, J = d["K"].astype(int), d["J"].astype(int)
rng = np.random.default_rng(1); idx = rng.choice(len(K), 600, replace=False)
k, j = K[idx], J[idx]; nv = cm.nv
dl, M = cm.pair_delta(k, j)
ok, rho, spec = cm.enclose(k, j, dl, M)
a = np.concatenate([np.hypot(dl[:, :nv], dl[:, nv:2*nv]), np.abs(dl[:, 2*nv:])], 1)
fin = np.isfinite(rho).all(1)
print("certified", ok.mean(), "| finite rho", fin.mean(), "| spec<1 among finite", (spec[fin] < 1).mean())
print("rho max among finite: quantiles", np.quantile(rho[fin].max(1), [.5, .9, .99]))
for lo, hi in ((0, .02), (.02, .05), (.05, .1), (.1, .2), (.2, 9)):
    s = (a[:, :nv].max(1) >= lo) & (a[:, :nv].max(1) < hi)
    print(f"max |dV| in [{lo},{hi}): n={s.sum()}, certified {ok[s].mean() if s.any() else np.nan:.2f}")
aQ = a[:, nv:].max(1)
for lo, hi in ((0, .1), (.1, .3), (.3, 1), (1, 99)):
    s = (aQ >= lo) & (aQ < hi)
    print(f"max |dQ_pv| in [{lo},{hi}): n={s.sum()}, certified {ok[s].mean() if s.any() else np.nan:.2f}")
