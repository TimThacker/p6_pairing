"""Theorem C4: a priori AC screening test and remainder bound from single-element quantities."""
import json
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.nonlinear.apriori import APriori
from p6bound.nonlinear.polar import Polar

lam = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
kw = dict(a.split("=") for a in sys.argv[2:])
kw = {k: float(v) for k, v in kw.items()}
p = Polar(lam)
t0 = time.time(); ap = APriori(p, **kw); t1 = time.time()
d = np.load(f"paper1_linear_bounding_sets/results/ac_loads_{lam}.npz"); K, J = d["K"].astype(int), d["J"].astype(int); Vac = d["Vm"].astype(float)
c = p.coupling(K, J)
ok, tau, bound = ap.pair(K, J, c)
t2 = time.time()
both = ap.light.any(0)[K] & ap.light.any(0)[J]
print(f"lam={lam} {kw}: setup {t1-t0:.0f}s, all pairs {t2-t1:.2f}s; light elements (any alpha) {ap.light.any(0).sum()}/{p.c.nl}; "
      f"pairs certified a priori {ok.sum()}/{len(K)} ({ok.mean():.1%}); of light-light pairs {ok[both].mean():.1%}")
rng = np.random.default_rng(0)
idx = rng.choice(np.flatnonzero(ok), min(1500, ok.sum()), replace=False)
okc, dL, yL, rho, _ = p.enclose(K[idx], J[idx])
has = ~np.isnan(Vac[idx]).any(1)
err = np.abs(Vac[idx][:, p.pq] - p.vm[p.pq][None] - dL[:, p.nth:])
viol = int((err[has] > bound[idx][has] + 2e-6).sum())
rb = bound[idx].max(1); rc = rho[:, p.vsl].max(1)
print(f"  sample {len(idx)}: AC containment violations {viol}; a priori bound (max bus) median {np.median(rb):.2e} p90 {np.quantile(rb, .9):.2e}; "
      f"ratio to per-pair C3 radius median {np.median(rb[okc] / rc[okc]):.2f} p90 {np.quantile(rb[okc] / rc[okc], .9):.2f}; "
      f"to true error median {np.median(rb[has] / np.maximum(err[has].max(1), 1e-7)):.1f}")
json.dump(dict(kw=kw, light=int(ap.light.any(0).sum()), n=len(K), certified=int(ok.sum()), viol=viol,
               bound_med=float(np.median(rb)), ratio_c3=float(np.median(rb[okc] / rc[okc]))),
          open(f"paper3_ac_screening/results/apriori_{lam}.json", "w"))
