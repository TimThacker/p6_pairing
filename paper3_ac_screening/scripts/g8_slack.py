"""Where the C4 pair test loses the remaining self-screening pairs: the Woodbury bound on G_p, or the expansion.

    uv run python paper3_ac_screening/scripts/g8_slack.py case_illinois200 [form=vdiff] [n=2000] [n_fail=200] [seed=0]

On a sample of self-screening pairs that fail the frozen exact test (``ACVoltageSearch.APRIORI[1]``),
rerun the pair test with the componentwise bound ``M(V)`` on ``G_p V`` replaced by

* ``exact``: ``|E J_p^-1| V`` from the dense pair inverse (diagnostic only; not a test);
* ceiling: the share of pairs that Theorem C3 encloses on the pair's own Jacobian.

* ``capinv``: the capacitance-block bound ``G0 + (zeta_k eta_k + zeta_j eta_j) / (1 - c^2)
  + (zeta_k eta_j + zeta_j eta_k) c / (1 - c^2)`` (Proposition F7, a valid test).

The share that then passes says how much of the loss is the bound on ``G_p``. Writes
``paper3_ac_screening/results/g8_slack_<case>_<form>.json``.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.linear.search import setup  # noqa: E402
from p6bound.nonlinear.ac import ACCase  # noqa: E402
from p6bound.nonlinear.acsearch import ACVoltageSearch  # noqa: E402
from p6bound.nonlinear.apriori import APriori  # noqa: E402
from p6bound.nonlinear.polar import Polar  # noqa: E402
from p6bound.nonlinear.rounding import up  # noqa: E402

case = sys.argv[1]
kw = dict(a.split("=") for a in sys.argv[2:])
form = kw.get("form", "vdiff")
n, n_fail, seed = int(kw.get("n", 2000)), int(kw.get("n_fail", 200)), int(kw.get("seed", 0))
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper3_ac_screening" / "results" / f"g8_slack_{case}_{form}.json"
T0 = time.time()
rng = np.random.default_rng(seed)


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


c = ACCase(1.0, name=case)
p = Polar(c=c, rigorous=True)
s = setup(case)
K, J = s["K"][~s["island"]], s["J"][~s["island"]]
sel = np.sort(rng.choice(len(K), min(n, len(K)), replace=False))
K, J = K[sel], J[sel]
ap = APriori(p, **dict(ACVoltageSearch.APRIORI[1], form=form))
log("setup done")
ok0 = ap.pair_theta(K, J)[0]
light = ap.light_el.any(0)
ll = light[ap.pos[K]] & light[ap.pos[J]]
fail = np.flatnonzero(ll & ~ok0)
log("pairs", len(K), "light-light", int(ll.sum()), "pass", int(ok0.sum()), "ll fail", len(fail))
fs = np.sort(rng.choice(fail, min(n_fail, len(fail)), replace=False))
Kf, Jf = K[fs], J[fs]
cpl = ap.coupling(Kf, Jf)

# row lookup: Zk rows are exactly self.zeta[pos]
key = {ap.zeta[i].tobytes(): i for i in range(len(ap.el))}
Gx = {}
for i0 in range(0, len(Kf), 20):
    Zp, _ = p.pair_inverse(Kf[i0:i0 + 20], Jf[i0:i0 + 20])
    for q in range(len(Zp)):
        a, b = ap.pos[Kf[i0 + q]], ap.pos[Jf[i0 + q]]
        Gx[a, b] = np.abs(np.asarray(p.Esp @ Zp[q]))
log("exact pair inverses", len(Gx))
orig_gp = APriori._gp


def gp_exact(self, V, Zk, Zj, Ek, Ej, cf):
    out = orig_gp(self, V, Zk, Zj, Ek, Ej, cf)
    for r in range(len(V)):
        g = Gx.get((key[Zk[r].tobytes()], key[Zj[r].tobytes()]))
        if g is not None:
            out[r] = g @ V[r]
    return out


def gp_capinv(self, V, Zk, Zj, Ek, Ej, cf):
    nv = self.p.nvar
    sk = up(np.einsum("ni,ni->n", Ek, V), nv)
    sj = up(np.einsum("ni,ni->n", Ej, V), nv)
    c_ = cf / (1 + cf)
    dg, od = up(1 / (1 - c_ * c_), 2), up(c_ / (1 - c_ * c_), 2)
    return up(up(V @ self.G0.T, nv) + Zk * (dg * sk + od * sj)[:, None] + Zj * (dg * sj + od * sk)[:, None], 4)


res = dict(case=case, form=form, pairs=len(K), light_light=int(ll.sum()), passed=int(ok0.sum()),
           ll_fail=len(fail), sampled=len(fs), coupling_median=float(np.median(cpl)),
           coupling_q90=float(np.quantile(cpl, 0.9)))
for name, fn in (("capinv", gp_capinv), ("exact", gp_exact)):
    APriori._gp = fn
    ok = ap.pair_theta(Kf, Jf)[0]
    APriori._gp = orig_gp
    res[name] = int(ok.sum())
    res[name + "_coupling_median_pass"] = float(np.median(cpl[ok])) if ok.any() else None
    log(name, "passes", int(ok.sum()), "of", len(fs))
# ceiling: Theorem C3 on the pair's own Jacobian (the evaluation-level enclosure of Part F)
c3 = p.enclose(K, J)[0]
res.update(c3_all=float(c3.mean()), c4_all=float(ok0.mean()), c3_on_ll_fail=float(c3[fail].mean()),
           c4_given_c3=float(ok0[c3].mean()) if c3.any() else None, c4_not_c3=int((ok0 & ~c3).sum()))
log("C3 on pairs", res["c3_all"], "C3 on light-light failures", res["c3_on_ll_fail"])
OUT.write_text(json.dumps(res, indent=1))
log("wrote", OUT, res)
