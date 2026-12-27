"""How much generator reactive limits matter: base and pair outages, fixed-PV against PV -> PQ switching.

    uv run python paper3_ac_screening/scripts/g9_qlim.py case118 [lams=0.8,1.0,1.1,1.2] [n_pairs=300] [seed=0]

Per load level: PV buses whose reactive injection in the fixed-PV base (the base of every study so far) is
outside its limits, and the base re-solved with limits (``ACCase(qlim=True)``). Then, for sampled
non-islanding pairs from the limited base: the solution with the base's types held fixed against the limited
one (:func:`p6bound.nonlinear.qlim.newton_qlim`). Reports the share of pairs where the pair outage switches a further
bus, the number of switches, and the PQ voltage difference (what a fixed-type screening test gets wrong). Writes
``paper3_ac_screening/results/g9_qlim_<case>.json``.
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
from p6bound.nonlinear.qlim import bus_qlim, newton_qlim, q_inj  # noqa: E402

case = sys.argv[1]
kw = dict(a.split("=") for a in sys.argv[2:])
lams = [float(x) for x in kw.get("lams", "0.8,1.0,1.1,1.2").split(",")]
n_pairs, seed = int(kw.get("n_pairs", 300)), int(kw.get("seed", 0))
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper3_ac_screening" / "results" / f"g9_qlim_{case}.json"
T0 = time.time()
rng = np.random.default_rng(seed)
s = setup(case)
K, J = s["K"][~s["island"]], s["J"][~s["island"]]
sel = np.sort(rng.choice(len(K), min(n_pairs, len(K)), replace=False))
K, J = K[sel], J[sel]
rows = []
for lam in lams:
    c0 = ACCase(lam, name=case)                       # the fixed-PV base every study so far used
    qlo, qhi = bus_qlim(c0)
    Y0 = c0.ybus(())[0]
    Q0 = q_inj(c0, Y0, c0.V0)
    base_viol = int(np.sum((Q0 > qhi + 1e-6) | (Q0 < qlo - 1e-6)))
    c = ACCase(lam, name=case, qlim=True)             # base re-solved with limits
    base_dv = float(np.max(np.abs(np.abs(c.V0[c.pq]) - np.abs(c0.V0[c.pq]))))
    x0 = c.x_of(c.V0)
    bind, nsw, dvs, fails, fixed_fail, n = 0, [], [], 0, 0, 0
    for k, j in zip(K, J):
        Y = c.ybus((int(k), int(j)))[0]
        xf, conv, _ = c.newton(Y, x0, tol=1e-10)      # types of the limited base held fixed
        if not conv:
            fixed_fail += 1
            continue
        n += 1
        xl, convl, pv, _, sw = newton_qlim(c, Y, xf, qlo, qhi, tol=1e-10)
        if not convl:
            fails += 1
            continue
        if sw == 0:
            continue
        bind += 1
        nsw.append(int(sw))
        Vf, Vl = c.V_of(xf), c.V_of(xl)
        pq = np.setdiff1d(np.arange(c.nb), np.r_[c.pv_all, c.ref])
        dvs.append(float(np.max(np.abs(np.abs(Vl[pq]) - np.abs(Vf[pq])))))
    row = dict(lam=lam, pv_buses=int(len(c0.pv)), base_q_violations=base_viol, base_switched=len(c.held),
               base_dv_max=base_dv, pairs=len(K), solved_fixed=n,
               fixed_no_solution=fixed_fail, limit_binds=bind, share_binds=bind / max(n, 1),
               limited_no_solution=fails, switches_median=float(np.median(nsw)) if nsw else 0,
               switches_max=int(max(nsw)) if nsw else 0,
               dv_median=float(np.median(dvs)) if dvs else 0.0, dv_max=float(max(dvs)) if dvs else 0.0,
               dv_over_0p01=int(np.sum(np.array(dvs) > 0.01)))
    rows.append(row)
    print(f"[{time.time() - T0:6.0f}s]", case, row, flush=True)
    OUT.write_text(json.dumps(dict(case=case, n_pairs=n_pairs, seed=seed, cells=rows), indent=1))
