"""Voltage pairs on IEEE 118: AC minimum sets versus the two linear voltage models.

All non-islanding pairs were solved in AC (ac_loads_<lam>.npz).  Criteria: PQ bus
i, V_i >= 0.95 (s=-1) and V_i <= 1.05 (s=+1) p.u.; criteria violated in the AC
base case are excluded.  For each model: violated criteria, minimum set |S*|,
agreement of the worst pair, rank of the AC worst pair in the model ordering, and
the AC value of the model's worst pair relative to the AC worst value."""
import json
import numpy as np
from lmodel import build_linearized
from vdec import VModel, VSetup
from study import setup
from run_all_lib import min_hitting_set

d = setup("case118")
out = {}
for lam in (0.8, 1.0):
    z = np.load(f"ac_loads_{lam}.npz")
    K, J, Vm = z["K"], z["J"], z["Vm"].astype(float)
    lin, c, info = build_linearized("case118", lam)
    pq = c.pq; V0 = np.abs(c.V0)[pq]
    dAC = Vm[:, pq] - V0[None, :]
    conv = ~np.isnan(dAC).any(axis=1)
    xk, xj, det = lin.pair_x(K, J)
    dL = np.einsum('mns,ns->nm', lin.Wt[:, K, :], xk) + np.einsum('mns,ns->nm', lin.Wt[:, J, :], xj)
    m = VModel("case118", lam, E=d["E"]); vs = VSetup(m, island=d["island"])
    assert np.allclose(m.V0, V0, atol=1e-6) and np.array_equal(m.pq, pq)
    pos = {(int(a), int(b)): n for n, (a, b) in enumerate(zip(K, J))}
    dD = np.full_like(dAC, np.nan)
    rows = np.array([pos[(int(m.E[a]), int(m.E[b]))] for a, b in zip(vs.K, vs.J)])
    for i in range(len(pq)):
        dD[rows, i] = vs.pair_dV(i)
    P = [(int(a), int(b)) for a, b in zip(K, J)]
    lim = {-1: V0 - 0.95, 1: 1.05 - V0}
    crit = [(i, s) for i in range(len(pq)) for s in (1, -1) if lim[s][i] >= 0]

    def worst(dv, g):
        res = {}
        for (i, s) in crit:
            w = np.where(g, s * dv[:, i], -np.inf); wm = w.max()
            if wm > lim[s][i] + 1e-12:
                res[(i, s)] = (wm, [P[t] for t in np.where(w >= wm - 1e-9)[0]], int(np.argmax(w)))
        return res
    A = worst(dAC, conv)
    row = dict(criteria=len(crit), base_violated=2 * len(pq) - len(crit),
               AC_violated=len(A), AC_low=sum(1 for k in A if k[1] == -1), AC_high=sum(1 for k in A if k[1] == 1),
               AC_S=min_hitting_set([v[1] for v in A.values()]), models={})
    for tag, dv in (("linearized", dL), ("decoupled", dD)):
        g = conv & ~np.isnan(dv).any(axis=1)
        Lm = worst(dv, g)
        both = [k for k in A if k in Lm]
        ratio = [k[1] * dAC[Lm[k][2], k[0]] / A[k][0] for k in both]
        same = sum(1 for k in both if k[1] * dAC[Lm[k][2], k[0]] >= A[k][0] - 1e-9)
        ranks = []
        for (i, s) in A:
            order = np.argsort(-np.where(g, s * dv[:, i], -np.inf), kind="stable")
            rk = np.empty(len(order), int); rk[order] = np.arange(1, len(order) + 1)
            best = np.where(conv & (s * dAC[:, i] >= A[(i, s)][0] - 1e-9))[0]
            ranks.append(int(rk[best].min()))
        ranks = np.array(ranks)
        # does the model's minimum-set candidate list contain an AC worst pair of each AC-violated criterion?
        Sm = {Lm[k][1][0] for k in Lm}
        covered = sum(1 for k in A if set(A[k][1]) & Sm)
        e = np.abs(dv[g] - dAC[g])
        row["models"][tag] = dict(
            violated=len(Lm), low=sum(1 for k in Lm if k[1] == -1), high=sum(1 for k in Lm if k[1] == 1),
            S=min_hitting_set([v[1] for v in Lm.values()]) if Lm else 0,
            AC_viol_also_model=len(both), missed=len(A) - len(both), false=len([k for k in Lm if k not in A]),
            worst_is_AC_worst=same, AC_value_ratio_min=float(min(ratio)) if ratio else None,
            rank1=int((ranks <= 1).sum()), rank5=int((ranks <= 5).sum()), rank_max=int(ranks.max()),
            model_set_covers_AC=covered,
            corr=float(np.corrcoef(dv[g].ravel(), dAC[g].ravel())[0, 1]),
            err_median=float(np.median(e)), err_p99=float(np.percentile(e, 99)), err_max=float(e.max()))
    out[str(lam)] = row
    print(lam, json.dumps(row, indent=1), flush=True)
json.dump(out, open("vac2.json", "w"), indent=1)
