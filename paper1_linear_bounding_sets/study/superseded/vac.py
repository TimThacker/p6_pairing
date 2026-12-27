"""Voltage pairs on IEEE 118: linearized-model minimum set versus the AC minimum set.

Limits: delta_i^s = 1.25 max(max_k s*dV_i^k, p25) computed from the AC N-1
solutions at lambda = 1, applied to both the AC pair solutions (ac_loads) and
the linearized model."""
import json
import numpy as np
from acmodel import ACCase
from lmodel import build_linearized
from study import setup
from run_all_lib import min_hitting_set

d = setup("case118"); E = d["E"]
c1 = ACCase(1.0); xb = c1.x_of(c1.V0); V01 = np.abs(c1.V0); pq = c1.pq
dn1 = np.full((len(pq), len(E)), np.nan)
for n, k in enumerate(E):
    Y, _, _ = c1.ybus((k,)); x, ok, _ = c1.newton(Y, xb.copy())
    if ok: dn1[:, n] = np.abs(c1.V_of(x))[pq] - V01[pq]
lim = {}
for s in (1, -1):
    mx = np.maximum(np.nanmax(s * dn1, axis=1), 0.0)
    lim[s] = 1.25 * np.maximum(mx, np.percentile(mx, 25))
out = {}
for lam in (0.8, 1.0):
    z = np.load(f"ac_loads_{lam}.npz")
    K, J, Vm = z["K"], z["J"], z["Vm"].astype(float)
    m, c, info = build_linearized("case118", lam)
    V0 = np.abs(c.V0)[pq]
    dAC = Vm[:, pq] - V0[None, :]
    conv = ~np.isnan(dAC).any(axis=1)
    xk, xj, det = m.pair_x(K, J)
    dL = np.einsum('mns,ns->nm', m.Wt[:, K, :], xk) + np.einsum('mns,ns->nm', m.Wt[:, J, :], xj)
    P = [(int(a), int(b)) for a, b in zip(K, J)]
    res = dict()
    for tag, dv, g in (("AC", dAC, conv), ("linearized", dL, conv)):
        viol, ties, worst = [], [], {}
        for i in range(len(pq)):
            for s in (1, -1):
                w = np.where(g, s * dv[:, i], -np.inf)
                wm = w.max()
                if wm > lim[s][i] + 1e-12:
                    viol.append((i, s)); ties.append([P[t] for t in np.where(w >= wm - 1e-9)[0][:50]])
                    worst[(i, s)] = (wm, int(np.argmax(w)))
        res[tag] = dict(violated=len(viol), S_min=min_hitting_set(ties) if ties else 0, worst=worst, viol=viol)
    A, L = res["AC"], res["linearized"]
    both = [k for k in A["viol"] if k in L["worst"]]
    same = sum(1 for k in both if dAC[L["worst"][k][1], k[0]] * k[1] >= A["worst"][k][0] - 1e-9)
    ratio = [k[1] * dAC[L["worst"][k][1], k[0]] / A["worst"][k][0] for k in both]
    # DC-guided style: rank of the AC worst pair in the linear ordering
    ranks = []
    for k in A["viol"]:
        i, s = k
        order = np.argsort(-(s * dL[:, i]), kind="stable")
        rk = np.empty(len(order), int); rk[order] = np.arange(1, len(order) + 1)
        best = np.where(conv & (s * dAC[:, i] >= A["worst"][k][0] - 1e-9))[0]
        ranks.append(int(rk[best].min()))
    ranks = np.array(ranks)
    out[str(lam)] = dict(AC_violated=A["violated"], AC_S=A["S_min"], lin_violated=L["violated"], lin_S=L["S_min"],
                         AC_viol_also_lin=len(both), lin_worst_is_AC_worst=same,
                         min_ratio=float(min(ratio)) if ratio else None,
                         missed_by_lin=[k for k in A["viol"] if k not in L["worst"]].__len__(),
                         false_lin=[k for k in L["viol"] if k not in A["worst"]].__len__(),
                         rank_median=float(np.median(ranks)), rank_max=int(ranks.max()),
                         captured={str(q): int((ranks <= q).sum()) for q in (1, 2, 3, 5, 10)})
    print(lam, out[str(lam)], flush=True)
json.dump(out, open("vac.json", "w"), indent=1)
