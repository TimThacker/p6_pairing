"""Accuracy of the linear voltage model against the AC solutions of all pairs (IEEE 118)."""
import sys, json
import numpy as np
from vdec import VModel
from study import setup
from run_all_lib import min_hitting_set
d = setup("case118")
out = {}
for lam in (0.8, 1.0):
    m = VModel("case118", lam, E=d["E"])
    z = np.load(f"ac_loads_{lam}.npz"); K, J, Vac = z["K"], z["J"], z["Vm"].astype(float)
    pos = -np.ones(m.nl, int); pos[m.E] = np.arange(len(m.E))
    ka, ja = pos[K], pos[J]
    # exact linear pair dV for all pairs (vectorized)
    QV, HV = m.QV, m.HV
    a, b, c_ = QV[ka, ka], QV[ka, ja], QV[ja, ja]
    c2 = QV[ja, ka]
    h1 = HV[ka, ka] + HV[ka, ja]; h2 = HV[ja, ka] + HV[ja, ja]
    det = a * c_ - b * c2
    x1 = (c_ * h1 - b * h2) / det; x2 = (a * h2 - c2 * h1) / det
    dVlin = (m.ZG[:, ka] + m.ZG[:, ja] + m.ZV[:, ka] * x1 + m.ZV[:, ja] * x2).T   # pairs x npq
    ok = ~np.isnan(Vac).any(axis=1)
    dVac = Vac[:, m.pq] - m.V0[None, :]
    e = (dVlin - dVac)[ok]
    rel = np.abs(e).max() 
    # worst low voltage per bus
    Vlin = m.V0[None, :] + dVlin; Vacs = np.where(ok[:, None], Vac[:, m.pq], np.inf)
    acmin = Vacs.min(axis=0); linmin = Vlin.min(axis=0)
    viol_ac = np.where(acmin < 0.95)[0]; viol_lin = np.where(linmin < 0.95)[0]
    agree = sum(int(np.argmin(Vlin[:, i]) in set(np.where(Vacs[:, i] <= acmin[i] + 1e-9)[0])) for i in viol_ac)
    # AC voltage at linear worst pair vs AC worst (depth of drop)
    ratio = [ (m.V0[i] - Vacs[np.argmin(Vlin[:, i]), i]) / (m.V0[i] - acmin[i]) for i in viol_ac]
    ranks = []
    for i in viol_ac:
        order = np.argsort(Vlin[:, i]); rk = np.empty(len(order), int); rk[order] = np.arange(1, len(order) + 1)
        best = np.where(Vacs[:, i] <= acmin[i] + 1e-9)[0]; ranks.append(int(rk[best].min()))
    corr = float(np.corrcoef(dVlin[ok].ravel(), dVac[ok].ravel())[0, 1])
    out[str(lam)] = dict(pq=len(m.pq), err_max=float(np.abs(e).max()), err_med=float(np.median(np.abs(e))),
                         err_p99=float(np.percentile(np.abs(e), 99)), corr=corr,
                         ac_viol=len(viol_ac), lin_viol=len(viol_lin),
                         both=len(set(viol_ac) & set(viol_lin)), worst_agree=agree,
                         drop_ratio_min=float(min(ratio)) if ratio else None,
                         rank_median=float(np.median(ranks)) if ranks else None, rank_max=int(max(ranks)) if ranks else None,
                         ranks=ranks)
    print(lam, {k: v for k, v in out[str(lam)].items() if k != "ranks"})
json.dump(out, open("v_vs_ac.json", "w"))
