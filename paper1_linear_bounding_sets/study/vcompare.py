"""Accuracy of the two linear voltage models against the AC solutions of every
non-islanding pair of IEEE 118 (from ac_loads_<lam>.npz)."""
import json, sys
import numpy as np
from lmodel import build_linearized, LinModel
from vmodel import QVModel

out = {}
for lam in (0.8, 1.0):
    z = np.load(f"ac_loads_{lam}.npz")
    K, J, Vm = z["K"], z["J"], z["Vm"].astype(float)
    lin, c, info = build_linearized("case118", lam)
    pq = c.pq
    V0 = np.abs(c.V0)
    dAC = Vm[:, pq] - V0[pq][None, :]
    conv = ~np.isnan(dAC).any(axis=1)
    xk, xj, det = lin.pair_x(K, J)
    dL = np.einsum('mns,ns->nm', lin.Wt[:, K, :], xk) + np.einsum('mns,ns->nm', lin.Wt[:, J, :], xj)
    qv = QVModel("case118", lam)
    assert np.allclose(qv.V0, V0[pq])
    # decoupled model pair dV
    ok = ~qv.sing[K] & ~qv.sing[J]
    xk2, xj2, det2 = qv.pair_x(K, J)
    dD = np.einsum('mns,ns->nm', qv.Zt[:, K, :], xk2) + np.einsum('mns,ns->nm', qv.Zt[:, J, :], xj2)
    res = {}
    for tag, d in (("linearized", dL), ("decoupled", dD)):
        g = conv & (np.abs(det if tag == "linearized" else det2) > 1e-6)
        e = np.abs(d[g] - dAC[g])
        mag = np.abs(dAC[g])
        big = mag > 0.01
        res[tag] = dict(pairs=int(g.sum()), err_median=float(np.median(e.max(axis=1))),
                        err_max=float(e.max()), err_p99=float(np.percentile(e.max(axis=1), 99)),
                        corr=float(np.corrcoef(d[g].ravel(), dAC[g].ravel())[0, 1]),
                        rel_err_big=float(np.median(e[big] / mag[big])),
                        drop_sign_agree=float(np.mean(np.sign(d[g][big]) == np.sign(dAC[g][big]))))
    res["ac_dV_max"] = float(np.nanmax(np.abs(dAC[conv])))
    out[str(lam)] = res
    print(lam, json.dumps(res, indent=1), flush=True)
json.dump(out, open("vcompare.json", "w"), indent=1)
