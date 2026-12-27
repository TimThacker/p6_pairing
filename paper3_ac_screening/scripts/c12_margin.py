"""The rounding margin across systems and loadings (plan C.8): measured against its predictors.

Usage: python c12_margin.py <case> <lam,lam,...> [n_pairs=40] [cim=1]

Pairs are random non-islanding pairs (graph test). For each loading it records
  * polar base: eps0 (proved bound on ||I - Z J||) against gamma_{d+16} cond_abs(J), the Skeel condition
    number with respect to the absolute terms of J; the float residual, u cond(J) (Skeel),
    u || |Z| |L| |U| || (the LU growth form of the residual bound), kappa_inf;
  * pairs: eps_p (Lemma R2 bound) against eps0 (1 + || |X P V^T| ||); the C3 radius change
    (rigorous - float) / float against the first-order prediction forcing / ((1 - spec) rho);
  * CIM (if cim=1): eps0, and for the base chord enclosure C2' the rigorous radius against
    the evaluation floor || |Z| dPhi || / (1 - spec), the radius no float-only enclosure can beat.
"""
import json
import sys
import time
import warnings

import networkx as nx
import numpy as np
import scipy.linalg as sla

warnings.filterwarnings("ignore")
from p6bound.nonlinear.ac import ACCase
from p6bound.nonlinear.cim import CIM
from p6bound.nonlinear.polar import Polar
from p6bound.nonlinear.rounding import UNIT

case = sys.argv[1]
lams = [float(x) for x in sys.argv[2].split(",")]
kw = dict(a.split("=") for a in sys.argv[3:])
npairs = int(kw.get("n_pairs", 40))
do_cim = int(kw.get("cim", 1))
rng = np.random.default_rng(0)
T0 = time.time()
rows = []
for lam in lams:
    try:
        c = ACCase(lam, name=case)
    except Exception as e:                                   # no base AC solution at this loading
        print(f"{case} lam={lam}: base power flow failed ({type(e).__name__})", flush=True)
        continue
    p = Polar(c=c)
    Jabs1 = abs(p.jac(sparse=True)) @ np.ones(p.nvar)
    aZ = np.abs(p.Jinv)
    cond = float((aZ @ Jabs1).max())
    kap = float(aZ.sum(1).max() * Jabs1.max())
    P_, L_, U_ = sla.lu(p.J)
    growth = float((aZ @ (np.abs(P_) @ (np.abs(L_) @ (np.abs(U_) @ np.ones(p.nvar))))).max())
    resid = float(np.abs(np.eye(p.nvar) - p.Jinv @ p.J).sum(1).max())
    # Skeel condition with respect to the absolute terms of J (what the rounding of J perturbs)
    cond_abs = float((aZ @ (p.dJ @ np.ones(p.nvar))).max() / p.gc)
    good = np.flatnonzero(np.isfinite(p.DL).all((1, 2)))
    K = rng.choice(good, 4 * npairs)
    J = rng.choice(good, 4 * npairs)
    G = nx.MultiGraph()
    G.add_nodes_from(range(c.nb))
    for o in range(c.nl):
        G.add_edge(int(c.f[o]), int(c.t[o]), key=o)

    def islands(k, j):
        H = G.copy()
        H.remove_edge(int(c.f[k]), int(c.t[k]), key=int(k))
        H.remove_edge(int(c.f[j]), int(c.t[j]), key=int(j))
        return not nx.is_connected(H)
    keep = np.array([k != j and not islands(k, j) for k, j in zip(K, J)])
    K, J = K[keep][:npairs], J[keep][:npairs]
    ok, _, _, rho, spec = p.enclose(K, J, rigorous=True)
    eps, diag = p.last_eps.copy(), dict(p.last_diag)
    okf, _, _, rhof, _ = p.enclose(K, J, rigorous=False)
    amp = []
    for k, j in zip(K, J):
        X = np.concatenate([p.AU[k], p.AU[j]], 1)
        Pm = np.linalg.inv(p.pair_K(np.array([k]), np.array([j]))[0])
        V = np.concatenate([p.Vt[k], p.Vt[j]], 1)
        amp.append((np.abs(X) @ (np.abs(Pm) @ (np.abs(V).T @ np.ones(p.nvar)))).max())
    amp = np.array(amp)
    m = ok & okf
    drel = (rho[m] - rhof[m]).max(1) / rhof[m].max(1)
    pred = diag["force"][m] / np.maximum(1 - diag["spec"][m], 1e-3) / rhof[m].max(1)
    row = dict(case=case, lam=lam, nvar=p.nvar, eps0=p.eps0, resid=resid, u_cond=UNIT * cond, u_growth=UNIT * growth,
               u_cond_abs=UNIT * cond_abs, gc_over_u=p.gc / UNIT,
               u_kappa=UNIT * kap, eps_p=eps.tolist(), amp=amp.tolist(), drel=drel.tolist(), drel_pred=pred.tolist(),
               c3_ok=int(ok.sum()), c3_ok_float=int(okf.sum()), n=len(K))
    msg = (f"{case} lam={lam}: n={p.nvar} eps0 {p.eps0:.1e} = {p.eps0 / (p.gc * cond_abs):.2f} x gamma*cond_abs; resid {resid:.1e} u*cond {UNIT * cond:.1e} "
           f"u*growth {UNIT * growth:.1e} u*kappa {UNIT * kap:.1e} | eps_p med {np.median(eps):.1e} "
           f"ratio to eps0(1+amp) med {np.median(eps / (p.eps0 * (1 + amp))):.2f} | C3 ok {ok.sum()}/{len(K)} "
           f"(float {okf.sum()}), drel med {np.median(drel) if m.any() else np.nan:.1e} pred med "
           f"{np.median(pred) if m.any() else np.nan:.1e}")
    if do_cim:
        cm = CIM(c=c)
        Kc, Jc = K[:min(len(K), 20)], J[:min(len(K), 20)]
        o, x, r, sp_, used = cm.enclose_refresh(Kc, Jc, rounds=0, steps=40)
        of, xf, rf, _, _ = cm.enclose_refresh(Kc, Jc, rounds=0, steps=40, rigorous=False)
        M = cm.pair_K(Kc, Jc)
        Ap = cm._pair_inverse(Kc, Jc, M)
        floor = []
        for i in range(len(Kc)):
            Yp, dYp = cm.ypair((int(Kc[i]), int(Jc[i])))
            fl = np.abs(Ap[i]) @ cm.dPhi(x[i], Yp, dYp)
            nv = cm.nv
            g = np.r_[np.hypot(fl[:nv], fl[nv:2 * nv]), fl[2 * nv:]]
            floor.append(g.max() / max(1 - sp_[i], 1e-3))
        floor = np.array(floor)
        mm = o & of
        row.update(cim_eps0=cm.eps0, cim_ok=int(o.sum()), cim_ok_float=int(of.sum()),
                   cim_rad=r[mm].max(1).tolist(), cim_rad_float=rf[mm].max(1).tolist(), cim_floor=floor[mm].tolist())
        msg += (f"\n    CIM eps0 {cm.eps0:.1e} | C2' ok {o.sum()}/{len(Kc)} (float {of.sum()}) radius rig med "
                f"{np.median(r[mm].max(1)) if mm.any() else np.nan:.1e} float {np.median(rf[mm].max(1)) if mm.any() else np.nan:.1e} "
                f"floor {np.median(floor[mm]) if mm.any() else np.nan:.1e}")
    print(f"[{time.time() - T0:5.0f}s] " + msg, flush=True)
    rows.append(row)
json.dump(rows, open(f"paper3_ac_screening/results/margin_{case}.json", "w"))
