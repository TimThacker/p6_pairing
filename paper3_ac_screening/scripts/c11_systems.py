"""Part C on every test system: C3, the tiered enclosure (C2'-C2''), C4, couplings, screening, rounding.

Usage: python c11_systems.py <case> [lam] [key=value ...]

  case      case118 | case_illinois200 | case1354pegase | case2869pegase
  n_rand    random non-islanding pairs (default: all pairs if the system has <= 300 branches)
  n_hard    stressed pairs: largest linear |dV| among a pool of 20,000 random pairs
  n_tiers   pairs for the current-injection tiers (subsample of the C3 sample; 0 to skip)
  n_elem    elements for the a priori layer C4 (default: all non-bridge elements if <= 300)
  parts     comma-separated subset of c3,c4,tiers (c4 runs inside c3); others are read back from the JSON

Reference AC solutions are float64 sparse Newton solves from the base point. The containment
tolerance is ``tau = 4 |last Newton step| + 1e-12`` per coordinate (quadratic convergence makes
the remaining error far smaller than the last step), not a fixed margin.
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
from p6bound.nonlinear.apriori import APriori
from p6bound.nonlinear.cim import CIM
from p6bound.nonlinear.polar import Polar
from p6bound.nonlinear.rounding import UNIT

case = sys.argv[1]
lam = float(sys.argv[2]) if len(sys.argv) > 2 and "=" not in sys.argv[2] else 1.0
kw = dict(a.split("=") for a in sys.argv[2:] if "=" in a)
rng = np.random.default_rng(int(kw.get("seed", 0)))
T0 = time.time()
out = dict(case=case, lam=lam)


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


c = ACCase(lam, name=case)
p = Polar(c=c)
nl = c.nl
log(f"{case} lam={lam}: buses {c.nb}, branches {nl}, Polar nvar {p.nvar}, eps0 {p.eps0:.2e}")

# ---------------------------------------------------------------- elements and pairs
G = nx.MultiGraph()
G.add_nodes_from(range(c.nb))
for o in range(nl):
    G.add_edge(int(c.f[o]), int(c.t[o]), key=o)
simple = nx.Graph(G)
mult = {}
for o in range(nl):
    e = (min(c.f[o], c.t[o]), max(c.f[o], c.t[o]))
    mult[e] = mult.get(e, 0) + 1
br = {(min(a, b), max(a, b)) for a, b in nx.bridges(simple)}
bridge = np.array([(min(c.f[o], c.t[o]), max(c.f[o], c.t[o])) in br and mult[(min(c.f[o], c.t[o]), max(c.f[o], c.t[o]))] == 1
                   for o in range(nl)])
good = np.flatnonzero(~bridge & np.isfinite(p.DL).all((1, 2)))


def islands(k, j):
    H = G.copy()
    H.remove_edge(int(c.f[k]), int(c.t[k]), key=int(k))
    H.remove_edge(int(c.f[j]), int(c.t[j]), key=int(j))
    return not nx.is_connected(H)


if case == "case118":
    d = np.load(f"paper1_linear_bounding_sets/results/ac_loads_{lam}.npz")
    K, J = d["K"].astype(int), d["J"].astype(int)
    allpairs = True
elif nl <= 300 and "n_rand" not in kw:
    cand = [(k, j) for a, k in enumerate(good) for j in good[a + 1:]]
    K = np.array([k for k, j in cand]); J = np.array([j for k, j in cand])
    keep = np.array([not islands(k, j) for k, j in zip(K, J)])
    K, J = K[keep], J[keep]
    allpairs = True
else:
    allpairs = False
    n_rand, n_hard = int(kw.get("n_rand", 600)), int(kw.get("n_hard", 200))
    pool = rng.choice(good, (20000, 2))
    pool = pool[pool[:, 0] != pool[:, 1]]
    pool = np.unique(np.sort(pool, 1), axis=0)
    # linear |dV| by Woodbury, without dense pair inverses
    M = p.pair_K(pool[:, 0], pool[:, 1])
    Pm = np.linalg.inv(M)
    q = p.q[pool[:, 0]] + p.q[pool[:, 1]]
    W = np.concatenate([p.VA[pool[:, 0]], p.VA[pool[:, 1]]], 1)
    X = np.concatenate([p.AU[pool[:, 0]], p.AU[pool[:, 1]]], 2)
    dL = q @ p.Jinv.T + np.einsum("nir,nr->ni", X, np.einsum("nrs,ns->nr", Pm, np.einsum("nsj,nj->ns", W, q)))
    dv = np.abs(dL[:, p.nth:]).max(1)
    order = np.argsort(dv)[::-1]
    sel, hard = [], []
    for i in order:
        if len(hard) >= n_hard:
            break
        if np.isfinite(dv[i]) and not islands(*pool[i]):
            hard.append(i)
    rest = np.setdiff1d(np.arange(len(pool)), hard)
    for i in rng.permutation(rest):
        if len(sel) >= n_rand:
            break
        if not islands(*pool[i]):
            sel.append(i)
    idx = np.r_[sel, hard].astype(int)
    K, J = pool[idx, 0], pool[idx, 1]
    out["n_hard"] = len(hard)
n = len(K)
log(f"pairs {n} ({'all non-islanding' if allpairs else 'sample'}); good elements {len(good)}/{nl}")
out.update(n_pairs=n, allpairs=allpairs, good=len(good), nl=nl, nb=c.nb, nvar_polar=p.nvar)

# ---------------------------------------------------------------- AC references (float64 Newton)
xs, conv, tau = np.zeros((n, p.nvar)), np.zeros(n, bool), np.zeros(n)
for i in range(n):
    x, last, ok = p.newton_step(p.xb(), c.ybus((int(K[i]), int(J[i])))[0], tol=1e-11)
    xs[i], conv[i], tau[i] = x, ok, 4 * last + 1e-12
log(f"AC Newton: converged {conv.sum()}/{n}; tau median {np.median(tau[conv]):.1e} max {tau[conv].max():.1e}")
out.update(ac_conv=int(conv.sum()))

parts = kw.get("parts", "c3,c4,tiers").split(",")
if "c3" not in parts:                         # rerun selected parts only, keeping the stored results
    out = json.load(open(f"paper3_ac_screening/results/systems_{case}_{lam}.json"))
if "c3" in parts:
    # ---------------------------------------------------------------- C3, float and rigorous
    t = time.time()
    ok, dL, yL, rho, spec = p.enclose(K, J, rigorous=True)
    eps, tC3 = p.last_eps.copy(), time.time() - t
    okr = ok
    nf = min(n, int(kw.get("n_float", n if p.nvar < 1000 else 100)))       # float-only enclosure on a subset, for the margin
    okf_s, _, _, rhof, _ = p.enclose(K[:nf], J[:nf], rigorous=False)
    okf = okr.copy()
    okf[:nf] = okf_s
    yN = p.Eapply(xs - p.xb()[None])
    tauy = p.Eapply(np.repeat(tau[:, None], p.nvar, 1), True)
    m = ok & conv
    viol = int((np.abs(yN[m] - yL[m]) > rho[m] + tauy[m]).sum())
    err = np.abs(yN - yL)
    ratio = rho[m].max(1) / np.maximum(err[m].max(1), 1e-12)
    both = okf_s & okr[:nf]
    drel = (rho[:nf][both] - rhof[both]).max(1) / rhof[both].max(1)
    cpl = p.coupling(K, J)
    log(f"C3: certified rigorous {okr.sum()}/{n} ({okr.mean():.2%}), float {okf.sum()}; certified without AC solution "
        f"{int((ok & ~conv).sum())}; violations {viol}; radius med {np.median(rho[m].max(1)):.2e}; radius/err med {np.median(ratio):.2f}; "
        f"{tC3:.0f}s")
    log(f"   rounding: eps_p median {np.median(eps):.2e} max {eps.max():.2e}; on {nf} pairs: radius change (rig-float)/float median "
        f"{np.median(drel):.1e} max {drel.max():.1e}; certified lost to rounding {int((okf & ~okr).sum())}")
    log(f"   coupling: median {np.median(cpl):.4f} p99 {np.quantile(cpl, .99):.3f} max {cpl.max():.3f} >=1: {(cpl >= 1).sum()}")
    # not enclosed pairs: element-determined?
    els = good if len(good) <= 400 else np.unique(np.r_[K, J])
    if len(els) > 300:
        els = np.sort(rng.choice(els, 300, replace=False))
    sing_ok, _, _, _, _ = p.enclose(els, rigorous=True)
    tested = np.zeros(nl, bool)
    tested[els] = True
    light1 = np.zeros(nl, bool)
    light1[els[sing_ok]] = True
    unc = ~ok & tested[K] & tested[J]
    expl = (~light1[K] | ~light1[J])[unc]
    log(f"   single outages certified {sing_ok.sum()}/{len(els)}; uncertified pairs with a failing single element "
        f"{expl.mean() if unc.any() else 0:.1%} (of {unc.sum()})")
    out["C3"] = dict(certified=int(okr.sum()), n_float=nf, certified_float=int(okf_s.sum()), lost_to_rounding=int((okf & ~okr).sum()),
                     certified_no_ac=int((ok & ~conv).sum()), viol=viol, rad_med=float(np.median(rho[m].max(1))),
                     rad_p99=float(np.quantile(rho[m].max(1), .99)), ratio_med=float(np.median(ratio)),
                     eps_med=float(np.median(eps)), eps_max=float(eps.max()), drel_med=float(np.median(drel)),
                     drel_max=float(drel.max()), c_med=float(np.median(cpl)), c_p99=float(np.quantile(cpl, .99)),
                     c_max=float(cpl.max()), c_ge1=int((cpl >= 1).sum()), singles_ok=int(sing_ok.sum()), singles_tested=len(els),
                     unc_explained_by_single=float(expl.mean()) if unc.any() else None, seconds=tC3)
    if not allpairs:
        hard = np.zeros(n, bool)
        hard[n - out["n_hard"]:] = True
        out["C3"].update(certified_random=int(okr[~hard].sum()), n_random=int((~hard).sum()),
                         certified_hard=int(okr[hard].sum()), n_hard=int(hard.sum()))
        log(f"   random pairs {okr[~hard].mean():.1%}, stressed pairs {okr[hard].mean():.1%}")

    # linear-model screening against AC, V in [0.95, 1.05] at PQ buses
    vac = p.vm[p.pq][None] + (xs - p.xb()[None])[:, p.nth:]
    vl = p.vm[p.pq][None] + dL[:, p.nth:]
    crit_ac = {(i, s) for i in range(p.npq) for s in (0, 1)
               if (s == 0 and vac[conv][:, i].min() < .95) or (s == 1 and vac[conv][:, i].max() > 1.05)}
    crit_l = {(i, s) for i in range(p.npq) for s in (0, 1)
              if (s == 0 and vl[conv][:, i].min() < .95) or (s == 1 and vl[conv][:, i].max() > 1.05)}
    corr = np.corrcoef((vac[conv] - p.vm[p.pq]).ravel(), dL[conv][:, p.nth:].ravel())[0, 1]
    log(f"   polar linear model vs AC: corr dV {corr:.3f}; AC-violated criteria {len(crit_ac)}, missed {len(crit_ac - crit_l)}, false {len(crit_l - crit_ac)}")
    out["screen"] = dict(corr=float(corr), ac=len(crit_ac), missed=len(crit_ac - crit_l), false=len(crit_l - crit_ac))

    # ---------------------------------------------------------------- rounding: base quantities and the predictors
    Jabs1 = abs(p.jac(sparse=True)) @ np.ones(p.nvar)
    cond = float((np.abs(p.Jinv) @ Jabs1).max())
    P_, L_, U_ = sla.lu(p.J)
    growth = float((np.abs(p.Jinv) @ (np.abs(P_) @ (np.abs(L_) @ (np.abs(U_) @ np.ones(p.nvar))))).max())
    resid = float(np.abs(np.eye(p.nvar) - p.Jinv @ p.J).sum(1).max())
    amp = []
    for k, j in zip(K[:200], J[:200]):
        X = np.concatenate([p.AU[k], p.AU[j]], 1)
        Pm = np.linalg.inv(p.pair_K(np.array([k]), np.array([j]))[0])
        V = np.concatenate([p.Vt[k], p.Vt[j]], 1)
        amp.append((np.abs(X) @ (np.abs(Pm) @ (np.abs(V).T @ np.ones(p.nvar)))).max())
    amp = np.array(amp)
    pred = p.eps0 * (1 + amp)
    log(f"rounding (polar): eps0 {p.eps0:.2e}; float residual {resid:.2e}; u*cond {UNIT * cond:.2e}; u*|Z||L||U| {UNIT * growth:.2e}; "
        f"eps_p / (eps0 (1 + |XPV^T|)) median {np.median(eps[:200] / pred):.2f} max {np.max(eps[:200] / pred):.2f}")
    out["round"] = dict(eps0=p.eps0, resid=resid, cond=cond, growth=growth, amp_med=float(np.median(amp)),
                        amp_max=float(amp.max()), eps_over_pred_med=float(np.median(eps[:200] / pred)),
                        eps_over_pred_max=float(np.max(eps[:200] / pred)))

    # ---------------------------------------------------------------- a priori layer C4
    n_elem = int(kw.get("n_elem", len(good) if len(good) <= 300 else 150))
    el = good if n_elem >= len(good) else np.sort(rng.choice(good, n_elem, replace=False))
    t = time.time()
    ap = APriori(p, cap_th=float(kw.get("cap_th", 0.3)), cap_v=float(kw.get("cap_v", 0.1)), elements=el)
    tset = time.time() - t
    if allpairs and n_elem >= len(good):
        PK, PJ = K, J
    else:
        PK = np.array([k for a, k in enumerate(el) for j in el[a + 1:]])
        PJ = np.array([j for a, k in enumerate(el) for j in el[a + 1:]])
        keep = np.array([not islands(k, j) for k, j in zip(PK, PJ)])
        PK, PJ = PK[keep], PJ[keep]
    t = time.time()
    aok, th, bnd = ap.pair(PK, PJ)
    tpair = time.time() - t
    log(f"C4: elements {len(el)}, light {ap.light.any(0).sum()}; pairs {len(PK)}: certified a priori {aok.sum()} ({aok.mean():.1%}); "
        f"setup {tset:.0f}s, all pairs {tpair:.2f}s")
    vi = np.flatnonzero(aok)
    vi = rng.choice(vi, min(300, len(vi)), replace=False) if len(vi) else vi
    c4 = dict(elements=len(el), light=int(ap.light.any(0).sum()), pairs=len(PK), certified=int(aok.sum()), setup_s=tset,
              pair_s=tpair)
    if len(vi):
        okc, dLc, _, rhoc, _ = p.enclose(PK[vi], PJ[vi])
        v4, nchk = 0, 0
        for a, i in enumerate(vi):
            x, last, okn = p.newton_step(p.xb(), c.ybus((int(PK[i]), int(PJ[i])))[0], tol=1e-11)
            if okn:
                e = np.abs(x[p.nth:] - p.xb()[p.nth:] - dLc[a, p.nth:])
                v4 += int((e > bnd[i] + 4 * last + 1e-12).sum())
                nchk += 1
        r = bnd[vi].max(1)[okc] / rhoc[okc][:, p.vsl].max(1)
        log(f"   C4 check on {len(vi)} certified pairs: AC solutions {nchk}, violations {v4}; bound / C3 radius median {np.median(r):.2f}")
        c4.update(viol=v4, checked=nchk, ratio_c3_med=float(np.median(r)), bound_med=float(np.median(bnd[vi].max(1))))
    out["C4"] = c4

# ---------------------------------------------------------------- current-injection tiers
n_t = 0 if "tiers" not in parts else int(kw.get("n_tiers", n if allpairs and nl <= 200 else (3000 if nl <= 300 else 300)))
if n_t > 0:
    cm = CIM(c=c)
    ti = np.arange(n) if n_t >= n else np.sort(rng.choice(n, n_t, replace=False))
    t = time.time()
    tok, tier, X, trho, teps = cm.enclose_tiers(K[ti], J[ti])
    tt = time.time() - t
    v5 = 0
    for a, i in enumerate(ti):
        if tok[a] and conv[i]:
            th_, vm_ = p.full(xs[i])
            vmc = cm.vm(X[a])[cm.nsb]
            v5 += int((np.abs(vm_[cm.nsb] - vmc) > trho[a, :cm.nv] + tau[i] + 1e-12).sum())
    cnt = np.bincount(tier + 1, minlength=5)
    log(f"tiers on {len(ti)} pairs ({tt:.0f}s): C2' {cnt[1]}, refresh {cnt[2]}, post-k {cnt[3]}, Newton {cnt[4]}, none {cnt[0]} "
        f"(of which without AC solution {int((~tok & ~conv[ti]).sum())}); violations {v5}; CIM eps0 {cm.eps0:.2e}; "
        f"defect eps median {np.nanmedian(teps):.1e} max {np.nanmax(teps):.1e}")
    out["tiers"] = dict(n=len(ti), c2p=int(cnt[1]), refresh=int(cnt[2]), post=int(cnt[3]), newton=int(cnt[4]),
                        none=int(cnt[0]), none_no_ac=int((~tok & ~conv[ti]).sum()), viol=v5, eps0=cm.eps0,
                        eps_med=float(np.nanmedian(teps)), eps_max=float(np.nanmax(teps)), seconds=tt,
                        rad_med=float(np.median(trho[tok].max(1))),
                        unc=[[int(K[i]), int(J[i]), bool(conv[i])] for a, i in enumerate(ti) if not tok[a]])
json.dump(out, open(f"paper3_ac_screening/results/systems_{case}_{lam}.json", "w"), indent=1)
log("saved")
