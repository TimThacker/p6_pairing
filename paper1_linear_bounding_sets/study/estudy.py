"""IEEE 118, all non-islanding pairs: structure, a priori bound and AC fidelity of
the symmetric energy model (EModel), against the rev3 linearized model."""
import sys, json, time
import numpy as np
from emodel import EModel
from lmodel import build_linearized
from run_all_lib import min_hitting_set


def pad_stack(m, R=4):
    nl, nz = m.nl, m.A.shape[0]
    U = np.zeros((nl, nz, R)); Si = np.ones((nl, R)); Z = np.zeros((nl, R)); sg = np.ones((nl, R))
    for o in range(nl):
        r = m.U[o].shape[1]
        U[o, :, :r] = m.U[o]; Si[o, :r] = 1 / m.Sig[o]; Z[o, :r] = m.z[o]; sg[o, :r] = np.sign(m.Sig[o])
    return U, Si, Z, sg


def analyze(m, K, J):
    U, Si, Z, sg = pad_stack(m)
    nl, nz, R = U.shape
    Ucat = U.transpose(1, 0, 2).reshape(nz, nl * R)
    X = (Ucat.T @ m.Ainv @ Ucat).reshape(nl, R, nl, R)
    PsiU = (m.Psi @ Ucat).reshape(-1, nl, R)                 # npq x nl x R
    # single-outage blocks
    Moo = np.stack([np.diag(Si[o]) - X[o, :, o, :] for o in range(nl)])
    w, v = np.linalg.eigh(Moo)
    inert_ok_single = (w > 0).sum(1) == (sg > 0).sum(1)
    Minv_half = np.einsum('oab,ob,ocb->oac', v, 1 / np.sqrt(np.abs(w)), v)       # |M|^{-1/2}
    Jsig = np.einsum('oab,ob,ocb->oac', v, np.sign(w), v)
    gam = np.einsum('oab,iob->ioa', Minv_half, PsiU)                             # npq x nl x R
    s = np.einsum('oab,ob->oa', Minv_half, Z)
    single = np.einsum('ioa,oab,ob->io', gam, Jsig, s)                            # npq x nl
    # pairs
    n = len(K)
    MO = np.zeros((n, 2 * R, 2 * R))
    MO[:, :R, :R] = Moo[K]; MO[:, R:, R:] = Moo[J]
    MO[:, :R, R:] = -X[K, :, J, :]; MO[:, R:, :R] = -X[J, :, K, :]
    zO = np.concatenate([Z[K], Z[J]], 1)
    wO = np.linalg.eigvalsh(MO)
    npos_needed = (np.concatenate([sg[K], sg[J]], 1) > 0).sum(1)
    pd_ok = (wO > 0).sum(1) == npos_needed            # inertia test <=> A_{-O} > 0
    xO = np.linalg.solve(MO, zO[:, :, None])[:, :, 0]
    dV = np.einsum('ins,ns->ni', PsiU[:, K, :], xO[:, :R]) + np.einsum('ins,ns->ni', PsiU[:, J, :], xO[:, R:])
    G = np.einsum('nab,nbc,ncd->nad', Minv_half[K], -X[K, :, J, :], Minv_half[J])
    cG = np.linalg.norm(G, 2, axis=(1, 2))
    inter = dV - single[:, K].T - single[:, J].T
    gnorm = np.sqrt((gam[:, K, :] ** 2).sum(2) + (gam[:, J, :] ** 2).sum(2)).T   # n x npq
    snorm = np.sqrt((s[K] ** 2).sum(1) + (s[J] ** 2).sum(1))
    with np.errstate(divide='ignore', invalid='ignore'):
        bound = gnorm * (cG / (1 - cG))[:, None] * snorm[:, None]
    return dict(dV=dV, single=single, cG=cG, pd_ok=pd_ok, inter=inter, bound=bound,
                gam=gam, s=s, inert_single=inert_ok_single, sg=sg)


def worst(dv, g, crit, lim, P):
    res = {}
    for (i, sgn) in crit:
        w = np.where(g, sgn * dv[:, i], -np.inf); wm = w.max()
        if wm > lim[sgn][i] + 1e-12:
            res[(i, sgn)] = (wm, [P[t] for t in np.where(w >= wm - 1e-9)[0]], int(np.argmax(w)))
    return res


def fidelity(dv, g_model, dAC, conv, crit, lim, P):
    A = worst(dAC, conv, crit, lim, P)
    g = conv & g_model
    Lm = worst(dv, g, crit, lim, P)
    both = [k for k in A if k in Lm]
    ranks = []
    for (i, sgn) in A:
        order = np.argsort(-np.where(g, sgn * dv[:, i], -np.inf), kind="stable")
        rk = np.empty(len(order), int); rk[order] = np.arange(1, len(order) + 1)
        best = np.where(conv & (sgn * dAC[:, i] >= A[(i, sgn)][0] - 1e-9))[0]
        ranks.append(int(rk[best].min()))
    ranks = np.array(ranks)
    Sm = {Lm[k][1][0] for k in Lm}
    e = np.abs(dv[g] - dAC[g])
    return dict(AC_violated=len(A), AC_S=min_hitting_set([v[1] for v in A.values()]),
                violated=len(Lm), S=min_hitting_set([v[1] for v in Lm.values()]) if Lm else 0,
                missed=len(A) - len(both), false=len([k for k in Lm if k not in A]),
                rank1=int((ranks <= 1).sum()), rank5=int((ranks <= 5).sum()),
                covers=sum(1 for k in A if set(A[k][1]) & Sm),
                corr=float(np.corrcoef(dv[g].ravel(), dAC[g].ravel())[0, 1]),
                err_p99=float(np.percentile(e, 99)), err_max=float(e.max()))


if __name__ == "__main__":
    out = {}
    for lam in (0.8, 1.0):
        z = np.load(f"ac_loads_{lam}.npz")
        K, J, Vm = z["K"], z["J"], z["Vm"].astype(float)
        P = [(int(a), int(b)) for a, b in zip(K, J)]
        lin, c, info = build_linearized("case118", lam)
        pq = c.pq; V0 = np.abs(c.V0)[pq]
        dAC = Vm[:, pq] - V0[None, :]
        conv = ~np.isnan(dAC).any(axis=1)
        lim = {-1: V0 - 0.95, 1: 1.05 - V0}
        crit = [(i, s) for i in range(len(pq)) for s in (1, -1) if lim[s][i] >= 0]
        # rev3 linearized model
        xk, xj, det = lin.pair_x(K, J)
        dL = np.einsum('mns,ns->nm', lin.Wt[:, K, :], xk) + np.einsum('mns,ns->nm', lin.Wt[:, J, :], xj)
        gL = np.abs(det) > 1e-9
        Gam = lin.coupling(K, J)
        row = dict(rev3=dict(fid=fidelity(dL, gL, dAC, conv, crit, lim, P),
                             Gamma_median=float(np.median(Gam)), Gamma_ge1=float((Gam >= 1).mean())))
        for tag, ch in (("E_series", False), ("E_charging", True)):
            t0 = time.time()
            m = EModel(lam, c=c, charging=ch)
            r = analyze(m, K, J)
            ok = r["pd_ok"]
            cG = r["cG"]
            viol = np.abs(r["inter"]) > r["bound"] * (1 + 1e-9) + 1e-12
            valid = ok & (cG < 1)
            ratio = np.where(valid[:, None] & (r["bound"] > 1e-9), np.abs(r["inter"]) / r["bound"], 0)
            # direct check on a sample
            rng = np.random.default_rng(1); smp = rng.choice(np.where(ok)[0], 200, replace=False)
            derr = max(np.abs(m.Lv @ m.dz_direct((K[n], J[n])) - r["dV"][n]).max() for n in smp)
            row[tag] = dict(
                A_min_eig=float(np.linalg.eigvalsh(m.A)[0]),
                singles_PD=int(r["inert_single"].sum()), pairs=len(K), pairs_PD=int(ok.sum()),
                notPD_pairs=[P[n] for n in np.where(~ok)[0]][:20],
                cos_lt1_among_PD=float((cG[ok] < 1).mean()), cos_median=float(np.median(cG[ok])),
                cos_p99=float(np.percentile(cG[ok], 99)), cos_max_PD=float(cG[ok].max()),
                strong_frac={str(eps): float((cG[ok] > eps).mean()) for eps in (0.02, 0.05, 0.1)},
                bound_violations=int(viol[valid].sum()), max_ratio=float(ratio.max()),
                direct_err=float(derr),
                fid=fidelity(r["dV"], ok, dAC, conv, crit, lim, P),
                secs=time.time() - t0)
            np.savez_compressed(f"e_{tag}_{lam}.npz", dV=r["dV"].astype(np.float32), cG=cG, ok=ok)
            print(lam, tag, json.dumps({k: v for k, v in row[tag].items()}, indent=0), flush=True)
        print(lam, 'rev3', json.dumps(row['rev3']), flush=True)
        out[str(lam)] = row
    json.dump(out, open("estudy_118.json", "w"), indent=1)
