"""The energy model: a symmetric linear AC model with voltage magnitudes (paper Sec. V-B).

Construction (rectangular coordinates ``x = (e, f)``, ``V = e + jf``)
--------------------------------------------------------------------
* ``Y0`` = Ybus with every series admittance ``y`` replaced by ``j Im y`` and all
  conductances removed, so ``B = -j Y0`` is Hermitian (also with phase shifters).
* Network energy ``w(x) = -1/2 V^H B V`` -- an exact quadratic form.
* ``W(x) = w(x) - sum_{i != slack} P_i theta_i(x) - sum_{i in PQ} Q_i ln|V_i|`` with the
  injections taken from the solved AC base (base conductance losses held fixed), so the
  AC base ``x_b`` is a critical point of ``W``.
* Voltage-controlled buses carry ``|V_i| = V_set``; the free coordinate there is the
  displacement along the circle, with multiplier ``mu_i = -Q_i / V_i^2``.
* ``H = P^T Hess(L) P`` (``P`` = basis of free coordinates). One Newton step on
  ``grad (W - sum_{o in O} w_o)`` from ``x_b`` is ``H_-O dz = P^T sum_o K_o x_b``: a
  low-rank outage model with branch terms ``K_o = U_o Sigma_o U_o^T``.

Two implementations
-------------------
* :class:`EModel` -- dense, one object per case, easy to read (IEEE 118 notebooks).
  Attribute ``A`` is the system matrix the paper calls ``H``.
* :func:`build` / :func:`coupling` / :func:`pair_solve` / :class:`Searcher` / :func:`run`
  -- the vectorized version that produced Table II (``paper1_linear_bounding_sets/study/esearch.py``).

Line charging: by default an outage removes the line's charging too (``charging=True``),
which makes ``Sigma_o`` indefinite; then ``c_kj < 1`` is checked, not guaranteed.
``charging=False`` keeps charging connected ("series" variant), giving PSD branch terms.
"""
import heapq
import json
import time

import numpy as np
import scipy.sparse as sp

from ..nonlinear.ac import ACCase
from .hitting import min_hitting_set as min_hitting_set_safe
from .search import setup

__all__ = ["hess_theta", "hess_lnr", "EModel", "build", "Xcross", "coupling",
           "pair_solve", "brute", "Searcher", "run", "R"]


def hess_theta(e, f):
    r4 = (e * e + f * f) ** 2
    return np.array([[2 * e * f, f * f - e * e], [f * f - e * e, -2 * e * f]]) / r4


def hess_lnr(e, f):
    r4 = (e * e + f * f) ** 2
    return np.array([[f * f - e * e, -2 * e * f], [-2 * e * f, e * e - f * f]]) / r4


class EModel:
    def __init__(self, lam=1.0, name="case118", charging=True, c=None):
        c = ACCase(lam, name=name) if c is None else c
        self.c = c
        nb = c.nb
        Y, _, _ = c.ybus(())
        Y = Y.toarray()
        self.B = B = Y.imag
        V = c.V0
        self.V = V
        e, f = V.real, V.imag
        Sll = V * np.conj(1j * B @ V)          # lossless-network withdrawal at x_b
        P, Q = Sll.real, Sll.imag
        # full coordinates: [e (nb), f (nb)]
        H = np.zeros((2 * nb, 2 * nb))
        H[:nb, :nb] = -B
        H[nb:, nb:] = -B
        pq, pv = c.pq, c.pv
        for i in range(nb):
            if i == c.ref:
                continue
            idx = [i, nb + i]
            D = -P[i] * hess_theta(e[i], f[i])
            if i in c.pq_set:
                D = D - Q[i] * hess_lnr(e[i], f[i])
            else:  # PV: multiplier of 1/2(|x|^2 - V^2)
                D = D + (-Q[i] / abs(V[i]) ** 2) * np.eye(2)
            H[np.ix_(idx, idx)] += D
        self.H = H
        # free-coordinate basis
        cols = []
        self.zpos = {}
        for i in range(nb):
            if i == c.ref:
                continue
            if i in c.pq_set:
                for d in (i, nb + i):
                    v = np.zeros(2 * nb); v[d] = 1.0; cols.append(v)
            else:
                v = np.zeros(2 * nb); v[i] = -f[i] / abs(V[i]); v[nb + i] = e[i] / abs(V[i]); cols.append(v)
        self.P = np.array(cols).T                     # 2nb x nz
        self.A = self.P.T @ H @ self.P
        self.Ainv = np.linalg.inv(self.A)
        self.xfull = np.concatenate([e, f])
        # branch stamps
        self.nl = c.nl
        self.U, self.Sig, self.z = [], [], []
        for o in range(c.nl):
            Yo, _, _ = c.ybus((o,))
            Bo = B - Yo.toarray().imag               # branch contribution to Im(Y)
            a, b = int(c.f[o]), int(c.t[o])
            T = np.array([a, b])
            K2 = -Bo[np.ix_(T, T)]                   # network Hessian of w_o on (e) and (f)
            if not charging:
                # series part only: rank-one in the differential direction
                y = 1 / (c.branch[o, 2] + 1j * c.branch[o, 3])
                tau = c.branch[o, 8].real or 1.0
                bser = -y.imag
                ah = np.array([1 / tau, -1.0])
                K2 = bser * np.outer(ah, ah)
            lam_, vec = np.linalg.eigh(K2)
            keep = np.abs(lam_) > 1e-10 * np.abs(lam_).max()
            Us, Sg, zs = [], [], []
            for l, m in zip(lam_[keep], vec[:, keep].T):
                for blk in (0, nb):
                    u = np.zeros(2 * nb); u[blk + T] = m
                    Us.append(u); Sg.append(l)
            Uf = np.array(Us).T
            self.U.append(self.P.T @ Uf)
            self.Sig.append(np.array(Sg))
            self.z.append(Uf.T @ self.xfull)
        # monitored: PQ voltage magnitudes
        L = np.zeros((len(pq), 2 * nb))
        for n, i in enumerate(pq):
            L[n, i] = e[i] / abs(V[i]); L[n, nb + i] = f[i] / abs(V[i])
        self.Lv = L @ self.P                          # npq x nz
        self.Psi = self.Lv @ self.Ainv                # npq x nz

    # ---- exact pair algebra ----
    def M(self, O):
        U = np.hstack([self.U[o] for o in O])
        S = np.concatenate([self.Sig[o] for o in O])
        return np.diag(1 / S) - U.T @ self.Ainv @ U, U

    def dz(self, O):
        M, U = self.M(O)
        z = np.concatenate([self.z[o] for o in O])
        return self.Ainv @ U @ np.linalg.solve(M, z)

    def dz_direct(self, O):
        A = self.A.copy(); rhs = np.zeros(len(A))
        for o in O:
            A -= self.U[o] @ np.diag(self.Sig[o]) @ self.U[o].T
            rhs += self.U[o] @ (self.Sig[o] * self.z[o])
        return np.linalg.solve(A, rhs)

    def dV(self, O):
        return self.Lv @ self.dz(O)


R = 4


def build(c, charging=True):
    """Vectorized energy model of an :class:`ACCase` (all branch terms padded to rank R=4)."""
    from pandapower.pypower.makeYbus import makeYbus
    nb = c.nb
    bus = c.bus.copy(); br = c.branch.copy()
    bus[:, 4] = 0                                     # GS -> fixed injections
    r, x = br[:, 2].real, br[:, 3].real
    bser = x / (r ** 2 + x ** 2)
    br[:, 2] = 0; br[:, 3] = 1 / bser
    if br.shape[1] > 25:                               # pandapower extra columns
        br[:, 21] = 0; br[:, 22] = 0; br[:, 23] = 0; br[:, 24] = 0; br[:, 25] = 0
    Yll, Yf_, Yt_ = makeYbus(c.base, bus, br)
    Yf_, Yt_ = sp.csr_matrix(Yf_), sp.csr_matrix(Yt_)
    Yll = sp.csr_matrix(Yll)
    Bh = (-1j * Yll).toarray()                        # Hermitian
    assert np.abs(Bh - Bh.conj().T).max() < 1e-8
    Br, Bi = Bh.real, Bh.imag
    V = c.V0; e, f = V.real, V.imag
    S = V * np.conj(Yll @ V); P, Q = S.real, S.imag
    H = np.zeros((2 * nb, 2 * nb))
    H[:nb, :nb] = -Br; H[:nb, nb:] = Bi; H[nb:, :nb] = -Bi; H[nb:, nb:] = -Br
    cols, cvals = [], []                              # free basis: list of (coords, values)
    fpos = -np.ones((nb, 2), int)
    for i in range(nb):
        if i == c.ref:
            continue
        idx = [i, nb + i]
        D = -P[i] * hess_theta(e[i], f[i])
        if i in c.pq_set:
            D = D - Q[i] * hess_lnr(e[i], f[i])
            fpos[i] = [len(cols), len(cols) + 1]
            cols += [[i], [nb + i]]; cvals += [[1.0], [1.0]]
        else:
            D = D + (-Q[i] / abs(V[i]) ** 2) * np.eye(2)
            fpos[i, 0] = len(cols)
            cols.append([i, nb + i]); cvals.append([-f[i] / abs(V[i]), e[i] / abs(V[i])])
        H[np.ix_(idx, idx)] += D
    nz = len(cols)
    rr = np.concatenate(cols); cc = np.concatenate([[k] * len(v) for k, v in enumerate(cols)])
    Pm = sp.csr_matrix((np.concatenate(cvals), (rr, cc)), shape=(2 * nb, nz))
    A = (Pm.T @ sp.csr_matrix(H) @ Pm).toarray()
    A = 0.5 * (A + A.T)
    Amin = float(np.linalg.eigvalsh(A)[0])
    Ainv = np.linalg.inv(A)
    xfull = np.concatenate([e, f])
    # branch stamps (Hermitian 2x2 on terminals, real 4x4 form)
    if not charging:
        brs = br.copy(); brs[:, 4] = 0
        _, Yf_, Yt_ = makeYbus(c.base, bus, brs)
        Yf_, Yt_ = sp.csr_matrix(Yf_), sp.csr_matrix(Yt_)
    fb, tb = c.f, c.t
    yff = np.asarray(Yf_[np.arange(c.nl), fb]).ravel(); yft = np.asarray(Yf_[np.arange(c.nl), tb]).ravel()
    ytf = np.asarray(Yt_[np.arange(c.nl), fb]).ravel(); ytt = np.asarray(Yt_[np.arange(c.nl), tb]).ravel()
    nl = c.nl
    idx = np.zeros((nl, 4), int); Uc = np.zeros((nl, 4, R)); sig = np.ones((nl, R)); z = np.zeros((nl, R))
    Pd = Pm.toarray() if nz * nb < 3e7 else None
    for o in range(nl):
        a, b = int(c.f[o]), int(c.t[o])
        Bo = -1j * np.array([[yff[o], yft[o]], [ytf[o], ytt[o]]])     # Hermitian
        K4 = -np.block([[Bo.real, -Bo.imag], [Bo.imag, Bo.real]])     # Hessian of w_o on (e_a,e_b,f_a,f_b)
        lam_, vec = np.linalg.eigh(K4)
        keep = np.abs(lam_) > 1e-9 * np.abs(lam_).max()
        lam_, vec = lam_[keep], vec[:, keep]
        crd = [a, b, nb + a, nb + b]
        fc = sorted(set(int(v) for v in fpos[[a, b]].ravel() if v >= 0))
        sub = Pm[crd][:, fc].toarray()                 # 4 x nfc
        idx[o, :len(fc)] = fc
        Uc[o, :len(fc), :lam_.size] = sub.T @ vec
        sig[o, :lam_.size] = lam_
        z[o, :lam_.size] = vec.T @ xfull[crd]
    # monitored PQ voltage magnitudes: row of Ainv at the PQ free coords, rotated
    pq = c.pq
    Lr = np.zeros((len(pq), nz))
    for n, i in enumerate(pq):
        Lr[n, fpos[i, 0]] = e[i] / abs(V[i]); Lr[n, fpos[i, 1]] = f[i] / abs(V[i])
    Psi = Lr @ Ainv
    PsiU = np.einsum('iok,okr->ior', Psi[:, idx], Uc)  # npq x nl x R
    Xd = np.einsum('okr,okl,ols->ors', Uc, Ainv[idx[:, :, None], idx[:, None, :]], Uc)
    Moo = np.stack([np.diag(1 / sig[o]) for o in range(nl)]) - Xd
    w, v = np.linalg.eigh(Moo)
    npos = (sig > 0).sum(1)
    single_ok = (w > 0).sum(1) == npos
    Mh = np.einsum('oab,ob,ocb->oac', v, 1 / np.sqrt(np.abs(w)), v)
    Js = np.einsum('oab,ob,ocb->oac', v, np.sign(w), v)
    gam = np.einsum('oab,iob->ioa', Mh, PsiU)
    s = np.einsum('oab,ob->oa', Mh, z)
    single = np.einsum('ioa,oab,ob->io', gam, Js, s)
    return dict(Ainv=Ainv, Amin=Amin, idx=idx, Uc=Uc, sig=sig, z=z, PsiU=PsiU, Moo=Moo, Mh=Mh,
                gam=gam, gn=np.linalg.norm(gam, axis=2), s=s, sn=np.linalg.norm(s, axis=1),
                single=single, single_ok=single_ok, npos=npos, V0=np.abs(V)[pq], nz=nz)


def Xcross(m, K, J):
    Ainv, idx, Uc = m["Ainv"], m["idx"], m["Uc"]
    blk = Ainv[idx[K][:, :, None], idx[J][:, None, :]]
    return np.einsum('nkr,nkl,nls->nrs', Uc[K], blk, Uc[J])


def coupling(m, K, J, chunk=200000):
    out = np.empty(len(K))
    for a in range(0, len(K), chunk):
        k, j = K[a:a + chunk], J[a:a + chunk]
        G = np.einsum('nab,nbc,ncd->nad', m["Mh"][k], Xcross(m, k, j), m["Mh"][j])
        out[a:a + chunk] = np.linalg.norm(G, 2, axis=(1, 2))
    return out


def pair_solve(m, K, J):
    n = len(K)
    MO = np.zeros((n, 2 * R, 2 * R))
    MO[:, :R, :R] = m["Moo"][K]; MO[:, R:, R:] = m["Moo"][J]
    X = Xcross(m, K, J)
    MO[:, :R, R:] = -X; MO[:, R:, :R] = -X.transpose(0, 2, 1)
    ok = (np.linalg.eigvalsh(MO) > 0).sum(1) == m["npos"][K] + m["npos"][J]
    zO = np.concatenate([m["z"][K], m["z"][J]], 1)
    x = np.zeros((n, 2 * R))
    x[ok] = np.linalg.solve(MO[ok], zO[ok][:, :, None])[:, :, 0]
    return x, ok


def brute(m, K, J, X, valid, lim, chunk=1):
    out = {}
    Kv, Jv, Xv = K[valid], J[valid], X[valid]
    PsiU = m["PsiU"]
    nviol = np.zeros(len(Kv), bool)
    for i in range(PsiU.shape[0]):
        v = np.einsum('ns,ns->n', PsiU[i][Kv], Xv[:, :R]) + np.einsum('ns,ns->n', PsiU[i][Jv], Xv[:, R:])
        for sgn in (1, -1):
            if lim[sgn][i] < 0:
                continue
            w = sgn * v
            t = int(np.argmax(w)); wm = float(w[t])
            if wm > lim[sgn][i] + 1e-12:
                ties = np.where(w >= wm - 1e-9 * max(1.0, abs(wm)))[0]
                out[(i, sgn)] = (wm, [(int(Kv[u]), int(Jv[u])) for u in ties])
                nviol |= w > lim[sgn][i] + 1e-12
    return out, int(nviol.sum())


class Searcher:
    def __init__(self, m, E, K, J, cG, eps, island):
        self.m, self.E, self.eps = m, E, eps
        self.om = eps / (1 - eps)
        strong = cG > eps
        self.sK, self.sJ, self.scG = K[strong], J[strong], cG[strong]
        self.strong_set = set(zip(self.sK.tolist(), self.sJ.tolist()))
        self.island = island
        self.cache = {}
        self.bad = set()
        self.n_strong = int(strong.sum())
        self.bound_work = 0
        self.ssn = np.sqrt(m["sn"][self.sK] ** 2 + m["sn"][self.sJ] ** 2)

    def x(self, k, j):
        key = (k, j)
        if key not in self.cache:
            xx, ok = pair_solve(self.m, np.array([k]), np.array([j]))
            self.cache[key] = xx[0] if ok[0] else None
        return self.cache[key]

    def value(self, i, k, j):
        x = self.x(k, j)
        if x is None:
            return None
        P = self.m["PsiU"][i]
        return float(P[k] @ x[:R] + P[j] @ x[R:])

    def search(self, i, sgn, lim):
        m, E = self.m, self.E
        d1 = sgn * m["single"][i]
        gn = m["gn"][i]; sn = m["sn"]
        top = E[np.argsort(-d1[E])[:20]]
        t = np.sqrt(np.mean(sn[top] ** 2) / max(np.mean(gn[top] ** 2), 1e-300))
        w = d1[E] + self.om * 0.5 * (t * gn[E] ** 2 + sn[E] ** 2 / t)
        order = np.argsort(-w); ws, Es = w[order], E[order]
        g2 = np.sqrt(gn[self.sK] ** 2 + gn[self.sJ] ** 2) * self.ssn
        with np.errstate(divide='ignore'):
            caps = np.minimum(d1[self.sK] + d1[self.sJ] + g2 * self.scG / (1 - self.scG), g2 / (1 - self.scG))
        caps = np.where(self.scG < 1, caps, np.inf)
        self.bound_work += len(E) + len(caps)
        so = np.argsort(-caps); sK, sJ, caps = self.sK[so], self.sJ[so], caps[so]
        si = 0; n = len(Es)
        heap = [(-(ws[0] + ws[1]), 0, 1)]; seen = {(0, 1)}
        L, arg, nw, ns = -np.inf, None, 0, 0
        seen_v = []
        while True:
            wb = -heap[0][0] if heap else -np.inf
            sb = caps[si] if si < len(caps) else -np.inf
            if max(wb, sb) == -np.inf or max(wb, sb) < max(L - 1e-9 * max(1, abs(L)), lim):
                break
            if sb >= wb:
                k, j = int(sK[si]), int(sJ[si]); si += 1
                if (k, j) in self.island:
                    continue
                v = self.value(i, k, j); ns += 1
            else:
                _, a, b = heapq.heappop(heap)
                for (x, y) in ((a, b + 1), (a + 1, b)):
                    if x < y < n and (x, y) not in seen:
                        seen.add((x, y)); heapq.heappush(heap, (-(ws[x] + ws[y]), x, y))
                k, j = int(Es[a]), int(Es[b]); k, j = min(k, j), max(k, j)
                if (k, j) in self.strong_set or (k, j) in self.island:
                    continue
                v = self.value(i, k, j); nw += 1
            if v is None:
                self.bad.add((k, j)); continue
            v *= sgn
            seen_v.append(((k, j), v))
            if v > L:
                L, arg = v, (k, j)
        ties = [p for (p, vv) in seen_v if vv >= L - 1e-9 * max(1, abs(L))]
        return L, ties, nw, ns


def run(name, lams, eps_list, charging=True, bf=True):
    d = setup(name)
    E = d["E"]
    okp = ~d["island"]; K, J = d["K"][okp], d["J"][okp]
    island = set(zip(d["K"][~okp].tolist(), d["J"][~okp].tolist()))
    res = []
    for lam in lams:
        t0 = time.time()
        c = ACCase(lam, name=name)
        m = build(c, charging)
        t_build = time.time() - t0
        t0 = time.time(); cG = coupling(m, K, J); t_cos = time.time() - t0
        lim = {-1: m["V0"] - 0.95, 1: 1.05 - m["V0"]}
        crit = [(i, s) for i in range(len(m["V0"])) for s in (1, -1) if lim[s][i] >= 0]
        row = dict(case=name, lam=lam, charging=charging, nz=m["nz"], A_min_eig=m["Amin"],
                   singles_not_PD=int((~m["single_ok"][E]).sum()), pairs=int(len(K)), criteria=len(crit),
                   cos_median=float(np.median(cG)), cos_p99=float(np.percentile(cG, 99)),
                   cos_max=float(cG.max()), cos_ge1=int((cG >= 1).sum()), t_build=t_build, t_cos=t_cos)
        if bf:
            t0 = time.time()
            X = np.zeros((len(K), 2 * R)); valid = np.zeros(len(K), bool)
            for a in range(0, len(K), 100000):
                X[a:a + 100000], valid[a:a + 100000] = pair_solve(m, K[a:a + 100000], J[a:a + 100000])
            bfres, nviol = brute(m, K, J, X, valid, lim)
            row.update(t_brute=time.time() - t0, pairs_PD=int(valid.sum()), violating_pairs=nviol,
                       violated=len(bfres), S_min=min_hitting_set_safe([v[1] for v in bfres.values()]),
                       max_ties=max((len(v[1]) for v in bfres.values()), default=0),
                       bf_evals=int(valid.sum()) * len(crit))
            # a priori bound check on all pairs, all buses (vectorized by bus)
            G = valid & (cG < 1)
            Kv, Jv = K[G], J[G]
            ssn = np.sqrt(m["sn"][Kv] ** 2 + m["sn"][Jv] ** 2); fac = cG[G] / (1 - cG[G])
            worst = 0.0; nviolb = 0
            for i in range(len(m["V0"])):
                P = m["PsiU"][i]
                v = np.einsum('ns,ns->n', P[Kv], X[G, :R]) + np.einsum('ns,ns->n', P[Jv], X[G, R:])
                inter = v - m["single"][i, Kv] - m["single"][i, Jv]
                bnd = np.sqrt(m["gn"][i, Kv] ** 2 + m["gn"][i, Jv] ** 2) * fac * ssn
                rat = np.abs(inter) / np.maximum(bnd, 1e-300)
                nviolb += int((np.abs(inter) > bnd * (1 + 1e-9) + 1e-13).sum())
                worst = max(worst, float(rat[bnd > 1e-9].max(initial=0)))
            row.update(bound_violations=nviolb, bound_max_ratio=worst)
        for eps in eps_list:
            t0 = time.time()
            S = Searcher(m, E, K, J, cG, eps, island)
            out = {k: S.search(k[0], k[1], lim[k[1]][k[0]]) for k in crit}
            ts = time.time() - t0
            viol = {k: v for k, v in out.items() if v[0] > lim[k[1]][k[0]] + 1e-12}
            r2 = dict(eps=eps, n_strong=S.n_strong, strong_frac=S.n_strong / len(K),
                      evals=int(sum(v[2] + v[3] for v in out.values())),
                      pair_solves=len(S.cache), t_search=ts, violated_search=len(viol),
                      S_search=min_hitting_set_safe([v[1] for v in viol.values()]) if viol else 0)
            if bf:
                mism = 0
                for k, (val, ties) in bfres.items():
                    if k not in viol or abs(viol[k][0] - val) > 1e-8 or set(viol[k][1]) != set(ties):
                        mism += 1
                mism += len([k for k in viol if k not in bfres])
                r2.update(mismatches=mism, reduction=row["bf_evals"] / max(r2["evals"], 1))
            row.setdefault("search", []).append(r2)
        print(json.dumps(row), flush=True)
        res.append(row)
    return res

