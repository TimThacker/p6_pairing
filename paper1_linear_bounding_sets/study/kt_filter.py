"""Baseline: iterative certified filtering in the manner of Kaplunovich and
Turitsyn [14], as reconstructed for this comparison.

Sequences are (first i, second j). With post-i flows F_k^i = f_k + d_ki f_i and the
post-i LODF d^i_kj = (d_kj + d_ki d_ij)/(1 - kappa_ij), the post-(i,j) flow is
F_k^i + d^i_kj F_j^i  (exact, eq. (12) of [14]).

Two candidate sets are kept for every first outage i:
  C_i  monitored branches k not yet certified safe for any j in P_i,
  P_i  second outages j not yet certified safe for any k in C_i.
Stage A certifies (i,k) when
  |F_k^i| + (max_{j in P_i} |d_kj| + |d_ki| max_{j in P_i} |d_ij|) / (1 - kbar_i)
            * max_{j in P_i} |F_j^i|  <=  R_k ,     kbar_i = max_{j in P_i} kappa_ij .
Stage B certifies (i,j) when, for every k in C_i,
  |F_k^i| + (|d_kj| + |d_ki||d_ij|) / (1 - kappa_ij) |F_j^i|  <=  R_k ,
evaluated through max_{k in C_i} of the two normalized terms.
The stages alternate until neither set changes; every remaining triple (i,j,k)
is then evaluated exactly. Islanding pairs are excluded as in the main study.
"""
import sys, time, json
import numpy as np
from study import setup


def top3_excl(M, axis):
    """indices/values of the three largest entries along `axis` (for exclusions)."""
    idx = np.argsort(-M, axis=axis)
    idx = np.take(idx, [0, 1, 2], axis=axis)
    val = np.take_along_axis(M, idx, axis=axis)
    return idx, val


def run(name, lam, max_iter=20, c=None):
    if c is None:
        c = setup(name)
    t0 = time.time()
    D, R, nl, E = c["D"], c["R"], c["nl"], c["E"]
    f = lam * c["f"]
    nE = len(E)
    pos = -np.ones(nl, int); pos[E] = np.arange(nE)
    aD = np.abs(np.nan_to_num(D[:, E]))            # |d_kj|, k in all, j in E
    kap = np.nan_to_num(D[np.ix_(E, E)] * D[np.ix_(E, E)].T)   # kappa_ij (i,j in E)
    np.fill_diagonal(kap, 0.0)
    isl = (1 - kap) < 1e-9
    F1 = f[:, None] + np.nan_to_num(D[:, E]) * f[E][None, :]   # post-i flows, k x i
    F1[E, np.arange(nE)] = 0.0
    aF1 = np.abs(F1)
    # ---- iteration 0: P_i = all non-islanding j != i (shared structure) ----
    P = ~isl
    np.fill_diagonal(P, False)                      # P[i, jpos]
    # stage A, first pass with global maxima (exclusion of k handled by top-3)
    ia, va = top3_excl(aD, axis=1)                  # per k: largest |d_kj| over j in E
    dij = np.abs(np.nan_to_num(D[np.ix_(E, E)])); np.fill_diagonal(dij, 0.0)
    ib, vb = top3_excl(np.where(P, dij, 0.0), axis=1)        # per i: largest |d_ij|
    iF, vF = top3_excl(np.where(P.T, aF1[E, :], 0.0), axis=0)  # per i: largest |F_j^i|
    kbar = np.where(P, kap, 0.0).max(axis=1)
    k_all = np.arange(nl)

    def mx_excl(idx, val, excl_a, excl_b):
        # value of the largest entry whose index differs from excl_a and excl_b
        out = val[..., 0].copy()
        for t in (0, 1):
            bad = (idx[..., t] == excl_a) | (idx[..., t] == excl_b)
            out = np.where(bad, np.where(bad, val[..., t + 1], out), out)
            if t == 0:
                keep = ~bad
            else:
                out = np.where(keep, val[..., 0], out)
        return out

    # max_{j != i,k} |d_kj| for all (k,i): k x i
    Ek = pos[k_all]                                  # position of k in E (or -1)
    A1 = np.empty((nl, nE)); B1 = np.empty((nl, nE)); C1 = np.empty((nl, nE))
    for ii in range(nE):
        # |d_kj| max over j excluding i and k
        idxk, valk = ia, va
        ex_i, ex_k = ii, Ek
        v = valk[:, 0].copy()
        b0 = (idxk[:, 0] == ex_i) | (idxk[:, 0] == ex_k)
        b1 = (idxk[:, 1] == ex_i) | (idxk[:, 1] == ex_k)
        v = np.where(b0, np.where(b1, valk[:, 2], valk[:, 1]), v)
        A1[:, ii] = v
        # max_j |d_ij| excluding k
        b0 = ib[ii, 0] == Ek; b1 = ib[ii, 1] == Ek
        B1[:, ii] = np.where(b0, np.where(b1, vb[ii, 2], vb[ii, 1]), vb[ii, 0])
        b0 = iF[0, ii] == Ek; b1 = iF[1, ii] == Ek
        C1[:, ii] = np.where(b0, np.where(b1, vF[2, ii], vF[1, ii]), vF[0, ii])
    dki = aD                                         # |d_ki| as k x i
    bound = aF1 + (A1 + dki * B1) / np.maximum(1 - kbar[None, :], 1e-12) * C1
    C = bound > R[:, None]
    C[E, np.arange(nE)] = False                      # the outaged branch itself
    hist = [(int(C.sum()), int(P.sum()))]
    nbound = int(nl) * int(nE)          # stage A, first pass
    Rinv = 1.0 / R
    for it in range(max_iter):
        changed = False
        # ---- stage B: filter P_i using C_i ----
        for ii in range(nE):
            ks = np.where(C[:, ii])[0]
            js = np.where(P[ii])[0]
            if len(ks) == 0:
                if len(js):
                    P[ii, :] = False; changed = True
                continue
            if len(js) == 0:
                continue
            Ej = E[js]
            nbound += len(ks) * len(js)
            den = 1 - kap[ii, js]
            # per (k,j) bound, normalized by R_k, maximized over k in C_i
            t1 = aF1[ks, ii] * Rinv[ks]                               # |F_k^i|/R_k
            g = (aD[np.ix_(ks, js)] + dki[ks, ii][:, None] * dij[ii, js][None, :]) * Rinv[ks][:, None]
            val = t1[:, None] + g / den[None, :] * aF1[Ej, ii][None, :]
            # j == k excluded
            val[ks[:, None] == Ej[None, :]] = 0.0
            keep = (val > 1).any(axis=0)
            if not keep.all():
                P[ii, js[~keep]] = False; changed = True
        # ---- stage A: filter C_i using P_i (recompute maxima over P_i) ----
        for ii in range(nE):
            ks = np.where(C[:, ii])[0]
            js = np.where(P[ii])[0]
            if len(ks) == 0:
                continue
            if len(js) == 0:
                C[:, ii] = False; changed = True
                continue
            Ej = E[js]
            nbound += len(ks) * len(js)
            M = aD[np.ix_(ks, js)].copy()
            M[ks[:, None] == Ej[None, :]] = 0.0
            a1 = M.max(axis=1)
            dd = np.broadcast_to(dij[ii, js], (len(ks), len(js))).copy()
            dd[ks[:, None] == Ej[None, :]] = 0.0
            b1 = dd.max(axis=1)
            ff = np.broadcast_to(aF1[Ej, ii], (len(ks), len(js))).copy()
            ff[ks[:, None] == Ej[None, :]] = 0.0
            c1 = ff.max(axis=1)
            kb = kap[ii, js].max()
            bnd = aF1[ks, ii] + (a1 + dki[ks, ii] * b1) / max(1 - kb, 1e-12) * c1
            drop = bnd <= R[ks]
            if drop.any():
                C[ks[drop], ii] = False; changed = True
        hist.append((int(C.sum()), int(P.sum())))
        if not changed:
            break
    t_filter = time.time() - t0
    # ---- exact evaluation of every remaining triple (unordered pair, k) ----
    t1 = time.time()
    vkeys = []
    for ii in range(nE):
        ks = np.where(C[:, ii])[0]; js = np.where(P[ii])[0]
        if len(ks) == 0 or len(js) == 0:
            continue
        i = E[ii]; Ej = E[js]
        den = 1 - kap[ii, js]
        for c0 in range(0, len(ks), 512):            # bounded memory
            kk = ks[c0:c0 + 512]
            dk = (np.nan_to_num(D[np.ix_(kk, Ej)]) + np.nan_to_num(D[kk, i])[:, None] * np.nan_to_num(D[i, Ej])[None, :]) / den[None, :]
            val = F1[kk, ii][:, None] + dk * F1[Ej, ii][None, :]
            vm = (kk[:, None] != Ej[None, :]) & (np.abs(val) > R[kk][:, None] + 1e-12)
            if vm.any():
                lo = np.minimum(ii, js).astype(np.int64); hi = np.maximum(ii, js).astype(np.int64)
                key = ((lo * nE + hi)[None, :] * nl + kk[:, None].astype(np.int64))
                vkeys.append(key[vm])
    vk = np.unique(np.concatenate(vkeys)) if vkeys else np.array([], np.int64)
    pairid, mm = vk // nl, vk % nl
    lo, hi = pairid // nE, pairid % nE
    viol = sorted(zip(E[lo].tolist(), E[hi].tolist(), mm.tolist()))
    # number of distinct (unordered pair, k) triples evaluated, by inclusion-exclusion
    Cf = C[E, :].astype(np.float32)                 # [jpos, ipos]: branch E[jpos] in C_i
    nC = C.sum(axis=0).astype(np.float64)           # |C_i|
    Pf = P.astype(np.float64)
    Cfull = C.astype(np.float32)
    inter = (Cfull.T @ Cfull).astype(np.float64)    # |C_i & C_j|
    jinCi = Cf.T.astype(np.float64)                 # [i, j] = 1 if branch E[j] in C_i
    both = Pf * Pf.T
    tot = (Pf * (nC[:, None] - jinCi)).sum()        # ordered triples evaluated
    dup = (both * inter).sum() / 2.0                # C_i never contains branch i
    n_trip = int(round(tot - dup))
    worst = {}
    t_eval = time.time() - t1
    return dict(name=name, lam=lam, iters=len(hist) - 1, hist=hist, triples=n_trip, bound_evals=nbound,
                viol_triples=len(viol), t_filter=t_filter, t_eval=t_eval,
                worst={f"{k},{s}": v for (k, s), v in worst.items()}, viol=sorted(viol))


if __name__ == "__main__":
    name = sys.argv[1]
    lams = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0.8]
    c = setup(name)
    out = []
    for lam in lams:
        r = run(name, lam, c=c)
        # exactness check against brute force: every violating (pair, branch) found
        from study import brute_force
        D, f, R = c["D"], lam * c["f"], c["R"]
        K, J = c["K"][~c["island"]], c["J"][~c["island"]]
        den = 1 - D[K, J] * D[J, K]
        nv = 0; missed = 0
        vs = set(map(tuple, r["viol"]))
        for m in range(c["nl"]):
            v = f[m] + ((D[m, K] + D[m, J] * D[J, K]) * f[K] + (D[m, J] + D[m, K] * D[K, J]) * f[J]) / den
            v[(K == m) | (J == m)] = 0.0
            for t in np.where(np.abs(v) > R[m] + 1e-12)[0]:
                nv += 1
                if (int(K[t]), int(J[t]), m) not in vs:
                    missed += 1
        r.update(bf_viol_triples=nv, missed=missed)
        r.pop("viol"); r.pop("worst")
        print(r, flush=True)
        out.append(r)
        json.dump(out, open(f"kt_{name}.json", "w"))
