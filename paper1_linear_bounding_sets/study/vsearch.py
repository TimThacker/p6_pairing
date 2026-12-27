"""P6 voltage pairs in a linear voltage model: brute force versus best-first search.

Criteria: for every PQ bus i and direction s (+1 rise, -1 drop), pair p violates
(i, s) when s*dV_i(p) > delta_i^s, with absolute limits V_min = 0.95 and
V_max = 1.05 p.u.: delta_i^- = V0_i - 0.95, delta_i^+ = 1.05 - V0_i at the base
voltages of each loading.  Criteria already violated in the base case are not
attributable to P6 and are excluded.

Interaction bound (Section V of the paper): with E = blockantidiag(E_kj, E_jk),
E_kj = M_k^{-1} G_k A_kj and gamma = ||E|| < 1,
  |dV_i^{kj} - dV_i^k - dV_i^j| <= ||W_{i,O}|| * gamma/(1-gamma) * ||x^s_O||
                                 <= sqrt(2) zbar_i * omega * (||x_k|| + ||x_j||)  for gamma <= eps,
with zbar_i = max_o ||W_{i,o}|| and omega = eps/(1-eps).
"""
import heapq, json, sys, time
TIECAP = 20000
import numpy as np
from study import setup
from run_all_lib import min_hitting_set


def prepare(model, K, J, chunk=200000):
    n = len(K)
    gam = np.empty(n); X = np.empty((n, 8)); det = np.empty(n)
    for a in range(0, n, chunk):
        k, j = K[a:a + chunk], J[a:a + chunk]
        gam[a:a + chunk] = model.coupling(k, j)
        xk, xj, d = model.pair_x(k, j)
        X[a:a + chunk, :4] = xk; X[a:a + chunk, 4:] = xj; det[a:a + chunk] = d
    yk = np.linalg.norm(X[:, :4] - model.xs[K], axis=1)
    yj = np.linalg.norm(X[:, 4:] - model.xs[J], axis=1)
    nk = np.linalg.norm(model.xs[K], axis=1); nj = np.linalg.norm(model.xs[J], axis=1)
    # block-wise interaction ratio: weak pairs have ||y_k|| <= eps ||x_k|| and ||y_j|| <= eps ||x_j||
    eta = np.maximum(np.where(nk > 0, yk / np.maximum(nk, 1e-300), np.where(yk > 0, np.inf, 0.0)),
                     np.where(nj > 0, yj / np.maximum(nj, 1e-300), np.where(yj > 0, np.inf, 0.0)))
    return gam, X, det, eta, np.stack([yk, yj], 1)


def brute(model, K, J, X, valid, mon_idx, limits, chunk_buses=8):
    """Exact worst value and tie sets of every criterion over valid pairs."""
    out = {}
    viol = np.zeros(len(K), bool)
    Kv, Jv, Xv = K[valid], J[valid], X[valid]
    idx = np.where(valid)[0]
    for i in mon_idx:
        Wi = model.Wt[i]
        v = np.einsum('ns,ns->n', Wi[Kv], Xv[:, :4]) + np.einsum('ns,ns->n', Wi[Jv], Xv[:, 4:])
        for s in (1, -1):
            w = s * v
            t = int(np.argmax(w)); wm = float(w[t])
            ties = np.where(w >= wm - 1e-9 * max(1.0, abs(wm)))[0]
            out[(int(i), s)] = (wm, [(int(Kv[u]), int(Jv[u])) for u in ties[:TIECAP]])
            if limits[s][i] >= 0:
                viol[idx[w > limits[s][i] + 1e-12]] = True
    return out, int(viol.sum())


class VSearcher:
    def __init__(self, model, E, K, J, eta, ynorm, X, valid, eps, island=()):
        self.m, self.eps = model, eps
        self.omega = eps
        self.E = E
        self.xn = np.linalg.norm(model.xs, axis=1)                   # ||x_k||
        self.wn = np.linalg.norm(model.Wt, axis=2)                    # nmon x nl : ||W_{i,o}||
        self.zbar = self.wn[:, E].max(axis=1)
        strong = valid & (eta > eps)
        self.sK, self.sJ = K[strong], J[strong]
        self.sy = ynorm[strong]                    # (||y_k||, ||y_j||) of strong pairs
        self.sX = X[strong]
        self.strong_set = set(zip(self.sK.tolist(), self.sJ.tolist()))
        self.bad_set = set(zip(K[~valid].tolist(), J[~valid].tolist())) | set(island)
        self.pidx = {p: n for n, p in enumerate(zip(K.tolist(), J.tolist()))}
        self.X = X
        self.n_strong = int(strong.sum())
        self.bound_work = 0

    def value(self, i, k, j):
        n = self.pidx[(k, j)]
        x = self.X[n]
        Wi = self.m.Wt[i]
        return float(Wi[k] @ x[:4] + Wi[j] @ x[4:])

    def search(self, i, s, lim):
        m = self.m; E = self.E
        dv = m.dVs[i]
        w = s * dv[E] + self.omega * self.wn[i, E] * self.xn[E]
        order = np.argsort(-w); ws, Es = w[order], E[order]
        caps = (s * dv[self.sK] + s * dv[self.sJ]
                + self.wn[i, self.sK] * self.sy[:, 0] + self.wn[i, self.sJ] * self.sy[:, 1])
        self.bound_work += len(E) + len(caps)
        so = np.argsort(-caps)
        sK, sJ, caps = self.sK[so], self.sJ[so], caps[so]
        si = 0
        heap = [(-(ws[0] + ws[1]), 0, 1)]; seen = {(0, 1)}
        L, arg = -np.inf, None; nw = ns = 0; n = len(Es)
        while True:
            wb = -heap[0][0] if heap else -np.inf
            sb = caps[si] if si < len(caps) else -np.inf
            if max(wb, sb) <= max(L, lim):
                break
            if sb >= wb:
                k, j = int(sK[si]), int(sJ[si]); si += 1
                v = s * self.value(i, k, j); ns += 1
            else:
                _, a, b = heapq.heappop(heap)
                for (x, y) in ((a, b + 1), (a + 1, b)):
                    if x < y < n and (x, y) not in seen:
                        seen.add((x, y)); heapq.heappush(heap, (-(ws[x] + ws[y]), x, y))
                k, j = int(Es[a]), int(Es[b])
                key = (min(k, j), max(k, j))
                if key in self.strong_set or key in self.bad_set:
                    continue
                v = s * self.value(i, key[0], key[1]); nw += 1; k, j = key
            if v > L:
                L, arg = v, (min(k, j), max(k, j))
        return L, arg, nw, ns


def limits_abs(V0, vmin=0.95, vmax=1.05):
    return {-1: V0 - vmin, 1: vmax - V0}


def limits_from(model, E, alpha=1.25):
    """Relative limits (thermal-style rule); kept for reference, not used in the paper."""
    lim = {}
    for s in (1, -1):
        mx = np.maximum((s * model.dVs[:, E]).max(axis=1), 0.0)
        lim[s] = alpha * np.maximum(mx, np.percentile(mx, 25))
    return lim


def run(name, tag, model_builder, lams=(0.8, 1.0), eps_list=(0.02,), bf=True, bf_buses=None):
    d = setup(name)
    E = d["E"]
    ok = ~d["island"]; K, J = d["K"][ok], d["J"][ok]
    isl = list(zip(d["K"][~ok].tolist(), d["J"][~ok].tolist()))
    m1 = model_builder(name, 1.0)
    res = dict(name=tag, pairs=int(len(K)), runs=[])
    for lam in lams:
        t0 = time.time()
        m = m1 if lam == 1.0 else model_builder(name, lam)
        t_model = time.time() - t0
        t0 = time.time(); gam, X, det, eta, ynorm = prepare(m, K, J); t_prep = time.time() - t0
        valid = (np.abs(det) > 1e-6) & ~m.sing[K] & ~m.sing[J]
        lim = limits_abs(m.V0)
        crit = [(int(i), s) for i in range(m.Wt.shape[0]) for s in (1, -1) if lim[s][i] >= 0]
        mon = np.arange(m.Wt.shape[0])
        if bf:
            t0 = time.time()
            bmon = mon if bf_buses is None else bf_buses
            bfres, nviol = brute(m, K, J, X, valid, bmon, lim); t_bf = time.time() - t0
        for eps in eps_list:
            t0 = time.time()
            S = VSearcher(m, E, K, J, eta, ynorm, X, valid, eps, island=isl)
            out = {}
            for (i, s) in crit:
                out[(i, s)] = S.search(i, s, lim[s][i])
            t_s = time.time() - t0
            viol = [k for k, v in out.items() if v[0] > lim[k[1]][k[0]] + 1e-12]
            row = dict(lam=lam, eps=eps, pq=int(len(mon)), pairs_valid=int(valid.sum()), criteria=len(crit),
                       base_violated_criteria=2 * len(mon) - len(crit), violated=len(viol),
                       evals=int(sum(v[2] + v[3] for v in out.values())),
                       evals_strong=int(sum(v[3] for v in out.values())),
                       n_strong=S.n_strong, bound_work=S.bound_work, t_search=t_s, t_prep=t_prep,
                       t_model=t_model, collapse_pairs=int((~valid).sum()),
                       S_search=len({out[k][1] for k in viol}),
                       gamma_ge1=int((gam[valid] >= 1).sum()))
            if bf:
                bad = 0; vk = []
                for key, (val, ties) in bfres.items():
                    i, s = key
                    if lim[s][i] < 0: continue
                    if val > lim[s][i] + 1e-12:
                        vk.append(key)
                        if key not in out or abs(out[key][0] - val) > 1e-8: bad += 1
                    elif key in out and out[key][0] > lim[s][i] + 1e-12 and (bf_buses is None):
                        bad += 1
                row.update(bf_violated=len(vk), viol_pairs=nviol, mismatches=bad,
                           S_min=min_hitting_set([bfres[k][1] for k in vk]) if vk else 0,
                           bf_evals=int(valid.sum()) * len(bmon), t_brute=t_bf,
                           max_ties=max((len(bfres[k][1]) for k in vk), default=0))
            print(tag, row, flush=True)
            res["runs"].append(row)
    return res


if __name__ == "__main__":
    from lmodel import build_linearized
    name, tag = sys.argv[1], sys.argv[2]
    kind = sys.argv[3] if len(sys.argv) > 3 else "linearized"
    lams = tuple(float(x) for x in sys.argv[4].split(",")) if len(sys.argv) > 4 else (0.8, 1.0)
    eps_list = tuple(float(x) for x in sys.argv[5].split(",")) if len(sys.argv) > 5 else (0.02,)
    bf = (sys.argv[6] != "nobf") if len(sys.argv) > 6 else True
    if kind == "linearized":
        def builder(n, l):
            m, c, info = build_linearized(n, l)
            m.V0 = info["Vbase"]
            return m
    else:
        from vmodel import QVModel
        from lmodel import LinModel

        def builder(n, l):
            q = QVModel(n, l)
            # embed the 2x2 decoupled blocks in the generic 4x4 algebra
            nl = q.nl
            rows = np.zeros((nl, 4), int); cols = np.zeros((nl, 4), int)
            rows[:, :2] = q.term; cols[:, :2] = q.term
            G = np.zeros((nl, 4, 4)); G[:, :2, :2] = q.G
            qq = np.zeros((nl, 4)); qq[:, :2] = q.q
            m = LinModel(q.Z, q.Z, rows, cols, G, qq); m.V0 = q.V0
            return m
    res = run(name, tag, builder, lams, eps_list, bf)
    json.dump(res, open(f"vres_{tag}_{kind}.json", "w"), indent=1)
