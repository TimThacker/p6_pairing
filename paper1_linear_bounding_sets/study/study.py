"""P6 thermal study: brute force versus certified best-first search (DC model)."""
import heapq, json, sys, time
import numpy as np
from dcmodel import load_case, factors, pair_delta


def setup(name, alpha=1.25, rfloor=0.1, native=None):
    c = factors(load_case(name))
    D, f, nl = c["D"], c["f"], c["nl"]
    E = np.where(~c["bridge"])[0]                      # contingency set
    # N-1 maximum |flow| on each branch over non-bridge single outages
    Dn = np.nan_to_num(D[:, E])
    n1 = np.abs(f[:, None] + Dn * f[E][None, :])
    n1[E, np.arange(len(E))] = np.abs(f[E])            # outaged branch itself
    n1max = np.maximum(np.abs(f), n1.max(axis=1))
    # rating: alpha times the N-1 maximum, floored at alpha times the 25th
    # percentile of the N-1 maxima so lightly loaded branches keep a sensible rating
    R = alpha * np.maximum(n1max, np.percentile(n1max, 25))
    if native is not None:            # native case ratings (column 0/1/2 = A/B/C)
        R = c["rate"][:, native].copy()
    # geometry
    Q = c["Q"]
    xi = np.sqrt(np.maximum(c["b"] * (1 - c["dPhi"]), 0))
    S = np.zeros(nl)
    S[E] = f[E] / np.sqrt(c["b"][E] * (1 - c["dPhi"][E]))
    # unordered pairs over E
    iu, ju = np.triu_indices(len(E), 1)
    K, J = E[iu], E[ju]
    kap = D[K, J] * D[J, K]
    island = (1 - kap) < 1e-9
    cos = Q[K, J] / np.sqrt(Q[K, K] * Q[J, J])
    c.update(E=E, R=R, n1max=n1max, xi=xi, S=S, K=K, J=J, kap=kap,
             island=island, cos=cos, alpha=alpha)
    return c


def brute_force(c, lam):
    """Exact worst value of every criterion over all non-islanding pairs."""
    D, R, nl = c["D"], c["R"], c["nl"]
    f = lam * c["f"]
    K, J = c["K"][~c["island"]], c["J"][~c["island"]]
    den = 1 - D[K, J] * D[J, K]
    fK, fJ, dkj, djk = f[K], f[J], D[K, J], D[J, K]
    out = {}
    viol_pairs = np.zeros(len(K), bool)
    for m in range(nl):
        dmk, dmj = D[m, K], D[m, J]
        v = f[m] + ((dmk + dmj * djk) * fK + (dmj + dmk * dkj) * fJ) / den
        v[(K == m) | (J == m)] = 0.0
        for s in (1, -1):
            w = s * v
            i = int(np.argmax(w))
            wmax = float(w[i])
            ties = np.where(w >= wmax - 1e-9 * max(1.0, abs(wmax)))[0]
            out[(m, s)] = (wmax, int(K[i]), int(J[i]),
                           [(int(K[t]), int(J[t])) for t in ties[:50]])
        viol_pairs |= np.abs(v) > R[m]
    return out, int(viol_pairs.sum()), int(len(K))


class Searcher:
    def __init__(self, c, eps, lam):
        self.c, self.eps, self.lam = c, eps, lam
        self.f = lam * c["f"]
        self.S = lam * c["S"]
        self.omega = eps / np.sqrt(1 - eps)   # Proposition 2 (sharpened)
        ok = ~c["island"]
        strong = ok & (c["kap"] > eps ** 2)
        self.sK, self.sJ = c["K"][strong], c["J"][strong]
        cs = c["cos"][strong]
        self.scos = cs
        Sk, Sj = self.S[self.sK], self.S[self.sJ]
        self.sE = np.sqrt(np.maximum((Sk**2 + Sj**2 - 2*cs*Sk*Sj) / (1 - cs**2), 0))
        self.maxE_strong = float(self.sE.max()) if len(self.sE) else 0.0
        self.strong_set = set(zip(self.sK.tolist(), self.sJ.tolist()))
        self.island_set = set(zip(c["K"][c["island"]].tolist(), c["J"][c["island"]].tolist()))
        self.n_strong = int(strong.sum())

    def evaluate(self, m, k, j):
        D, f = self.c["D"], self.f
        dmk, dmj, dkj, djk = D[m, k], D[m, j], D[k, j], D[j, k]
        return f[m] + ((dmk + dmj * djk) * f[k] + (dmj + dmk * dkj) * f[j]) / (1 - dkj * djk)

    def immune(self, m):
        c = self.c
        E = c["E"][c["E"] != m]
        a = np.sort(np.abs(self.S[E]))[::-1]
        weak = np.sqrt((a[0]**2 + a[1]**2) / (1 - self.eps))
        psi = abs(self.f[m]) + c["xi"][m] * max(weak, self.maxE_strong)
        return psi <= c["R"][m]

    def search(self, m, s):
        c = self.c
        R = c["R"][m]
        E = c["E"][c["E"] != m]
        D = c["D"]
        # separable weak scores (MW-free p.u.)
        w = s * D[m, E] * self.f[E] + self.omega * c["xi"][m] * np.abs(self.S[E])
        order = np.argsort(-w)
        ws, Es = w[order], E[order]
        base = s * self.f[m]
        # strong stream sorted by cap
        mask = (self.sK != m) & (self.sJ != m)
        sK0, sJ0 = self.sK[mask], self.sJ[mask]
        ac = np.abs(self.scos[mask])
        sep = (s * D[m, sK0] * self.f[sK0] + s * D[m, sJ0] * self.f[sJ0]
               + ac / np.sqrt(1 - ac) * c["xi"][m] * np.hypot(self.S[sK0], self.S[sJ0]))
        caps = base + np.minimum(c["xi"][m] * self.sE[mask], sep)
        so = np.argsort(-caps)
        sK, sJ, caps = self.sK[mask][so], self.sJ[mask][so], caps[so]
        si = 0
        heap = [(-(ws[0] + ws[1] + base), 0, 1)]
        seen = {(0, 1)}
        L, arg = -np.inf, None
        n_weak = n_strong = 0
        n = len(Es)
        while True:
            wb = -heap[0][0] if heap else -np.inf
            sb = caps[si] if si < len(caps) else -np.inf
            top = max(wb, sb)
            if top <= max(L, R):
                break
            if sb >= wb:
                k, j = int(sK[si]), int(sJ[si]); si += 1
                v = s * self.evaluate(m, k, j); n_strong += 1
            else:
                _, a, b = heapq.heappop(heap)
                for (x, y) in ((a, b + 1), (a + 1, b)):
                    if x < y < n and (x, y) not in seen:
                        seen.add((x, y))
                        heapq.heappush(heap, (-(ws[x] + ws[y] + base), x, y))
                k, j = int(Es[a]), int(Es[b])
                key = (min(k, j), max(k, j))
                # pair order in K,J follows E order (ascending index)
                if key in self.strong_set or key in self.island_set:
                    continue
                v = s * self.evaluate(m, k, j); n_weak += 1
            if v > L:
                L, arg = v, (min(k, j), max(k, j))
        return L, arg, n_weak, n_strong

    def run(self, lam_tag=None):
        c = self.c
        res = {}
        n_imm = 0
        for m in range(c["nl"]):
            if self.immune(m):
                n_imm += 1
                continue
            for s in (1, -1):
                res[(m, s)] = self.search(m, s)
        return res, n_imm


def work_bound(c, lam, eps, m, s):
    """Theorem 10.2 a priori bound on weak evaluations for criterion (m,s)."""
    f = lam * c["f"]; S = lam * c["S"]
    E = c["E"][c["E"] != m]
    R = c["R"][m]
    beta = s * f[m] / R
    a = s * c["D"][m, E] * f[E] / R
    mu = 1 - np.max(beta + a)
    r = 2 * (eps / np.sqrt(1 - eps)) * c["xi"][m] * np.max(np.abs(S[E])) / R
    A2 = np.sum(a ** 2)
    if mu <= r:
        return None, mu, r
    N = int(np.floor(A2 / (mu - r) ** 2))
    return N * (N - 1) // 2, mu, r


def count_bound(c, lam, eps, m, s):
    """A priori count: weak pairs evaluated are pairs of elements whose score
    exceeds (1 - beta) - max score; returns C(N,2) with that N."""
    f = lam * c["f"]; S = lam * c["S"]
    E = c["E"][c["E"] != m]
    R = c["R"][m]
    w = (s * c["D"][m, E] * f[E] + (eps / np.sqrt(1 - eps)) * c["xi"][m] * np.abs(S[E])) / R
    T = 1 - s * f[m] / R
    N = int(np.sum(w > T - w.max()))
    return N * (N - 1) // 2
