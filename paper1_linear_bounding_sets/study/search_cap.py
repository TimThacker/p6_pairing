"""Search of Algorithm 1 with the first-contingency cap of [14] added to the bounds.

For every first element o and monitored branch m,
  |f^{(o,j)}_m| <= B_om = |F^o_m| + (max_j |d_mj| + |d_mo| max_j |d_oj|) / (1 - kbar_o) * max_j |F^o_j|,
with F^o the exact N-1 flows, the maxima over j in E \\ {o, m}, and kbar_o the largest
non-islanding coupling of o.  Since the pair flow is symmetric in (o, j), every pair
containing an element o with B_om <= R_m is certified for both directions of m and is
removed before the search; strong-pair caps are additionally capped by min(B_km, B_jm).
"""
import heapq, time
import numpy as np
from study import Searcher


def first_contingency_caps(c, f):
    D, E, nl = c["D"], c["E"], c["nl"]
    nE = len(E)
    pos = -np.ones(nl, int); pos[E] = np.arange(nE)
    DE = np.nan_to_num(D[:, E])
    aD = np.abs(DE)
    F1 = f[:, None] + DE * f[E][None, :]
    F1[E, np.arange(nE)] = 0.0
    aF1 = np.abs(F1)
    DEE = D[np.ix_(E, E)]
    kap = np.nan_to_num(DEE * DEE.T); np.fill_diagonal(kap, 0.0)
    kap[(1 - kap) < 1e-9] = 0.0                       # islanding pairs are not studied
    kbar = kap.max(axis=1)
    dij = np.abs(np.nan_to_num(DEE)); np.fill_diagonal(dij, 0.0)

    def top3(M, axis):
        idx = np.argsort(-M, axis=axis)
        idx = np.take(idx, [0, 1, 2], axis=axis)
        return idx, np.take_along_axis(M, idx, axis=axis)
    aD_ex = aD.copy(); aD_ex[E, np.arange(nE)] = 0.0  # |d_kk| = 1 is not a second outage
    ia, va = top3(aD_ex, 1)          # per monitored m: largest |d_mj|, j in E
    ib, vb = top3(dij, 1)            # per element o: largest |d_oj|
    iF, vF = top3(aF1[E, :], 0)      # per element o: largest |F^o_j| over j in E
    Ek = pos                          # position of each branch in E, or -1
    B = np.empty((nl, nE))
    for ii in range(nE):
        b0 = (ia[:, 0] == ii) | (ia[:, 0] == Ek); b1 = (ia[:, 1] == ii) | (ia[:, 1] == Ek)
        A1 = np.where(b0, np.where(b1, va[:, 2], va[:, 1]), va[:, 0])
        b0 = ib[ii, 0] == Ek; b1 = ib[ii, 1] == Ek
        B1 = np.where(b0, np.where(b1, vb[ii, 2], vb[ii, 1]), vb[ii, 0])
        b0 = iF[0, ii] == Ek; b1 = iF[1, ii] == Ek
        C1 = np.where(b0, np.where(b1, vF[2, ii], vF[1, ii]), vF[0, ii])
        B[:, ii] = aF1[:, ii] + (A1 + aD[:, ii] * B1) / (1 - kbar[ii]) * C1
    return B, pos


class CapSearcher(Searcher):
    def __init__(self, c, eps, lam):
        t = time.time()
        super().__init__(c, eps, lam)
        self.B, self.pos = first_contingency_caps(c, self.f)
        self.t_caps = time.time() - t

    def immune(self, m):
        c = self.c
        E = c["E"][c["E"] != m]
        if np.all(self.B[m, self.pos[E]] <= c["R"][m]):
            return True
        return super().immune(m)

    def search(self, m, s):
        c = self.c
        R = c["R"][m]
        E0 = c["E"][c["E"] != m]
        Bm = self.B[m]
        keepE = Bm[self.pos[E0]] > R
        E = E0[keepE]
        D = c["D"]
        L, arg = -np.inf, None
        n_weak = n_strong = 0
        if len(E) < 2:
            return L, arg, 0, 0
        w = s * D[m, E] * self.f[E] + self.omega * c["xi"][m] * np.abs(self.S[E])
        order = np.argsort(-w)
        ws, Es = w[order], E[order]
        base = s * self.f[m]
        bK, bJ = Bm[np.maximum(self.pos[self.sK], 0)], Bm[np.maximum(self.pos[self.sJ], 0)]
        mask = (self.sK != m) & (self.sJ != m) & (bK > R) & (bJ > R)
        sK0, sJ0 = self.sK[mask], self.sJ[mask]
        ac = np.abs(self.scos[mask])
        sep = (s * D[m, sK0] * self.f[sK0] + s * D[m, sJ0] * self.f[sJ0]
               + ac / np.sqrt(1 - ac) * c["xi"][m] * np.hypot(self.S[sK0], self.S[sJ0]))
        caps = base + np.minimum(c["xi"][m] * self.sE[mask], sep)
        caps = np.minimum(caps, np.minimum(bK[mask], bJ[mask]))
        so = np.argsort(-caps)
        sK, sJ, caps = sK0[so], sJ0[so], caps[so]
        si = 0
        heap = [(-(ws[0] + ws[1] + base), 0, 1)]
        seen = {(0, 1)}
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
                if key in self.strong_set or key in self.island_set:
                    continue
                v = s * self.evaluate(m, k, j); n_weak += 1
            if v > L:
                L, arg = v, (min(k, j), max(k, j))
        return L, arg, n_weak, n_strong
