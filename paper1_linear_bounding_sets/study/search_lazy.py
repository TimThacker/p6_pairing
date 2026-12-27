"""Algorithm 1 with a lazily tightened strong stream.

Strong pairs are sorted once, independently of the criterion, by the outage energy
sqrt(W_p).  For criterion (m, s) the stream bound u_p = s f_m + xi_m sqrt(W_p) is
nonincreasing along this order, so the stopping rule of Algorithm 1 remains valid
when it is applied to u_p.  When a strong pair is popped, its tighter cap
b_p = min(u_p, middle form of (8)) is computed; the pair is evaluated only if b_p
exceeds the current threshold.  The per-criterion cost of the strong stream is thus
proportional to the number of strong pairs popped, not to the size of the strong set.
"""
import heapq
import numpy as np
from study import Searcher


class LazySearcher(Searcher):
    def __init__(self, c, eps, lam):
        super().__init__(c, eps, lam)
        o = np.argsort(-self.sE, kind="stable")
        self.lK, self.lJ = self.sK[o], self.sJ[o]
        self.lE = self.sE[o]
        self.lcos = np.abs(self.scos[o])
        self.bound_work = 0          # bound computations (scores + popped caps)

    def search(self, m, s):
        c = self.c
        R = c["R"][m]
        E = c["E"][c["E"] != m]
        D, f, S, xi = c["D"], self.f, self.S, c["xi"][m]
        w = s * D[m, E] * f[E] + self.omega * xi * np.abs(S[E])
        self.bound_work += len(E)
        order = np.argsort(-w)
        ws, Es = w[order], E[order]
        base = s * f[m]
        lK, lJ, lE, lcos = self.lK, self.lJ, self.lE, self.lcos
        ns = len(lE)
        si = 0
        heap = [(-(ws[0] + ws[1] + base), 0, 1)]
        seen = {(0, 1)}
        L, arg = -np.inf, None
        n_weak = n_strong = 0
        n = len(Es)
        while True:
            wb = -heap[0][0] if heap else -np.inf
            sb = base + xi * lE[si] if si < ns else -np.inf
            top = max(wb, sb)
            thr = max(L, R)
            if top <= thr:
                break
            if sb >= wb:
                k, j = int(lK[si]), int(lJ[si]); cs = lcos[si]; si += 1
                if k == m or j == m:
                    continue
                self.bound_work += 1
                sep = (s * D[m, k] * f[k] + s * D[m, j] * f[j]
                       + cs / np.sqrt(1 - cs) * xi * np.hypot(S[k], S[j]))
                if base + sep <= thr:
                    continue                      # certified by the tighter cap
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
