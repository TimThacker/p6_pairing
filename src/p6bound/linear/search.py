"""Best-first search (paper Algorithm 1) and the DC thermal study around it.

Vocabulary used in the paper and in this module
-----------------------------------------------
criterion
    One monitored quantity with a direction, e.g. ``(m, sigma)`` = "flow on branch m in
    direction sigma". A criterion is *violated* when its worst pair exceeds the rating.
evaluation
    One exact computation of eq. (3) for **one pair and one monitored branch** (or, for
    voltage, one pair and one PQ bus). Brute force needs ``pairs x monitored`` evaluations,
    which is why evaluation counts exceed the number of pairs.
score
    The weak score ``w_k = sigma Delta^k_m + omega xi_m |S_k|`` of one contingency element
    for the current criterion. There are ``|E|`` scores per criterion.
bound
    An upper bound on a pair's value: ``sigma f_m + w_k + w_j`` for a weak pair, the cap
    ``b(p)`` for a strong pair.
pop
    Removing the top (largest bound) entry from the priority queue (a max-heap). A pair
    is evaluated only when it is popped, so only pairs whose bound beats the current
    best value and the rating are ever evaluated.

The two streams
---------------
*Weak* pairs (``|c_kj| <= eps``) are never listed explicitly. Their bounds are sums of
two per-element scores, so sorting the |E| scores once and walking the "sorted pair
sums" frontier with a heap enumerates them in decreasing bound order (see
:func:`pair_sum_stream`). *Strong* pairs (``|c_kj| > eps``) are few (Theorem 2) and are
listed with their individual caps, sorted once. The search merges the two streams and
stops when the next bound cannot beat ``max(best value, rating)``.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np

from .bounds import omega_dc
from .dc import factors, load_case

__all__ = [
    "pair_sum_stream", "best_first", "SearchTrace",
    "setup", "brute_force", "Searcher", "work_bound", "count_bound",
]


# --------------------------------------------------------------------------- generic pieces
def pair_sum_stream(ws):
    """Yield ``(a, b, ws[a] + ws[b])`` for ``a < b`` in non-increasing order of the sum.

    ``ws`` must be sorted in decreasing order. This is the classic heap walk over the
    upper triangle of the sorted-sum matrix: start at ``(0, 1)``; after popping
    ``(a, b)``, push its successors ``(a, b+1)`` and ``(a+1, b)``. Every pair is pushed at
    most once (a ``seen`` set) and the heap never holds more than ``O(n)`` entries.
    """
    n = len(ws)
    if n < 2:
        return
    heap = [(-(ws[0] + ws[1]), 0, 1)]
    seen = {(0, 1)}
    while heap:
        neg, a, b = heapq.heappop(heap)
        yield a, b, -neg
        for x, y in ((a, b + 1), (a + 1, b)):
            if x < y < n and (x, y) not in seen:
                seen.add((x, y))
                heapq.heappush(heap, (-(ws[x] + ws[y]), x, y))


@dataclass
class SearchTrace:
    """Record of one run of :func:`best_first` (for notebooks)."""

    best: float = -np.inf
    argbest: tuple | None = None
    pops: list = field(default_factory=list)      # (stream, pair, bound, value or None)
    stop_bound: float = np.nan
    n_weak: int = 0
    n_strong: int = 0


def best_first(scores, base, strong_pairs, strong_caps, evaluate, rating,
               skip=lambda p: False, keep_trace=True):
    """Algorithm 1 for one criterion, written for clarity rather than speed.

    Parameters
    ----------
    scores : dict element -> weak score ``w_o``
    base : float
        ``sigma f_m`` (thermal) or 0 (voltage).
    strong_pairs, strong_caps : sequences
        Strong pairs ``(k, j)`` and their caps ``b(p)`` (already including ``base``).
    evaluate : callable ``(k, j) -> value``
        The exact pair value ``v(p)`` (an *evaluation*).
    rating : float
        Threshold of the criterion.
    skip : callable ``(k, j) -> bool``
        Pairs the weak stream must skip (strong, islanding, containing ``m``).
    """
    elems = list(scores)
    w = np.array([scores[e] for e in elems])
    order = np.argsort(-w)
    ws, es = w[order], [elems[i] for i in order]
    so = np.argsort(-np.asarray(strong_caps, float)) if len(strong_caps) else []
    sp = [tuple(strong_pairs[i]) for i in so]
    sc = [float(strong_caps[i]) for i in so]
    weak = pair_sum_stream(ws)
    nxt = next(weak, None)
    si = 0
    tr = SearchTrace()
    while True:
        wb = base + nxt[2] if nxt is not None else -np.inf
        sb = sc[si] if si < len(sc) else -np.inf
        top = max(wb, sb)
        if top <= max(tr.best, rating):
            tr.stop_bound = top
            break
        if sb >= wb:
            p, bound, stream = sp[si], sb, "strong"
            si += 1
        else:
            a, b, _ = nxt
            p, bound, stream = tuple(sorted((es[a], es[b]))), wb, "weak"
            nxt = next(weak, None)
            if skip(p):
                if keep_trace:
                    tr.pops.append((stream, p, bound, None))
                continue
        v = evaluate(*p)
        if stream == "weak":
            tr.n_weak += 1
        else:
            tr.n_strong += 1
        if keep_trace:
            tr.pops.append((stream, p, bound, v))
        if v > tr.best:
            tr.best, tr.argbest = v, p
    return tr


# --------------------------------------------------------------------------- DC study
def setup(name, alpha=1.25, rfloor=0.25, native=None):
    """DC thermal setup used in every thermal study of the paper (Sec. VIII).

    * ``E``: all non-bridge branches (the contingency set).
    * Rating ``R_m = alpha * max(F_m, F_25)``, ``F_m`` the largest N-1 flow on ``m`` and
      ``F_25`` the 25th percentile of the ``F_m`` (``alpha = 1.25`` from Kaplunovich &
      Turitsyn). ``native=0/1/2`` uses RATE_A/B/C instead.
    * Unordered pairs ``K, J`` over ``E``, their ``kappa = d_kj d_jk``, islanding mask and
      cycle-space cosine.

    ``name`` may also be a case dict (e.g. from :mod:`p6bound.common.toy`).
    """
    c = factors(load_case(name)) if isinstance(name, str) else name
    if "Q" not in c:
        factors(c)
    D, f, nl = c["D"], c["f"], c["nl"]
    E = np.where(~c["bridge"])[0]
    Dn = np.nan_to_num(D[:, E])
    n1 = np.abs(f[:, None] + Dn * f[E][None, :])
    n1[E, np.arange(len(E))] = np.abs(f[E])
    n1max = np.maximum(np.abs(f), n1.max(axis=1))
    R = alpha * np.maximum(n1max, np.percentile(n1max, 100 * rfloor))
    if native is not None:
        R = c["rate"][:, native].copy()
    Q = c["Q"]
    xi = np.sqrt(np.maximum(c["b"] * (1 - c["dPhi"]), 0))
    S = np.zeros(nl)
    S[E] = f[E] / np.sqrt(c["b"][E] * (1 - c["dPhi"][E]))
    iu, ju = np.triu_indices(len(E), 1)
    K, J = E[iu], E[ju]
    kap = D[K, J] * D[J, K]
    island = (1 - kap) < 1e-9
    cos = Q[K, J] / np.sqrt(Q[K, K] * Q[J, J])
    c.update(E=E, R=R, n1max=n1max, xi=xi, S=S, K=K, J=J, kap=kap,
             island=island, cos=cos, alpha=alpha)
    return c


def brute_force(c, lam, tie_cap=None):
    """Exact worst value of every criterion over all non-islanding pairs.

    Returns ``(out, n_violating_pairs, n_pairs)``. ``out[(m, sigma)] = (value, k, j, ties)``.
    The number of *evaluations* is ``n_pairs * nl`` (each pair at each monitored branch);
    both directions come from one evaluation.
    """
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
            if tie_cap is not None:
                ties = ties[:tie_cap]
            out[(m, s)] = (wmax, int(K[i]), int(J[i]), [(int(K[t]), int(J[t])) for t in ties])
        viol_pairs |= np.abs(v) > R[m]
    return out, int(viol_pairs.sum()), int(len(K))


class Searcher:
    """The DC thermal search exactly as run for the paper (``paper1_linear_bounding_sets/study/study.py``).

    ``Searcher(c, eps, lam).search(m, s)`` returns ``(best, pair, n_weak, n_strong)``.
    """

    def __init__(self, c, eps, lam):
        self.c, self.eps, self.lam = c, eps, lam
        self.f = lam * c["f"]
        self.S = lam * c["S"]
        self.omega = omega_dc(eps)
        ok = ~c["island"]
        strong = ok & (c["kap"] > eps ** 2)
        self.sK, self.sJ = c["K"][strong], c["J"][strong]
        cs = c["cos"][strong]
        self.scos = cs
        Sk, Sj = self.S[self.sK], self.S[self.sJ]
        self.sE = np.sqrt(np.maximum((Sk ** 2 + Sj ** 2 - 2 * cs * Sk * Sj) / (1 - cs ** 2), 0))
        self.maxE_strong = float(self.sE.max()) if len(self.sE) else 0.0
        self.strong_set = set(zip(self.sK.tolist(), self.sJ.tolist()))
        self.island_set = set(zip(c["K"][c["island"]].tolist(), c["J"][c["island"]].tolist()))
        self.n_strong = int(strong.sum())

    def evaluate(self, m, k, j):
        D, f = self.c["D"], self.f
        dmk, dmj, dkj, djk = D[m, k], D[m, j], D[k, j], D[j, k]
        return f[m] + ((dmk + dmj * djk) * f[k] + (dmj + dmk * dkj) * f[j]) / (1 - dkj * djk)

    def immune(self, m):
        """Immunity test, paper eq. (8): no pair can violate criterion m in either direction."""
        c = self.c
        E = c["E"][c["E"] != m]
        a = np.sort(np.abs(self.S[E]))[::-1]
        weak = np.sqrt((a[0] ** 2 + a[1] ** 2) / (1 - self.eps))
        psi = abs(self.f[m]) + c["xi"][m] * max(weak, self.maxE_strong)
        return psi <= c["R"][m]

    def scores(self, m, s):
        """Weak scores ``w_k`` (eq. (7)) of every element for criterion ``(m, s)``."""
        c = self.c
        E = c["E"][c["E"] != m]
        return E, s * c["D"][m, E] * self.f[E] + self.omega * c["xi"][m] * np.abs(self.S[E])

    def strong_caps(self, m, s):
        """Caps ``b(p)`` of the strong pairs not containing ``m``."""
        c = self.c
        D = c["D"]
        base = s * self.f[m]
        mask = (self.sK != m) & (self.sJ != m)
        sK0, sJ0 = self.sK[mask], self.sJ[mask]
        ac = np.abs(self.scos[mask])
        sep = (s * D[m, sK0] * self.f[sK0] + s * D[m, sJ0] * self.f[sJ0]
               + ac / np.sqrt(1 - ac) * c["xi"][m] * np.hypot(self.S[sK0], self.S[sJ0]))
        caps = base + np.minimum(c["xi"][m] * self.sE[mask], sep)
        return sK0, sJ0, caps

    def search(self, m, s):
        c = self.c
        R = c["R"][m]
        E, w = self.scores(m, s)
        order = np.argsort(-w)
        ws, Es = w[order], E[order]
        base = s * self.f[m]
        sK, sJ, caps = self.strong_caps(m, s)
        so = np.argsort(-caps)
        sK, sJ, caps = sK[so], sJ[so], caps[so]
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
                k, j = int(sK[si]), int(sJ[si])
                si += 1
                v = s * self.evaluate(m, k, j)
                n_strong += 1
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
                v = s * self.evaluate(m, k, j)
                n_weak += 1
            if v > L:
                L, arg = v, (min(k, j), max(k, j))
        return L, arg, n_weak, n_strong

    def run(self):
        """Search every non-immune criterion. Returns ``(results, n_immune_branches)``."""
        res = {}
        n_imm = 0
        for m in range(self.c["nl"]):
            if self.immune(m):
                n_imm += 1
                continue
            for s in (1, -1):
                res[(m, s)] = self.search(m, s)
        return res, n_imm


def work_bound(c, lam, eps, m, s):
    """Proposition 2 a priori bound on weak evaluations for criterion ``(m, s)``.

    Returns ``(bound or None, mu, rho)``; ``None`` when ``mu <= rho`` (bound not finite).
    """
    f = lam * c["f"]
    S = lam * c["S"]
    E = c["E"][c["E"] != m]
    R = c["R"][m]
    beta = s * f[m] / R
    a = s * c["D"][m, E] * f[E] / R
    mu = 1 - np.max(beta + a)
    r = 2 * omega_dc(eps) * c["xi"][m] * np.max(np.abs(S[E])) / R
    A2 = np.sum(a ** 2)
    if mu <= r:
        return None, mu, r
    N = int(np.floor(A2 / (mu - r) ** 2))
    return N * (N - 1) // 2, mu, r


def count_bound(c, lam, eps, m, s):
    """The tighter pre-search count after Proposition 2: ``C(N, 2)``,
    ``N = |{o : w_o > R_m - sigma f_m - max w}|``."""
    f = lam * c["f"]
    S = lam * c["S"]
    E = c["E"][c["E"] != m]
    R = c["R"][m]
    w = (s * c["D"][m, E] * f[E] + omega_dc(eps) * c["xi"][m] * np.abs(S[E])) / R
    T = 1 - s * f[m] / R
    N = int(np.sum(w > T - w.max()))
    return N * (N - 1) // 2
