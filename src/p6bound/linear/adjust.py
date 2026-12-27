"""Adjustment between contingencies with bound-based separation (plan Part B).

For every first contingency ``k`` the program (13) is solved by constraint generation,
exactly as in ``paper1_linear_bounding_sets/study/redispatch.py`` (same LP, same rows, same witnesses).
The difference is the separation step:

* ``separation="enum"`` forms every post-(k, j) row at every iterate (the original code);
* ``separation="search"`` finds the most violated row by Proposition B2. In the post-k
  network each second contingency is a single outage, and
  ``|d^(k)_mj| <= xi^(k)_m / sqrt(b_j Q^(k)_jj)`` because the post-k cycle-space cosine is
  at most one. Criteria are visited in decreasing order of
  ``s g_m - R_m + xi^(k)_m max_j |S^(k)_j|`` and second contingencies in decreasing
  ``|S^(k)_j|``; the scan stops once no remaining row can beat the best violation found.

Both return the exact maximum violation, so the two runs follow the same path. Row
evaluations are counted (one exact post-(k, j) flow on one branch).

Each record also carries the Theorem B1 quantities: ``free`` = the LP variables strictly
inside their bounds at the optimal basic solution, and the witness bound ``free - 1``
(feasible) or ``free_ph1`` (phase-1, infeasible).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from .search import Searcher, setup

__all__ = ["Adjuster", "list_violators"]


def list_violators(sr, m, s, rating):
    """Algorithm 1 run to completion: every pair whose value on ``(m, s)`` exceeds ``rating``.

    ``sr`` is a :class:`p6bound.linear.search.Searcher`. The search continues while the next bound
    exceeds the rating, so it evaluates exactly the pairs whose bound exceeds the rating.
    Returns ``(list of (value, k, j), n_evals)``.
    """
    E, w = sr.scores(m, s)
    order = np.argsort(-w)
    ws, Es = w[order], E[order]
    base = s * sr.f[m]
    sK, sJ, caps = sr.strong_caps(m, s)
    so = np.argsort(-caps)
    sK, sJ, caps = sK[so], sJ[so], caps[so]
    si, n = 0, len(Es)
    heap = [(-(ws[0] + ws[1] + base), 0, 1)] if n > 1 else []
    seen = {(0, 1)}
    out, n_evals = [], 0
    import heapq
    while True:
        wb = -heap[0][0] if heap else -np.inf
        sb = caps[si] if si < len(caps) else -np.inf
        if max(wb, sb) <= rating:
            break
        if sb >= wb:
            k, j = int(sK[si]), int(sJ[si])
            si += 1
        else:
            _, a, b = heapq.heappop(heap)
            for x, y in ((a, b + 1), (a + 1, b)):
                if x < y < n and (x, y) not in seen:
                    seen.add((x, y))
                    heapq.heappush(heap, (-(ws[x] + ws[y] + base), x, y))
            k, j = int(Es[a]), int(Es[b])
            key = (min(k, j), max(k, j))
            if key in sr.strong_set or key in sr.island_set:
                continue
        v = s * sr.evaluate(m, k, j)
        n_evals += 1
        if v > rating:
            out.append((v, min(k, j), max(k, j)))
    return out, n_evals


class Adjuster:
    """Constraint generation for (13) on a DC case.

    Parameters mirror ``paper1_linear_bounding_sets/study/redispatch.py``: ``lam`` scales the injections,
    ``ramp`` limits each unit to ``ramp * pmax``, ``shed`` adds load interruption at every
    load bus at ``shed_cost`` per p.u.
    """

    def __init__(self, name="case118", lam=0.8, ramp=0.1, shed=False, shed_cost=1000.0, c=None):
        c = setup(name) if c is None else c
        self.c, self.lam, self.shed, self.shed_cost = c, lam, shed, shed_cost
        self.f0 = lam * c["f"]
        gb = c["gbus"]
        pg, pmax, pmin = lam * c["pg"], c["pmax"], c["pmin"]
        self.G = G = len(gb)
        self.lo = np.maximum(pmin - pg, -ramp * pmax)
        self.hi = np.minimum(pmax - pg, ramp * pmax)
        lb = np.where(c["pd"] > 0)[0] if shed else np.array([], int)
        self.L = L = len(lb)
        self.pdl = lam * c["pd"][lb]
        self.Hg = c["H"][:, np.r_[gb, lb].astype(int)]
        self.NU = G + L
        Q = c["Q"]
        self.Qd = np.diag(Q).copy()

    # ------------------------------------------------------------------ LP (as the original)
    def _solve(self, A, bub):
        G, L = self.G, self.L
        if len(A) == 0:
            return np.zeros(self.NU), True, None, None
        cvec = np.r_[np.ones(2 * G), self.shed_cost * np.ones(L)]
        Ag, As = A[:, :G], A[:, G:]
        Aub = np.hstack([Ag, -Ag, As])
        Aeq = np.r_[np.ones(G), -np.ones(G), np.ones(L)][None, :]
        ub = np.r_[np.maximum(self.hi, 0), np.maximum(-self.lo, 0), self.pdl]
        bnds = [(0, h) for h in ub]
        r = linprog(cvec, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=[0], bounds=bnds, method="highs")
        if r.status != 0:
            return None, False, None, None
        u = np.r_[r.x[:G] - r.x[G:2 * G], r.x[2 * G:]]
        tol = 1e-9
        free = int(np.sum((r.x > tol) & (r.x < ub - tol)))
        return u, True, r.ineqlin.marginals, free

    def _phase1(self, A, bub):
        """min t s.t. rows <= b + t, u in U. Returns (t*, rows with nonzero duals, free u vars)."""
        G, L = self.G, self.L
        n = 2 * G + L
        Ag, As = A[:, :G], A[:, G:]
        Aub = np.hstack([Ag, -Ag, As, -np.ones((len(A), 1))])
        Aeq = np.r_[np.ones(G), -np.ones(G), np.ones(L), 0.0][None, :]
        ub = np.r_[np.maximum(self.hi, 0), np.maximum(-self.lo, 0), self.pdl]
        bnds = [(0, h) for h in ub] + [(None, None)]
        cvec = np.zeros(n + 1)
        cvec[-1] = 1.0
        r = linprog(cvec, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=[0], bounds=bnds, method="highs")
        x = r.x[:n]
        free = int(np.sum((x > 1e-9) & (x < ub - 1e-9)))
        return r.fun, np.flatnonzero(np.abs(r.ineqlin.marginals) > 1e-9), free

    # ------------------------------------------------------------------ one first contingency
    def first(self, k, separation="search", start_rows=None):
        """Constraint generation for first contingency ``k``.

        ``start_rows``, when given, is the separation at ``u = 0`` computed in advance by
        :meth:`run` (``{s: (m, j) or None}``); it replaces the first separation call.
        """
        c, D, R = self.c, self.c["D"], self.c["R"]
        f0, Hg, E, nl = self.f0, self.Hg, c["E"], c["nl"]
        b, Q = c["b"], c["Q"]
        fk = f0 + D[:, k] * f0[k]
        fk[k] = 0.0
        Hk = Hg + np.outer(D[:, k], Hg[k])
        Hk[k] = 0.0
        Js = np.array([j for j in E if j != k and 1 - D[k, j] * D[j, k] > 1e-9])
        den = 1 - D[k, Js] * D[Js, k]
        pos = {int(j): i for i, j in enumerate(Js)}
        # post-k cycle quantities (rank-one downdate of Q)
        Qk_d = self.Qd - Q[:, k] ** 2 / Q[k, k]
        xik = np.sqrt(np.maximum(b * Qk_d, 0))
        xik[k] = 0.0
        sqj = np.sqrt(np.maximum(b[Js] * Qk_d[Js], 1e-300))
        n_eval = 0

        def dk(m, jj):
            j = Js[jj]
            return (D[m, j] + D[m, k] * D[k, j]) / den[jj]

        def row(m, jj, s):
            if jj < 0:
                return s * Hk[m], R[m] - s * fk[m]
            j = Js[jj]
            d = dk(m, jj)
            return s * (Hk[m] + d * Hk[j]), R[m] - s * (fk[m] + d * fk[j])

        def separate(u):
            """Most violated post-k row and post-(k, j) row per direction, as the original."""
            nonlocal n_eval
            g = fk + Hk @ u
            viol = []
            if start_rows is not None and not np.any(u):
                for s in (1, -1):
                    vg = s * g - R
                    vg[k] = -1
                    m = int(np.argmax(vg))
                    if vg[m] > 1e-9:
                        viol.append((m, -1, s))
                    if start_rows[s] is not None:
                        viol.append((start_rows[s][0], pos[start_rows[s][1]], s))
                return viol
            if separation == "enum":
                Dk = (D[:, Js] + np.outer(D[:, k], D[k, Js])) / den[None, :]
                Dk[k, :] = 0.0
                F = g[:, None] + Dk * g[Js][None, :]
                F[Js, np.arange(len(Js))] = 0.0
                n_eval += F.size
            for s in (1, -1):
                vg = s * g - R
                vg[k] = -1
                m = int(np.argmax(vg))
                if vg[m] > 1e-9:
                    viol.append((m, -1, s))
                if separation == "enum":
                    V = s * F - R[:, None]
                    V[k, :] = -1
                    m, jj = np.unravel_index(int(np.argmax(V)), V.shape)
                    if V[m, jj] > 1e-9:
                        viol.append((int(m), int(jj), s))
                    continue
                # Proposition B2: best-first over (m, j)
                Sj = np.abs(g[Js]) / sqj
                oj = np.argsort(-Sj)
                Sjs = Sj[oj]
                base = s * g - R
                base[k] = -np.inf
                ub = base + xik * Sjs[0]
                om = np.argsort(-ub)
                best, arg = 1e-9, None
                for m in om:
                    if ub[m] <= best:
                        break
                    bm, xm = base[m], xik[m]
                    for t in range(len(oj)):
                        if bm + xm * Sjs[t] <= best:
                            break
                        jj = int(oj[t])
                        if Js[jj] == m:
                            continue
                        v = bm + s * dk(m, jj) * g[Js[jj]]
                        n_eval += 1
                        if v > best:
                            best, arg = v, (int(m), jj, s)
                if arg is not None:
                    viol.append(arg)
            return viol

        W, u, it, status = [], np.zeros(self.NU), 0, "pass0"
        free = None
        while True:
            viol = separate(u)
            if not viol:
                break
            if it == 0:
                status = "pass_rd"
            for w in viol:
                if w not in W:
                    W.append(w)
            it += 1
            A = np.array([row(*w)[0] for w in W])
            bub = np.array([row(*w)[1] for w in W])
            u_new, ok, duals, free = self._solve(A, bub)
            if not ok:
                status = "fail"
                break
            u = u_new
        rec = dict(k=int(k), status=status, rows=len(W), iters=it, evals=int(n_eval),
                   enum_evals=int(it + 1) * nl * len(Js) if status != "fail" else int(it) * nl * len(Js))
        if status == "pass_rd":
            A = np.array([row(*w)[0] for w in W])
            bub = np.array([row(*w)[1] for w in W])
            _, _, duals, free = self._solve(A, bub)
            tight = [W[i] for i in range(len(W)) if abs(duals[i]) > 1e-8]
            rec.update(witness_j=len({w[1] for w in tight if w[1] >= 0}), witness_rows=len(tight),
                       free=free, b1_bound=free - 1,
                       redispatch=float(np.sum(np.abs(u[:self.G]))), shed=float(np.sum(u[self.G:])) * c["base"])
        elif status == "fail":
            A = np.array([row(*w)[0] for w in W])
            bub = np.array([row(*w)[1] for w in W])
            I = list(W)
            for w in list(I):
                trial = [x for x in I if x != w]
                At = np.array([row(*x)[0] for x in trial]) if trial else np.zeros((0, self.NU))
                bt = np.array([row(*x)[1] for x in trial]) if trial else np.zeros(0)
                if not self._solve(At, bt)[1]:
                    I = trial
            tstar, sup, free1 = self._phase1(A, bub)
            rec.update(witness_j=len({w[1] for w in I if w[1] >= 0}), witness_rows=len(I),
                       ph1_t=float(tstar), ph1_rows=int(len(sup)), free_ph1=free1, b1_bound=free1)
        return rec

    def run(self, separation="search", eps=0.02):
        """All first contingencies.

        ``"enum"`` and ``"search"`` run the separation per ``k`` and iterate. ``"pair"`` first
        lists, with Algorithm 1 over unordered pairs, every row violated at ``u = 0`` (the
        unadjusted N-1-1 problem, symmetric in ``k`` and ``j``). That proves every
        first contingency that passes without adjustment and supplies the first row of the
        others; later iterations use Proposition B2. ``self.phase0_evals`` holds its count.
        """
        if separation != "pair":
            return [self.first(int(k), separation) for k in self.c["E"]]
        c, R = self.c, self.c["R"]
        sr = Searcher(c, eps, self.lam)
        best = {}                              # (k, s) -> (violation, m, j)
        self.phase0_evals = 0
        for m in range(c["nl"]):
            if sr.immune(m):
                continue
            for s in (1, -1):
                rows, ne = list_violators(sr, m, s, c["R"][m])
                self.phase0_evals += ne
                for v, k, j in rows:
                    for a, z in ((k, j), (j, k)):
                        cand = (v - R[m], -m, -z)
                        if (a, s) not in best or cand > best[(a, s)]:
                            best[(a, s)] = cand
        out = []
        for k in c["E"]:
            k = int(k)
            st = {s: ((-best[(k, s)][1], -best[(k, s)][2]) if (k, s) in best else None) for s in (1, -1)}
            out.append(self.first(k, "search", start_rows=st))
        return out
