"""Part E: corrective security-constrained redispatch for P6, exact in DC.

Formulation and tests: ``paper2_beyond_branches/notes/part_e_corrective_scopf_dc.md``. For one first contingency
``k`` this solves

    min  c'|u| + rho * sum_j ( c'|v_j| + pi * 1'sigma_j )
    s.t. (II)  post-k at u                         within normal ratings  R_N
         (III) post-(k, j) at u                    within emergency ratings R_E = kappa R_N
         (IV)  post-(k, j) at u + v_j, sigma_j     within normal ratings  (second stage)
         u in the ramp box, 1'u = 0; v_j, sigma_j in their boxes, 1'v_j + 1'sigma_j = 0

by row and column generation: rows are added where violated, and a second stage
``(v_j, sigma_j)`` is created only for second contingencies whose (IV) rows are violated
at ``v_j = sigma_j = 0``. Separation enumerates every (m, j) row exactly (vectorized), so
the final LP optimum is the optimum of the full problem, proven by LP duality.

With ``kappa = 1``, ``second_stage=False`` and ``shed=False`` the problem is Part B's
program (13): :func:`check_against_part_b` compares the two.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog

from .search import setup

__all__ = ["CorrectiveSCOPF", "FirstResult", "check_against_part_b"]

TOL = 1e-9


def _top(x, n):
    """Indices of the n largest entries of a flat array, largest first (partial selection)."""
    x = np.asarray(x).ravel()
    if x.size <= n:
        return np.argsort(-x)
    idx = np.argpartition(-x, n)[:n]
    return idx[np.argsort(-x[idx])]


def _top2d(M, n):
    """(row, col) of the n largest entries of a 2-D array, largest first, without copying M.

    The n largest entries lie in the n columns with the largest maxima, so only those columns
    are searched.
    """
    if M.size == 0:
        return []
    cols = _top(M.max(axis=0), n)
    cand = [(M[r, c], r, c) for c in cols for r in _top(M[:, c], n)]
    cand.sort(key=lambda x: -x[0])
    return [(int(r), int(c)) for _, r, c in cand[:n]]


@dataclass
class FirstResult:
    k: int | str
    status: str  # p1_violation | secure_no_action | secure_redispatch | secure_with_load_loss | insecure
    cost: float | None = None
    u: np.ndarray | None = None  # first-stage redispatch per generator (p.u.)
    redispatch: float = 0.0  # ||u||_1 (p.u.)
    second_stages: dict = field(default_factory=dict)  # j -> {"v": ..., "shed": ...}
    load_loss: float = 0.0  # max over j of 1'sigma_j (p.u.)
    rows: int = 0
    iters: int = 0
    phase1_t: float | None = None  # insecure: min uniform relaxation of the active rows
    max_residual: float = 0.0  # largest violation over ALL rows at the solution (<= TOL)
    islanded_mw: float = 0.0  # consequential |injection| lost in islands (multi-element first stages)

    def summary(self) -> dict:
        return dict(k=self.k, status=self.status, cost=self.cost, redispatch=self.redispatch,
                    n_second_stages=len(self.second_stages), load_loss=self.load_loss,
                    rows=self.rows, iters=self.iters, phase1_t=self.phase1_t,
                    max_residual=self.max_residual, islanded_mw=self.islanded_mw)


class CorrectiveSCOPF:
    """Corrective SC-OPF (Part E) on a DC case from :func:`p6bound.linear.search.setup`.

    ``kappa``: emergency/normal rating ratio. ``ramp``, ``ramp2``: first- and second-stage
    ramp fractions of ``pmax``. ``cost``: per-generator cost (default 1 = MW of redispatch).
    ``rho``: weight of the second stage. ``shed_cost``: ``pi`` per p.u. of load loss.
    ``shed``: allow load loss in the second stage (P6 non-consequential load loss).
    """

    @staticmethod
    def _ratings_all_p1(c, alpha=None, rfloor=0.25, pickup="slack"):
        """v8's rating rule over every P1 element: branches *and* generator losses (slack pickup).

        ``R_m = alpha max(F_m, F_25)`` with ``F_m`` the largest flow on ``m`` over the base case, every
        non-bridge branch outage and every generator outage, at the case's own loading (as v8:
        ratings do not move with the study loading). With
        ``ratings="v8"`` only branch outages enter (paper v8). Breaker-defined events also lose
        generators, so the v8 rule rates them against a calibration that never saw a unit trip.
        """
        alpha = c.get("alpha", 1.25) if alpha is None else alpha
        f, D, H, E = c["f"], c["D"], c["H"], c["E"]
        n1 = np.abs(f[:, None] + np.nan_to_num(D[:, E]) * f[E][None, :])
        n1[E, np.arange(len(E))] = np.abs(f[E])
        Hg_ = H[:, c["gbus"].astype(int)]
        if pickup == "distributed":
            # unit g lost: the others pick up pg_g in proportion to pmax (alpha), renormalized without g
            a = c["pmax"] / c["pmax"].sum()
            Ha = Hg_ @ a
            gl = np.abs(f[:, None] - Hg_ * c["pg"][None, :]
                        + (Ha[:, None] - Hg_ * a[None, :]) / (1 - a)[None, :] * c["pg"][None, :])
        else:
            gl = np.abs(f[:, None] - Hg_ * c["pg"][None, :])
        F = np.maximum(np.abs(f), np.maximum(n1.max(axis=1), gl.max(axis=1)))
        return alpha * np.maximum(F, np.percentile(F, 100 * rfloor))

    def __init__(self, name="case118", lam=1.0, kappa=1.0, ramp=0.1, ramp2=0.1, second_stage=True,
                 shed=True, cost=None, rho=1e-3, shed_cost=1000.0, c=None, batch=5, ratings="v8",
                 pickup="slack"):
        c = setup(name) if c is None else c
        self.c, self.lam, self.kappa = c, lam, kappa
        self.second_stage, self.shed, self.rho, self.shed_cost = second_stage, shed, rho, shed_cost
        self.batch = batch
        self.f0 = lam * c["f"]
        gb = c["gbus"].astype(int)
        self.pg, self.pmax, self.pmin = lam * c["pg"], c["pmax"], c["pmin"]
        self.G = G = len(gb)
        self.lo = np.maximum(self.pmin - self.pg, -ramp * self.pmax)
        self.hi = np.minimum(self.pmax - self.pg, ramp * self.pmax)
        # A scaled base dispatch can sit outside [pmin, pmax] (e.g. IEEE 39 at lam = 1.1). Then
        # the first stage must restore the limits, which the clipped variable bounds alone do
        # not impose; without it a second stage left at zero would be infeasible and the
        # row/column generation of E.3 would no longer be exact.
        self.base_ok = bool(np.all(self.pg <= self.pmax + TOL) and np.all(self.pg >= self.pmin - TOL))
        self.limits_reachable = bool(np.all(self.lo <= self.hi + TOL))
        self.r2 = ramp2 * self.pmax
        self.lb = np.where(c["pd"] > 0)[0] if shed else np.array([], int)
        self.L = len(self.lb)
        self.pdl = lam * c["pd"][self.lb]
        self.cost = np.ones(G) if cost is None else np.asarray(cost, float)
        self.gb = gb
        if pickup not in ("slack", "distributed"):
            raise ValueError("pickup is 'slack' or 'distributed'")
        self.pickup = pickup
        self.RN = c["R"] if ratings == "v8" else self._ratings_all_p1(c, pickup=pickup)
        self.RE = kappa * self.RN

    # ------------------------------------------------------------------ post-k quantities
    def _post_k(self, k):
        c, D = self.c, self.c["D"]
        H = c["H"]
        fk = self.f0 + D[:, k] * self.f0[k]
        fk[k] = 0.0
        Hk = H + np.outer(D[:, k], H[k])
        Hk[k] = 0.0
        Js = np.array([j for j in c["E"] if j != k and 1 - D[k, j] * D[j, k] > 1e-9], int)
        den = 1 - D[k, Js] * D[Js, k]
        Dk = D[:, Js]                                     # a copy (fancy indexing)
        Dk += np.outer(D[:, k], D[k, Js])
        Dk /= den[None, :]
        Dk[k, :] = 0.0
        Dk[Js, np.arange(len(Js))] = -1.0  # the outaged branch j carries no flow
        return fk, Hk[:, self.gb], Hk[:, self.lb], Js, Dk

    def _post_set(self, branches=(), gens=()):
        """Post-outage state for a multi-element first stage (breaker-defined events, Aim 2).

        Branches in ``branches`` are removed by refactoring the DC network (exact, any number).
        Generators in ``gens`` (indices into the case's generator list) lose their output, which
        the slack picks up. Second contingencies are single branches, with LODFs of the
        post-outage network. Islands are dropped. Load or generation left in them is lost
        (consequential loss, as TPL-001 treats it), and the slack picks up the net change. The
        islanded |injection| in MW is kept in ``self._last_island_mw``. Returns ``None`` only if
        the main network's matrix is singular.
        """
        c = self.c
        A, b, ref, nb, nl = c["A"], c["b"], c["ref"], c["nb"], c["nl"]
        out = np.zeros(nl, bool)
        out[list(branches)] = True
        P = A.T @ self.f0                                    # base injections (lam-scaled)
        P = P.copy()
        for g in gens:
            P[int(c["gbus"][g])] -= self.pg[g]               # lost output; the slack picks it up
        # components of the post-outage network: islands with no injection (a bus left empty
        # by a breaker event) are dropped; an island with injection is real islanding
        import scipy.sparse as sp_
        from scipy.sparse.csgraph import connected_components

        fb, tb = c["fbus"][~out], c["tbus"][~out]
        G_ = sp_.coo_matrix((np.ones(len(fb)), (fb, tb)), shape=(nb, nb))
        ncomp, lab = connected_components(G_, directed=False)
        main = int(np.argmax(np.bincount(lab, minlength=ncomp)))   # the largest island
        self._slack_islanded = bool(lab[ref] != main)
        isl = lab != main
        gb = c["gbus"].astype(int)
        lost = np.zeros(len(gb), bool)
        lost[list(gens)] = True
        part = (~lost) & (~isl[gb]) & (c["pmax"] > 0)         # units able to pick up
        if self._slack_islanded:
            if self.pickup != "distributed" or not part.any():
                # a single-slack DC model cannot assess an event that islands the slack
                self._last_island_mw, self._last_island_buses = float("nan"), int(np.sum(isl))
                return None
            ref = int(gb[part][np.argmax(c["pmax"][part])])     # new reference: largest unit left
        # injections left in islands are lost (consequential loss of load or generation)
        self._last_island_mw = float(np.abs(P[isl]).sum() * c["base"])
        self._last_island_buses = int(isl.sum())
        P[isl] = 0.0
        if self.pickup == "distributed":
            # the imbalance (lost generation minus lost load) is shared by the remaining units
            # in proportion to pmax, instead of all landing on the slack
            imb = float(-P.sum())                                 # base injections sum to 0
            a = np.where(part, c["pmax"], 0.0)
            a = a / a.sum()
            np.add.at(P, gb, a * imb)
        keep = [i for i in range(nb) if i != ref and not isl[i]]
        Ar = A[~out][:, keep]
        Lr = Ar.T @ (b[~out][:, None] * Ar)
        try:
            X = np.linalg.inv(Lr)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(X)) or np.linalg.cond(Lr) > 1e12:
            return None
        HK = np.zeros((nl, nb))
        HK[np.ix_(~out, keep)] = b[~out][:, None] * (Ar @ X)
        fK = HK @ P
        fbus, tbus = c["fbus"], c["tbus"]
        Js = np.array([j for j in c["E"] if not out[j]], int)
        pj = HK[:, fbus[Js]] - HK[:, tbus[Js]]                # flow on m per unit transfer across j
        den = 1.0 - pj[Js, np.arange(len(Js))]
        okj = den > 1e-9                                      # j would island the post-K network
        Js, pj, den = Js[okj], pj[:, okj], den[okj]
        DK = pj / den[None, :]
        DK[out, :] = 0.0
        DK[Js, np.arange(len(Js))] = -1.0
        return fK, HK[:, self.gb], HK[:, self.lb], Js, DK

    def first_set(self, branches=(), gens=(), label=None, sequence=True) -> FirstResult:
        """Part E for a multi-element first stage.

        ``sequence=True`` is the P6 reading: the event is a first stage, then every second
        contingency. ``sequence=False`` is the reading for single events (P1-P5): flows must be
        within emergency ratings right after the event (``emergency_violation`` otherwise) and an
        optimal corrective redispatch must bring them within normal ratings, with no second
        contingency. P2-P5 events are single events in TPL-001.
        """
        post = self._post_set(branches, gens)
        lab = label if label is not None else f"{tuple(branches)}+g{tuple(gens)}"
        if post is None:
            return FirstResult(k=lab, status="slack_islanded" if getattr(self, "_slack_islanded", False)
                               else "singular")
        saved = self.lo, self.hi
        if gens:
            self.lo, self.hi = self.lo.copy(), self.hi.copy()
            self.lo[list(gens)] = 0.0                         # a lost unit cannot be redispatched
            self.hi[list(gens)] = 0.0
        try:
            r = self._first_core(lab, list(branches), post, sequence=sequence)
            r.islanded_mw = self._last_island_mw
            return r
        finally:
            self.lo, self.hi = saved

    # ------------------------------------------------------------------ one first contingency
    def first(self, k) -> FirstResult:
        return self._first_core(int(k), [int(k)], self._post_k(k))

    def _first_core(self, kid, k, post, sequence=True) -> FirstResult:
        """Row/column generation for one first stage. ``k``: the outaged branch indices (masked)."""
        G, L = self.G, self.L
        fk, Hg, HL, Js, Dk = post
        res = FirstResult(k=kid, status="secure_no_action")
        if np.any(np.abs(fk) > self.RE + TOL):
            res.status = "p1_violation" if sequence else "emergency_violation"
            return res
        if not sequence:
            Js, Dk = Js[:0], Dk[:, :0]                      # single event: no second contingency
        if not self.limits_reachable:
            res.status = "base_limits_unreachable"  # the ramp cannot bring pg into [pmin, pmax]
            return res
        rows: list[tuple] = []  # ("II", m, s) | ("III", m, jj, s) | ("IV", m, jj, s)
        active: list[int] = []  # jj with a second stage
        u = np.zeros(G)
        V = {}  # jj -> (v, sigma)

        bufF = np.empty(Dk.shape)                         # post-(k, j) flows, reused every round
        bufV = np.empty(Dk.shape)                         # violations, reused every round

        def flows(u):
            g = fk + Hg @ u
            np.multiply(Dk, g[Js][None, :], out=bufF)
            np.add(bufF, g[:, None], out=bufF)
            return g, bufF

        def stage2_flow(jj, F, v, sg):
            hj = Hg + np.outer(Dk[:, jj], Hg[Js[jj]])
            out = F[:, jj] + hj @ v
            if L:
                hl = HL + np.outer(Dk[:, jj], HL[Js[jj]])
                out = out + hl @ sg
            return out

        def separate(u):
            """Violated rows at u. New second stages (rows (IV) for a j not yet active) are
            opened only once no other row is violated, at most ``batch`` per round, most
            violated first: a line over R_N after k alone is over in nearly every post-(k, j)
            state, and rows (II)/(III) usually clear those. Exactness is unchanged (the loop
            ends only when no row is violated)."""
            g, F = flows(u)
            new, fresh = [], {}
            for s in (1, -1):
                v2 = s * g - self.RN
                v2[k] = -np.inf
                for m in _top(v2, self.batch):
                    if v2[m] > TOL:
                        new.append(("II", int(m), s))
                np.multiply(F, s, out=bufV)
                np.subtract(bufV, self.RE[:, None], out=bufV)
                bufV[k] = -np.inf
                for m, jj in _top2d(bufV, self.batch):
                    if bufV[m, jj] > TOL:
                        new.append(("III", m, jj, s))
                if not self.second_stage:
                    continue
                np.add(bufV, (self.RE - self.RN)[:, None], out=bufV)  # now s F - R_N (row k stays -inf)
                cm = bufV.max(axis=0) if bufV.size else np.zeros(0)
                for jj in np.flatnonzero(cm > TOL):
                    jj = int(jj)
                    if jj in V:
                        fl = s * stage2_flow(jj, F, *V[jj]) - self.RN
                        fl[k] = -np.inf
                        for m in _top(fl, self.batch):
                            if fl[m] > TOL:
                                new.append(("IV", int(m), jj, s))
                    else:
                        fl = bufV[:, jj]
                        rows_j = [("IV", int(m), jj, s) for m in _top(fl, self.batch) if fl[m] > TOL]
                        sc, prev = fresh.get(jj, (0.0, []))
                        fresh[jj] = (max(sc, float(cm[jj])), prev + rows_j)
                for jj in list(V):  # active stages whose rows are violated at (v, sigma)
                    fl = s * stage2_flow(jj, F, *V[jj]) - self.RN
                    fl[k] = -np.inf
                    m = int(np.argmax(fl))
                    if fl[m] > TOL:
                        new.append(("IV", m, jj, s))
            new = [w for w in dict.fromkeys(new) if w not in rows_set]
            if not new and fresh:
                for jj in sorted(fresh, key=lambda j: -fresh[j][0])[: self.batch]:
                    new += fresh[jj][1]
            return new

        rows_set: set = set()
        it = 0
        while True:
            new = separate(u)
            if not new and not (it == 0 and not self.base_ok):
                break
            for w in new:
                rows.append(w)
                rows_set.add(w)
                if w[0] == "IV" and w[2] not in active:
                    active.append(w[2])
            it += 1
            sol = self._lp(k, rows, active, fk, Hg, HL, Js, Dk)
            if sol is None:
                res.status, res.rows, res.iters = "insecure", len(rows), it
                res.phase1_t = self._lp(k, rows, active, fk, Hg, HL, Js, Dk, phase1=True)
                return res
            u, V, cost = sol
        if it == 0:
            res.cost, res.u, res.max_residual = 0.0, u, self._residual(u, V, flows, stage2_flow, k)
            return res
        res.cost, res.u = float(cost), u
        res.redispatch = float(np.abs(u).sum())
        res.second_stages = {int(Js[jj]): {"v": V[jj][0], "shed": V[jj][1]} for jj in V}
        res.load_loss = max((float(V[jj][1].sum()) for jj in V), default=0.0)
        res.rows, res.iters = len(rows), it
        if res.redispatch <= TOL and res.load_loss <= TOL and all(np.abs(V[jj][0]).sum() <= TOL for jj in V):
            res.status = "secure_no_action"
        elif res.load_loss > TOL:
            res.status = "secure_with_load_loss"
        else:
            res.status = "secure_redispatch"
        res.max_residual = self._residual(u, V, flows, stage2_flow, k)
        return res

    def _residual(self, u, V, flows, stage2_flow, k):
        """Largest violation over every row at the final point (exactness check of E.3)."""
        g, F = flows(u)
        p = self.pg + u
        mask = np.ones(len(g), bool)
        mask[k] = False
        r = [np.max(np.r_[p - self.pmax, self.pmin - p]),
             *(np.max(np.r_[p + v - self.pmax, self.pmin - p - v]) for v, _ in V.values()),
             np.max(np.abs(g[mask]) - self.RN[mask])]
        if F.size:
            A = np.abs(F)                                  # one temporary, as large as F
            A -= self.RE[:, None]
            A[~mask] = -np.inf
            r.append(float(A.max()))
            if self.second_stage:
                A += (self.RE - self.RN)[:, None]
                cm = A.max(axis=0)
                for jj in V:
                    fl = np.abs(stage2_flow(jj, F, *V[jj])) - self.RN
                    cm[jj] = fl[mask].max()
                r.append(float(cm.max()))
        return float(max(max(r), 0.0))

    # ------------------------------------------------------------------ the LP
    def _lp(self, k, rows, active, fk, Hg, HL, Js, Dk, phase1=False):
        """The LP over the active rows and second stages, assembled sparse (COO)."""
        import scipy.sparse as sp_

        G, L = self.G, self.L
        na = len(active)
        pos = {jj: i for i, jj in enumerate(active)}
        n = 2 * G + na * (2 * G + L) + (1 if phase1 else 0)
        off = lambda i: 2 * G + i * (2 * G + L)  # noqa: E731
        gi = np.arange(G)
        li = np.arange(L)
        R_, C_, V_, b = [], [], [], []
        nrow = 0

        def put(cols, vals):
            R_.append(np.full(len(cols), nrow))
            C_.append(cols)
            V_.append(vals)

        for w in rows:
            if w[0] == "II":
                _, m, s = w
                h = Hg[m]
                rhs = self.RN[m] - s * fk[m]
                put(np.r_[gi, G + gi], np.r_[s * h, -s * h])
            else:
                _, m, jj, s = w
                j = Js[jj]
                h = Hg[m] + Dk[m, jj] * Hg[j]
                fm = fk[m] + Dk[m, jj] * fk[j]
                put(np.r_[gi, G + gi], np.r_[s * h, -s * h])
                if w[0] == "III":
                    rhs = self.RE[m] - s * fm
                else:
                    o = off(pos[jj])
                    put(np.r_[o + gi, o + G + gi], np.r_[s * h, -s * h])
                    if L:
                        put(o + 2 * G + li, s * (HL[m] + Dk[m, jj] * HL[j]))
                    rhs = self.RN[m] - s * fm
            if phase1:
                put(np.array([n - 1]), np.array([-1.0]))
            b.append(rhs)
            nrow += 1
        # pmin <= pg + u <= pmax when the base dispatch is outside its limits (else implied)
        if not self.base_ok:
            for sgn, rhs in ((1, self.hi), (-1, -self.lo)):
                for g in range(G):
                    put(np.array([g, G + g]), np.array([sgn, -sgn], float))
                    b.append(rhs[g])
                    nrow += 1
        # pmin <= pg + u + v_j <= pmax for every active second stage
        for i in range(na):
            o = off(i)
            for sgn, rhs in ((1, self.pmax - self.pg), (-1, self.pg - self.pmin)):
                for g in range(G):
                    put(np.array([g, G + g, o + g, o + G + g]), np.array([sgn, -sgn, sgn, -sgn], float))
                    b.append(rhs[g])
                    nrow += 1
        A = sp_.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(nrow, n))
        er, ec, ev = [np.zeros(G), np.zeros(G)], [gi, G + gi], [np.ones(G), -np.ones(G)]
        for i in range(na):
            o = off(i)
            er += [np.full(2 * G + L, 1 + i)]
            ec += [o + np.arange(2 * G + L)]
            ev += [np.r_[np.ones(G), -np.ones(G), np.ones(L)]]
        Aeq = sp_.csr_matrix((np.concatenate(ev), (np.concatenate(er), np.concatenate(ec))), shape=(1 + na, n))
        lb = np.zeros(n)
        ub = np.r_[np.maximum(self.hi, 0), np.maximum(-self.lo, 0), np.tile(np.r_[self.r2, self.r2, self.pdl], na)]
        stage_c = np.r_[self.rho * self.cost, self.rho * self.cost, self.rho * self.shed_cost * np.ones(L)]
        cvec = np.r_[self.cost, self.cost, np.tile(stage_c, na)]
        if phase1:
            lb[-1], ub = -np.inf, np.r_[ub, np.inf]
            cvec = np.zeros(n)
            cvec[-1] = 1.0
        r = linprog(cvec, A_ub=A, b_ub=np.array(b), A_eq=Aeq, b_eq=np.zeros(1 + na),
                    bounds=np.column_stack([lb, ub]), method="highs")
        if phase1:
            return float(r.fun) if r.status == 0 else None
        if r.status != 0:
            return None
        x = r.x
        u = x[:G] - x[G:2 * G]
        V = {}
        for jj in active:
            o = off(pos[jj])
            V[jj] = (x[o:o + G] - x[o + G:o + 2 * G], x[o + 2 * G:o + 2 * G + L])
        return u, V, r.fun

    def run(self, ks=None):
        ks = self.c["E"] if ks is None else ks
        return [self.first(int(k)) for k in ks]


def check_against_part_b(name="case118", lam=0.8, ramp=0.1, ks=None):
    """Test E-T1: with kappa = 1, no second stage and no shed, Part E equals Part B."""
    from .adjust import Adjuster

    c = setup(name)
    ad = Adjuster(c=c, lam=lam, ramp=ramp, shed=False)
    sc = CorrectiveSCOPF(c=c, lam=lam, kappa=1.0, ramp=ramp, second_stage=False, shed=False)
    ks = c["E"] if ks is None else ks
    out = []
    smap = {"pass0": "secure_no_action", "pass_rd": "secure_redispatch", "fail": "insecure"}
    for k in ks:
        rb = ad.first(int(k), "enum")
        re = sc.first(int(k))
        out.append(dict(k=int(k), part_b=smap[rb["status"]], part_e=re.status,
                        rd_b=rb.get("redispatch", 0.0), rd_e=re.redispatch))
    return out
