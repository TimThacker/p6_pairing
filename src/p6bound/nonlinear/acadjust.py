"""AC N-1-1 with adjustment between the outages, decided by proofs (plan Part D).

Theory: ``paper3_ac_screening/notes/part_d_ac_adjustment.md``. For a first contingency ``k`` the controls ``u`` are
the real-power changes at the non-slack generator buses, within ramp and unit limits (Part B's
control set; the slack absorbs the balance and the losses). One ``u`` must serve the post-k state
and every post-(k, j) state. Each first contingency ends in one of:

* ``pass0`` / ``pass_rd``: secure without / with adjustment. Theorem D1: every scenario's AC
  solution at ``u`` is enclosed by a rigorous enclosure (Theorem C5) and Lemma D1 bounds every
  criterion over the enclosure.
* ``fail``: insecure. Theorem D2-D3: a polyhedral outer approximation of Jabr's relaxation over a
  few scenarios has no point for any ``u``, proven by a safe Farkas bound from the LP duals.
* ``undecided``: neither proof found.

The adjustment itself is found by sequential linear programming with constraint generation
(Algorithm D1). That step is a heuristic; only the two proofs decide the outcome.
"""
from __future__ import annotations

import copy
import json
import os
import time

import networkx as nx
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.optimize import linprog

from .ac import ACCase
from .cim import CIM
from .rounding import UNIT, DenseDefect, gamma, model_stamps, up


class _Timeout(Exception):
    pass

__all__ = ["ACNet", "ACAdjust", "ac_ratings", "criteria_bounds"]


class ACNet:
    """Sparse rectangular power flow on an :class:`ACCase` with outages and a dispatch change.

    The model is the one of plan C.8: branch stamps ``st`` read from pandapower's ``Yf``,
    ``Yt``, bus shunts ``ysh``, and ``Y_O = Y - sum_{o in O} T_o st_o T_o^T``.
    """

    def __init__(self, c):
        self.c = c
        Y, Yf, Yt = c.ybus(())
        self.Y = Y.tocsr()
        self.st, self.ysh, _, _ = model_stamps(self.Y, Yf, Yt, c.f, c.t)
        nb, nl, f, t = c.nb, c.nl, c.f, c.t
        st = self.st
        self.C = [sp.csr_matrix((st[o].ravel(), ([f[o], f[o], t[o], t[o]], [f[o], t[o], f[o], t[o]])),
                                shape=(nb, nb)) for o in range(nl)]
        self.vars = c.vars
        self.nv = len(c.vars)
        self.pos = -np.ones(nb, int)
        self.pos[c.vars] = np.arange(self.nv)
        self.nvar = 2 * self.nv
        self.xb = c.x_of(c.V0)

    def Y_of(self, O):
        Y = self.Y
        for o in O:
            Y = Y - self.C[o]
        return Y.tocsr()

    def F(self, Y, x, P):
        c = self.c
        V = c.V_of(x)
        S = V * np.conj(Y @ V)
        return np.concatenate([S.real[c.vars] - P[c.vars], S.imag[c.pq] - c.Qspec[c.pq],
                               np.abs(V[c.pv]) ** 2 - c.Vset[c.pv] ** 2])

    def J(self, Y, x):
        c, nv = self.c, self.nv
        V = c.V_of(x)
        I = Y @ V
        DI, DV, Yc = sp.diags(np.conj(I)), sp.diags(V), Y.conj()
        dVe = (DI + DV @ Yc).tocsc()[:, c.vars].tocsr()
        dVf = (1j * (DI - DV @ Yc)).tocsc()[:, c.vars].tocsr()
        rowsP = sp.hstack([dVe[c.vars].real, dVf[c.vars].real])
        rowsQ = sp.hstack([dVe[c.pq].imag, dVf[c.pq].imag])
        n = len(c.pv)
        p = self.pos[c.pv]
        rowsV = sp.csr_matrix((np.r_[2 * V[c.pv].real, 2 * V[c.pv].imag], (np.r_[np.arange(n), np.arange(n)],
                                                                            np.r_[p, nv + p])), shape=(n, 2 * nv))
        return sp.vstack([rowsP, rowsQ, rowsV]).tocsc()

    def newton(self, Y, x0, P, tol=1e-10, maxit=20):
        """Newton from ``x0``. Returns ``(x, converged, lu)``, ``lu`` the factorized Jacobian at ``x``."""
        x = x0.copy()
        for _ in range(maxit):
            Fx = self.F(Y, x, P)
            if not np.all(np.isfinite(Fx)):
                return x, False, None
            if np.max(np.abs(Fx)) < tol:
                try:
                    return x, True, spl.splu(self.J(Y, x))
                except RuntimeError:
                    return x, False, None
            try:
                x = x - spl.splu(self.J(Y, x)).solve(Fx)
            except RuntimeError:
                return x, False, None
            if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > 3:
                return x, False, None
        return x, False, None

    def flows(self, x):
        """Branch-end complex power ``(S_from, S_to)`` and currents from the model stamps."""
        c, st = self.c, self.st
        V = c.V_of(x)
        Vf, Vt = V[c.f], V[c.t]
        If = st[:, 0, 0] * Vf + st[:, 0, 1] * Vt
        It = st[:, 1, 0] * Vf + st[:, 1, 1] * Vt
        return Vf * np.conj(If), Vt * np.conj(It), If, It, V


def criteria_bounds(st, f, t, V, rad, gam=None):
    """Lemma D1: upper bounds on ``|S_from|``, ``|S_to|`` over ``|V - Vhat| <= rad`` (per bus)."""
    gam = gamma(8) if gam is None else gam
    out = []
    for a, own, oth in ((0, f, t), (1, t, f)):
        y_own, y_oth = st[:, a, a], st[:, a, 1 - a]
        I = y_own * V[own] + y_oth * V[oth]
        S = V[own] * np.conj(I)
        yV = np.abs(y_own) * np.abs(V[own]) + np.abs(y_oth) * np.abs(V[oth])
        yr = np.abs(y_own) * rad[own] + np.abs(y_oth) * rad[oth]
        out.append(up(np.abs(S) + rad[own] * (yV + yr) + np.abs(V[own]) * yr + gam * np.abs(V[own]) * yV, 8))
    return out[0], out[1]


def ac_ratings(name, alpha=1.25, rfloor=0.25, cache=True):
    """AC MVA ratings (p.u.) in the v8 convention, from the N-1 AC flows at ``lambda = 1``.

    ``R_m = alpha max(F_m, F_25)``, ``F_m`` the largest MVA flow at either end of ``m`` over the
    base case and every non-bridge single outage, ``F_25`` the 25th percentile of the ``F_m``.
    """
    here = os.path.join(os.path.dirname(__file__), "..", "..", "..", "paper3_ac_screening", "results", f"ac_ratings_{name}.json")
    if cache and os.path.exists(here):
        return np.array(json.load(open(here))["R"])
    c = ACCase(1.0, name)
    net = ACNet(c)
    Sf, St, *_ = net.flows(net.xb)
    F = np.maximum(np.abs(Sf), np.abs(St))
    for o in non_bridge(c):
        x, ok, _ = net.newton(net.Y_of((o,)), net.xb, c.Pspec)
        if ok:
            Sf, St, *_ = net.flows(x)
            v = np.maximum(np.abs(Sf), np.abs(St))
            v[o] = 0
            F = np.maximum(F, v)
    R = alpha * np.maximum(F, np.percentile(F, 100 * rfloor))
    if cache:
        json.dump(dict(name=name, alpha=alpha, rfloor=rfloor, R=R.tolist()), open(here, "w"))
    return R


def ac_vband(name, alpha=1.25, rfloor=0.25, vmin=0.95, vmax=1.05, cache=True, qlim=False):
    """Per-bus post-contingency voltage band, calibrated from N-1 like :func:`ac_ratings`.

    ``d-_i`` (``d+_i``) is the largest drop (rise) of ``|V_i|`` from the base case over every
    non-bridge single outage at ``lambda = 1``; ``d-_25`` (``d+_25``) the 25th percentile over
    PQ buses. ``lo_i = min(vmin, V0_i - alpha max(d-_i, d-_25))`` and
    ``hi_i = max(vmax, V0_i + alpha max(d+_i, d+_25))``. Every N-1 state at the base dispatch is
    then inside the band with margin, as the thermal rule makes it inside the ratings.
    Returns ``(lo, hi)`` over all buses (meaningful at PQ buses).

    With ``qlim`` the base and every N-1 state are solved with generator reactive limits (E.10i), so the band
    is calibrated on the model it is used with.
    """
    tag = "_qlim" if qlim else ""
    here = os.path.join(os.path.dirname(__file__), "..", "..", "..", "paper3_ac_screening", "results", f"ac_vband_{name}{tag}.json")
    if cache and os.path.exists(here):
        d = json.load(open(here))
        return np.array(d["lo"]), np.array(d["hi"])
    c = ACCase(1.0, name, qlim=qlim)
    net = ACNet(c)
    V0 = np.abs(c.V_of(net.xb))
    dn, dp = np.zeros(c.nb), np.zeros(c.nb)
    for o in non_bridge(c):
        if qlim:
            from .qlim import newton_qlim
            x, ok, _, _, _ = newton_qlim(c, net.Y_of((o,)), net.xb, c.qlo, c.qhi, tol=1e-10)
        else:
            x, ok, _ = net.newton(net.Y_of((o,)), net.xb, c.Pspec)
        if ok:
            V = np.abs(c.V_of(x))
            dn, dp = np.maximum(dn, V0 - V), np.maximum(dp, V - V0)
    pq = np.asarray(c.pq, int)
    fn, fp = np.percentile(dn[pq], 100 * rfloor), np.percentile(dp[pq], 100 * rfloor)
    lo = np.minimum(vmin, V0 - alpha * np.maximum(dn, fn))
    hi = np.maximum(vmax, V0 + alpha * np.maximum(dp, fp))
    if cache:
        json.dump(dict(name=name, alpha=alpha, rfloor=rfloor, vmin=vmin, vmax=vmax,
                       lo=lo.tolist(), hi=hi.tolist(), dn=dn.tolist(), dp=dp.tolist()), open(here, "w"))
    return lo, hi


def _graph(c, out=()):
    G = nx.MultiGraph()
    G.add_nodes_from(range(c.nb))
    for o in range(c.nl):
        if o not in out:
            G.add_edge(int(c.f[o]), int(c.t[o]), key=o)
    return G


def _bridges(G):
    """Branch ids that are bridges of a multigraph (parallel branches are never bridges)."""
    out = set()
    for a, b in nx.bridges(nx.Graph(G)):
        if G.number_of_edges(a, b) == 1:
            out.add(int(next(iter(G[a][b]))))
    return out


def non_bridge(c):
    br = _bridges(_graph(c))
    return np.array([o for o in range(c.nl) if o not in br])


class ACAdjust:
    """Part D on one study case.

    Parameters
    ----------
    name, lam : case and loading.
    ramp : ramp fraction of ``pmax`` (Part B uses 0.1).
    vmin, vmax : nominal PQ-bus voltage band.
    vband : ``"n1"`` (default) monitors every PQ bus against the N-1-calibrated band of
        :func:`ac_vband` (which contains ``[vmin, vmax]``); ``"fixed"`` uses ``[vmin, vmax]`` and
        leaves out PQ buses outside it in the base case (v8 convention). ``self.vmin`` and
        ``self.vmax`` are arrays over ``self.mon``. Every bus must stay in ``[0.5, 1.5]`` (part
        of "acceptable solution").
    ratings : MVA ratings in p.u.; default :func:`ac_ratings`.
    """

    TAU = dict(th=1e-3, v=1e-4)          # SLP target margins (thermal relative, voltage p.u.)
    COLLECT = dict(th=2e-2, v=5e-3)      # rows within this of their limit are linearized
    BUDGET = 900.0                       # wall seconds per first contingency, then "undecided"
    LP_LIMIT = 600.0                     # HiGHS time limit per relaxation LP
    ADD = 10                             # scenarios added to the relaxation per round, worst first
    CONIC = True                         # use the Clarabel conic oracle to choose cuts
    PSD = True                           # Lemma D4 clique PSD cuts (chordal SDP relaxation, outer-approximated)
    PSD_DUAL_REL = 1e-9                  # conic oracle: clique dual eigenvectors above this x the largest are cuts
    PSD_DUAL_MAX = 0                     # ... at most this many per clique and scenario (0: no cap)
    CURRENT = True                       # Lemma D3 current cuts in the relaxation
    ACTIVE = 2e-3                        # scenarios within this of the SLP's worst value form the conflict set
    STALL = 3                            # cut rounds with t = 0 before the relaxation gives up
    RHO0 = 0.05                          # initial SLP trust region, fraction of each control's range
    ELASTIC = 1e4                        # SLP penalty on the largest remaining violation
    MINIMAX = True                       # step 4 of Algorithm D2: multistart minimax search on undecided k
    MS_RANDOM = 8                        # random starts of that search
    MS_BUDGET = 1800.0                   # wall seconds for that search
    verbose = False                      # timestamped progress lines from every phase

    def log(self, msg):
        if self.verbose:
            t0 = getattr(self, "_t0", time.time())
            print(f"  [{time.strftime('%H:%M:%S')} +{time.time() - t0:7.1f}s] k={getattr(self, '_k', '-')} {msg}",
                  flush=True)

    def _check(self, where):
        t0 = getattr(self, "_t0", None)
        if t0 is not None and time.time() - t0 > self.BUDGET:
            raise _Timeout(where)

    def __init__(self, name="case118", lam=1.0, ramp=0.1, vmin=0.95, vmax=1.05, ratings=None, vband="n1",
                 qlim=False):
        c = ACCase(lam, name, qlim=qlim)
        self.qlim = bool(qlim)
        self.name, self.lam, self.ramp, self.vband = name, lam, ramp, vband
        self.c = c
        self.net = ACNet(c)
        self.R = ac_ratings(name) if ratings is None else np.asarray(ratings, float)
        if vband == "n1":
            # with reactive limits the held generator buses are PQ in the base, but they are not load buses
            self.mon = np.array([i for i in c.pq if i not in getattr(c, "held", {})], int)
            lo, hi = ac_vband(name, vmin=vmin, vmax=vmax, qlim=self.qlim)
            self.vmin, self.vmax = lo[self.mon], hi[self.mon]
        else:
            Vb = np.abs(c.V0)
            self.mon = np.array([i for i in c.pq if vmin <= Vb[i] <= vmax], int)
            self.vmin, self.vmax = np.full(len(self.mon), vmin), np.full(len(self.mon), vmax)
        self.E = non_bridge(c)
        self.Gfull = _graph(c)
        gen = c.gen
        on = gen[:, 7] > 0
        gb = gen[on, 0].astype(int)
        base = c.base
        pg, pmax, pmin = gen[on, 1] / base, gen[on, 8] / base, gen[on, 9] / base
        lo_u = np.maximum(pmin - pg, -ramp * pmax)
        hi_u = np.minimum(pmax - pg, ramp * pmax)
        keep = gb != c.ref
        self.gb = np.unique(gb[keep])
        self.lo = np.array([lo_u[keep][gb[keep] == b].sum() for b in self.gb])
        self.hi = np.array([hi_u[keep][gb[keep] == b].sum() for b in self.gb])
        self.G = len(self.gb)
        self.P0 = c.Pspec.copy()
        self.EP = np.zeros((self.net.nvar, self.G))
        self.EP[self.net.pos[self.gb], np.arange(self.G)] = 1.0
        nl = c.nl
        self.nmon = len(self.mon)
        self.kind = np.r_[np.zeros(2 * nl, int), np.ones(2 * self.nmon, int)]       # 0 thermal, 1 voltage
        self.tau = np.where(self.kind == 0, self.TAU["th"], self.TAU["v"])
        self.coll = np.where(self.kind == 0, self.COLLECT["th"], self.COLLECT["v"])
        # bus pairs for the relaxation
        keys = {}
        self.pkey = np.zeros(nl, int)
        self.psign = np.zeros(nl)
        for o in range(nl):
            a, b = int(c.f[o]), int(c.t[o])
            key = (min(a, b), max(a, b))
            self.pkey[o] = keys.setdefault(key, len(keys))
            self.psign[o] = 1.0 if a < b else -1.0
        # chordal extension: every pair of a clique is lifted (valid in any scenario, since
        # w_ab = V_a conj(V_b) for any two buses); the clique matrices carry the PSD cuts
        Hc, _ = nx.complete_to_chordal_graph(nx.Graph(self.Gfull))
        for a, b in Hc.edges():
            keys.setdefault((min(a, b), max(a, b)), len(keys))
        self.pairs = np.array(sorted(keys, key=keys.get))
        self.slack_box = None                # (lo, hi) real injection at the slack bus, p.u.
        self.cliques = []
        for cl in nx.chordal_graph_cliques(Hc):
            if len(cl) < 3:
                continue
            cl = np.array(sorted(cl))
            ia, ib = np.triu_indices(len(cl), 1)
            self.cliques.append((cl, ia, ib, np.array([keys[(cl[x], cl[y])] for x, y in zip(ia, ib)])))

    # ------------------------------------------------------------------ evaluation
    def P_of(self, u):
        P = self.P0.copy()
        P[self.gb] = P[self.gb] + u
        return P

    def partners(self, k):
        br = _bridges(_graph(self.c, (int(k),)))
        return np.array([j for j in self.E if j != k and j not in br], int)

    def h(self, x, O):
        """Criterion values (<= 0 acceptable): thermal ``|S|/R - 1`` per end, voltage in p.u."""
        Sf, St, _, _, V = self.net.flows(x)
        th = np.r_[np.abs(Sf) / self.R - 1, np.abs(St) / self.R - 1]
        for o in O:
            th[o] = th[self.c.nl + o] = -np.inf
        aV = np.abs(V[self.mon])
        return np.r_[th, aV - self.vmax, self.vmin - aV]

    def grad(self, x, lu, rows):
        """``dh/du`` for the given criterion rows: ``dx/du = J^-1 E_P``."""
        c, nv, nl = self.c, self.net.nv, self.c.nl
        X = lu.solve(self.EP)
        dV = np.zeros((c.nb, self.G), complex)
        dV[c.vars] = X[:nv] + 1j * X[nv:]
        Sf, St, If, It, V = self.net.flows(x)
        st = self.net.st
        out = np.zeros((len(rows), self.G))
        for n, r in enumerate(rows):
            if r < 2 * nl:
                m, end = r % nl, r // nl
                a, b = (c.f[m], c.t[m]) if end == 0 else (c.t[m], c.f[m])
                I = If[m] if end == 0 else It[m]
                S = Sf[m] if end == 0 else St[m]
                dI = st[m, end, end] * dV[a] + st[m, end, 1 - end] * dV[b]
                dS = dV[a] * np.conj(I) + V[a] * np.conj(dI)
                out[n] = np.real(np.conj(S) * dS) / max(abs(S), 1e-12) / self.R[m]
            else:
                q = r - 2 * nl
                i = self.mon[q % self.nmon]
                dv = np.real(np.conj(V[i]) * dV[i]) / abs(V[i])
                out[n] = dv if q < self.nmon else -dv
        return out

    def grad_all(self, x, lu):
        """``dh/du`` for every criterion row at once (vectorized :meth:`grad`)."""
        c, nv = self.c, self.net.nv
        X = lu.solve(self.EP)
        dV = np.zeros((c.nb, self.G), complex)
        dV[c.vars] = X[:nv] + 1j * X[nv:]
        Sf, St, If, It, V = self.net.flows(x)
        st = self.net.st
        out = []
        for end, (own, oth, I, S) in enumerate(((c.f, c.t, If, Sf), (c.t, c.f, It, St))):
            dI = st[:, end, end, None] * dV[own] + st[:, end, 1 - end, None] * dV[oth]
            dS = dV[own] * np.conj(I)[:, None] + V[own, None] * np.conj(dI)
            out.append(np.real(np.conj(S)[:, None] * dS) / np.maximum(abs(S), 1e-12)[:, None] / self.R[:, None])
        i = self.mon
        dv = np.real(np.conj(V[i])[:, None] * dV[i]) / abs(V[i])[:, None]
        return np.vstack(out + [dv, -dv])

    def evaluate(self, scen, Ys, u, X0=None):
        P = self.P_of(u)
        xs, ok, H, lus = {}, {}, {}, {}
        xk0 = X0.get(scen[0]) if X0 else None
        for s in scen:
            starts = [X0[s]] if X0 and s in X0 else []
            if len(s) == 2 and scen[0] in xs and ok[scen[0]]:
                starts.append(xs[scen[0]])
            elif xk0 is not None:
                starts.append(xk0)
            starts.append(self.net.xb)
            for x0 in starts:
                x, conv, lu = self.net.newton(Ys[s], x0, P)
                if conv:
                    V = np.abs(self.c.V_of(x))
                    conv = bool(V.min() >= 0.5 and V.max() <= 1.5)
                if conv:
                    break
            xs[s], ok[s], lus[s] = x, conv, lu
            H[s] = self.h(x, s) if conv else None
        return xs, ok, H, lus

    # ------------------------------------------------------------------ Algorithm D1
    def slp(self, k, scen, Ys, u0, X0=None, max_iter=40):
        """Trust-region sequential LP from ``u0``. Returns ``(status, u, xs, collected, hist)``.

        Each step solves the elastic LP ``min M s + sum |u|`` subject to
        ``h + g (u' - u) <= -tau + s``, ``s >= 0`` over the collected rows, inside the box
        ``|u' - u| <= rho (hi - lo)``. The LP always has a solution, so a step that cannot remove
        every violation still reduces the worst one. A step is accepted when the worst AC
        criterion over all scenarios decreases; then ``rho`` grows, otherwise it shrinks by 4.
        The linearization is trusted only on small steps: ``rho`` starts at ``RHO0``.

        ``status``: ``"feasible"`` (every row <= 0 at ``u``), ``"nosol"`` (a scenario without
        AC solution at ``u``), ``"stalled"`` (``rho`` below ``1e-4``) or ``"maxit"``.
        """
        u = np.asarray(u0, float).copy()
        xs, ok, H, lus = self.evaluate(scen, Ys, u, X0)
        collected = {}
        hist = []
        span = np.maximum(self.hi - self.lo, 1e-9)
        rho = self.RHO0
        G = self.G
        status = "maxit"
        for it in range(max_iter + 1):
            if not all(ok.values()):
                status = "nosol"
                for s in scen:
                    if not ok[s]:
                        collected.setdefault(s, set())
                break
            worst = max(float(np.max(H[s])) for s in scen)
            hist.append(worst)
            self.log(f"slp it {it}: worst {worst:+.5f}, |u|_1 {np.abs(u).sum():.4f}, rho {rho:.2e}, "
                     f"rows {sum(len(v) for v in collected.values())}")
            if worst <= 0:
                status = "feasible"
                break
            self._check("slp")
            if it == max_iter:
                break
            if rho < 1e-4:
                status = "stalled"
                break
            for s in scen:
                rows = np.flatnonzero(H[s] > -self.coll)
                if len(rows):
                    collected.setdefault(s, set()).update(rows.tolist())
            A, b = [], []
            for s, rows in collected.items():
                rows = np.array(sorted(rows))
                g = self.grad(xs[s], lus[s], rows)
                A.append(g)
                b.append(-self.tau[rows] - H[s][rows] + g @ u)
            A, b = np.vstack(A), np.concatenate(b)
            lo = np.maximum(self.lo, u - rho * span)
            hi = np.minimum(self.hi, u + rho * span)
            # variables [u' (G), w = |u'| (G), s]
            cvec = np.r_[np.zeros(G), np.ones(G), self.ELASTIC]
            I, z = np.eye(G), np.zeros((G, 1))
            Aub = np.vstack([np.hstack([A, np.zeros((len(b), G)), -np.ones((len(b), 1))]),
                             np.hstack([I, -I, z]), np.hstack([-I, -I, z])])
            bub = np.r_[b, np.zeros(2 * G)]
            r = linprog(cvec, A_ub=Aub, b_ub=bub, bounds=list(zip(lo, hi)) + [(0, None)] * (G + 1),
                        method="highs")
            if r.status != 0:                      # numerical trouble only: the LP is always feasible
                rho /= 4
                continue
            un = r.x[:G]
            xs2, ok2, H2, lus2 = self.evaluate(scen, Ys, un, xs)
            worst2 = max(float(np.max(H2[s])) for s in scen) if all(ok2.values()) else np.inf
            if worst2 < worst:
                u, xs, ok, H, lus = un, xs2, ok2, H2, lus2
                rho = min(2 * rho, 1.0)
            else:
                rho /= 4
        return status, u, xs, collected, hist

    # ------------------------------------------------------------------ D.4c minimax search
    TARGET = -2e-5                       # minimax search stops once every criterion is this far inside

    def minimax(self, scen, Ys, u0, X0=None, rho=0.05, iters=40, reach=1e-3):
        """Trust-region minimax SLP (Madsen type) for ``phi(u) = max_s max_chi h``. Returns ``(u, xs, phi)``.

        Each step solves ``min t`` subject to ``h + g (u' - u) <= t`` over every row of every
        scenario that could reach the current worst value within the step
        (``h + |g| rho span > phi - reach``), inside ``|u' - u| <= rho span``. The step is accepted
        when the actual decrease is at least 1% of the predicted one; ``rho`` follows the ratio.
        Unlike Algorithm D1 there is no target margin and no cost term, so it converges to a
        local minimax point instead of stopping where the margin cannot be met.
        """
        u = np.asarray(u0, float).copy()
        xs, ok, H, lus = self.evaluate(scen, Ys, u, X0)
        if not all(ok.values()):
            return u, xs, np.inf
        phi = max(float(np.max(H[s])) for s in scen)
        span = self.hi - self.lo
        for it in range(iters):
            if phi <= self.TARGET or rho < 1e-5:
                break
            self._check("minimax")
            A, b = [], []
            for s in scen:
                g = self.grad_all(xs[s], lus[s])
                rr = np.flatnonzero(np.isfinite(H[s]) & (H[s] + np.abs(g) @ (rho * span) > phi - reach))
                if len(rr):
                    A.append(np.hstack([g[rr], -np.ones((len(rr), 1))]))
                    b.append(g[rr] @ u - H[s][rr])
            bd = list(zip(np.maximum(self.lo, u - rho * span), np.minimum(self.hi, u + rho * span))) + [(None, None)]
            r = linprog(np.r_[np.zeros(self.G), 1.0], A_ub=np.vstack(A), b_ub=np.concatenate(b), bounds=bd,
                        method="highs")
            if r.status != 0:
                rho /= 4
                continue
            un, pred = r.x[:-1], phi - r.fun
            if pred <= 1e-10:
                break
            xs2, ok2, H2, lus2 = self.evaluate(scen, Ys, un, xs)
            phi2 = max(float(np.max(H2[s])) for s in scen) if all(ok2.values()) else np.inf
            ratio = (phi - phi2) / pred
            if ratio > 0.01:
                u, xs, H, lus, phi = un, xs2, H2, lus2, phi2
                rho = min(2 * rho, 0.5) if ratio > 0.75 else (rho / 2 if ratio < 0.25 else rho)
            else:
                rho /= 4
            self.log(f"minimax it {it}: phi {phi:+.7f}, predicted {pred:.2e}, ratio {ratio:+.2f}, rho {rho:.1e}")
        return u, xs, phi

    def polish(self, scen, Ys, u0, X0=None, tr=0.05, outer=6, reach=1e-3):
        """SQP polish of a minimax point: SLSQP on ``min t, h_r(x_s(u)) <= t`` with the states
        implicit (Newton per scenario, exact gradients), over the rows that can reach the worst
        value inside the trust box ``|u' - u| <= tr span``. Every step is re-checked over all
        scenarios and accepted only if the worst criterion decreases. Returns ``(u, xs, phi)``."""
        from scipy.optimize import minimize
        u = np.asarray(u0, float).copy()
        xs, ok, H, lus = self.evaluate(scen, Ys, u, X0)
        if not all(ok.values()):
            return u, xs, np.inf
        phi = max(float(np.max(H[s])) for s in scen)
        span = self.hi - self.lo
        for o in range(outer):
            if phi <= self.TARGET or tr < 1e-4:
                break
            self._check("polish")
            sel = {}
            for s in scen:
                g = self.grad_all(xs[s], lus[s])
                rr = np.flatnonzero(np.isfinite(H[s]) & (H[s] + 2 * np.abs(g) @ (tr * span) > phi - reach))
                if len(rr):
                    sel[s] = rr
            n = sum(len(v) for v in sel.values())
            cache = {}

            def ev(uu, sel=sel, cache=cache):
                key = uu.tobytes()
                if key not in cache:
                    P, hv, gv = self.P_of(uu), [], []
                    for s, rr in sel.items():
                        x, conv, lu = self.net.newton(Ys[s], xs[s], P)
                        if not conv:
                            cache[key] = None
                            return None
                        hv.append(self.h(x, s)[rr])
                        gv.append(self.grad_all(x, lu)[rr])
                    cache[key] = (np.concatenate(hv), np.vstack(gv))
                return cache[key]

            def cf(z):
                e = ev(z[:-1])
                return np.full(n, -1.0) if e is None else z[-1] - e[0]

            def cj(z):
                e = ev(z[:-1])
                return np.hstack([-(np.zeros((n, self.G)) if e is None else e[1]), np.ones((n, 1))])

            bnds = list(zip(np.maximum(self.lo, u - tr * span), np.minimum(self.hi, u + tr * span))) + [(None, None)]
            r = minimize(lambda z: z[-1], np.r_[u, phi], jac=lambda z: np.r_[np.zeros(self.G), 1.0], method="SLSQP",
                         bounds=bnds, constraints=[dict(type="ineq", fun=cf, jac=cj)],
                         options=dict(maxiter=100, ftol=1e-12))
            un = np.clip(r.x[:-1], self.lo, self.hi)
            xs2, ok2, H2, lus2 = self.evaluate(scen, Ys, un, xs)
            phi2 = max(float(np.max(H2[s])) for s in scen) if all(ok2.values()) else np.inf
            self.log(f"polish {o}: tr {tr:.1e}, {n} rows, model {r.fun:+.7f}, phi {phi:+.7f} -> {phi2:+.7f}")
            if phi2 < phi - 1e-9:
                u, xs, H, lus = un, xs2, H2, lus2
                if phi2 > r.fun + 0.5 * (phi - r.fun):
                    tr /= 2
                phi = phi2
            else:
                tr /= 4
        return u, xs, phi

    def multistart(self, k, starts=(), n_random=16, seed=None, polish_below=0.05):
        """D.4c: local minimax search from several controls; prove the first that is secure.

        Starts: the given ``starts`` (e.g. the evidence control of an undecided run), ``u = 0``,
        the centre of ``U_k`` and ``n_random`` Latin-hypercube points of ``U_k``. Each runs
        :meth:`minimax`, then :meth:`polish` if it ends below ``polish_below``. The search stops at
        the first control with every criterion below ``TARGET`` and proves it by Theorem D1.
        This is a heuristic; only the proof decides. Returns a dict with ``runs`` (one
        local minimax value per start), ``best`` and, if secure, ``u`` and ``cert``.
        """
        k = int(k)
        J = self.partners(k)
        scen = [(k,)] + [(k, int(j)) for j in J]
        Ys = {s: self.net.Y_of(s) for s in scen}
        rng = np.random.default_rng(k if seed is None else seed)
        lhs = (rng.permuted(np.tile(np.arange(n_random), (self.G, 1)), axis=1).T
               + rng.random((n_random, self.G))) / max(n_random, 1)
        S = [(name, np.asarray(u0, float)) for name, u0 in starts]
        S += [("zero", np.zeros(self.G)), ("center", (self.lo + self.hi) / 2)]
        S += [(f"lhs{i}", self.lo + lhs[i] * (self.hi - self.lo)) for i in range(n_random)]
        out = dict(k=k, runs=[], best=np.inf)
        best_u = None
        for name, u0 in S:
            try:
                u, xs, phi = self.minimax(scen, Ys, u0)
                if np.isfinite(phi) and phi < polish_below:
                    u, xs, phi = self.polish(scen, Ys, u, xs)
            except _Timeout:
                out["timeout"] = True
                self.log(f"multistart: budget reached during start {name}")
                break
            out["runs"].append(dict(start=name, phi=float(phi), redispatch=float(np.abs(u).sum() * self.c.base)))
            self.log(f"multistart {name}: local minimax {phi:+.6f}")
            if phi < out["best"]:
                out["best"], best_u = float(phi), u
            if phi <= self.TARGET:
                break
        out["u"] = None if best_u is None else best_u.tolist()
        if out["best"] < 0:
            cert = self.certify(k, best_u, J)
            out["cert"] = {x: cert[x] for x in ("ok", "n_cert", "n_scen", "max_margin", "max_rad")}
        return out

    # ------------------------------------------------------------------ Theorem D1
    def certify(self, k, u, partners=None, chunk=60):
        """Rigorous enclosure of every scenario of ``k`` at adjustment ``u`` (Theorem D1).

        Returns a dict with ``ok`` (all scenarios proven within limits), ``n_cert`` (enclosures
        found), ``n_scen``, ``max_margin`` (largest criterion upper bound, <= 0 means within limits),
        ``max_rad`` and the tier counts (``post``: post-k chord tier, ``newton``: last tier).
        """
        J = self.partners(k) if partners is None else np.asarray(partners, int)
        if np.any(u) or not hasattr(self, "_cim0"):
            c2 = copy.copy(self.c)
            c2.Pspec = self.P_of(u)
            cm = CIM(c=c2, rigorous=True)
            if not np.any(u):
                self._cim0 = cm
        else:
            cm = self._cim0
        base = cm.post_base(int(k))
        xk, Akinv, conv, Jk, dAk = base
        res = dict(k=int(k), n_scen=1 + len(J), n_cert=0, post=0, newton=0, ok=False, max_margin=np.inf,
                   max_rad=np.inf)
        if not conv:
            return res
        r0 = cm._certify(xk[None], xk[None], Akinv[None], [cm.ypair((int(k),))], [DenseDefect(Akinv, Jk, dAk)])
        boxes = [((int(k),), r0[1][0], r0[2][0])] if r0[0][0] else []
        okJ = np.zeros(len(J), bool)
        X = np.zeros((len(J), cm.nvar))
        RHO = np.zeros((len(J), cm.nv + len(cm.pv)))
        for a in range(0, len(J), chunk):
            s_ = slice(a, a + chunk)
            o, x, rho, _, _ = cm.enclose_post(int(k), J[s_], base=base)
            okJ[s_], X[s_], RHO[s_] = o, x, rho
        res["post"] = int(okJ.sum())
        left = np.flatnonzero(~okJ)
        if len(left):
            o, x, rho = cm.enclose_newton(np.full(len(left), int(k)), J[left])
            okJ[left], X[left], RHO[left] = o, x, rho
            res["newton"] = int(o.sum())
        boxes += [((int(k), int(j)), X[i], RHO[i]) for i, j in enumerate(J) if okJ[i]]
        res["n_cert"] = len(boxes)
        worst, wrad = -np.inf, 0.0
        nb = self.c.nb
        for O, x, rho in boxes:
            V, _ = cm.unpack(x)
            rad = np.zeros(nb)
            rad[cm.nsb] = up(rho[:cm.nv], 2)
            uf, ut = criteria_bounds(cm.st, self.c.f, self.c.t, V, rad)
            th = up(np.maximum(uf, ut) / self.R, 2) - 1
            th[list(O)] = -np.inf
            aV = np.abs(V)
            vhi = up(aV + rad, 2)
            vlo = (aV - rad) * (1 - 4 * UNIT)
            m = self.mon
            band = max(float(np.max(vhi)) - 1.5, 0.5 - float(np.min(vlo)))
            worst = max(worst, float(np.max(th)), float(np.max(vhi[m] - self.vmax)),
                        float(np.max(self.vmin - vlo[m])), band)
            wrad = max(wrad, float(rad.max()))
        res["max_margin"], res["max_rad"] = worst, wrad
        res["ok"] = bool(len(boxes) == res["n_scen"] and worst <= 0)
        return res

    # ------------------------------------------------------------------ Theorems D2-D3
    def _cbounds(self):
        c = self.c
        lo = np.full(c.nb, 0.25)
        hi = np.full(c.nb, 2.25)
        lo[self.mon], hi[self.mon] = self.vmin ** 2, self.vmax ** 2
        fixed = np.r_[c.pv, c.ref]
        v2 = c.Vset[fixed] ** 2
        lo[fixed], hi[fixed] = v2 * (1 - 8 * UNIT), v2 * (1 + 8 * UNIT)
        return lo, hi

    def _relax_build(self, scen, cuts):
        """LP ``min t`` of the softened relaxation over the scenarios (Theorem D3 form)."""
        c = self.c
        nb, G = c.nb, self.G
        clo, chi = self._cbounds()
        st, ysh = self.net.st, self.net.ysh
        rows, cols, vals, rhs = [], [], [], []
        lb, ub = list(self.lo), list(self.hi)
        lb.append(-np.inf)
        ub.append(np.inf)
        it = G
        nrow = [0]

        def add(cc, vv, r, eq=False):
            for sgn in ((1.0, -1.0) if eq else (1.0,)):
                rows.extend([nrow[0]] * (len(cc) + 1))
                cols.extend(list(cc) + [it])
                vals.extend([sgn * v for v in vv] + [-1.0])
                rhs.append(sgn * r)
                nrow[0] += 1

        layout = {}
        off = G + 1
        gpos = {int(b): n for n, b in enumerate(self.gb)}
        for s in scen:
            B = np.array([o for o in range(c.nl) if o not in s])
            pk = self.pkey[B]
            if self.PSD:
                pids, inv = np.arange(len(self.pairs)), pk
            else:
                pids, inv = np.unique(pk, return_inverse=True)
            npair, nB = len(pids), len(B)
            ic, ipc, ips = off, off + nb, off + nb + npair
            ipq = ips + npair                                  # p_e at ipq + e, q_e at ipq + 2 nB + e
            n = nb + 2 * npair + 4 * nB
            layout[s] = dict(B=B, pids=pids, inv=inv, ic=ic, ipc=ipc, ips=ips, ipq=ipq, nB=nB, off=off, n=n,
                             row0=nrow[0])
            lb += list(clo)
            ub += list(chi)
            pa, pb = self.pairs[pids, 0], self.pairs[pids, 1]
            pbnd = up(np.sqrt(chi[pa] * chi[pb]), 2)
            lb += list(-pbnd) * 2
            ub += list(pbnd) * 2
            Rb = np.repeat(self.R[B], 2)                       # ends interleaved: e = 2 i (from), 2 i + 1 (to)
            lb += list(-Rb) * 2
            ub += list(Rb) * 2
            Pbus = {i: [] for i in range(nb)}
            Qbus = {i: [] for i in range(nb)}
            for i, o in enumerate(B):
                f, t = int(c.f[o]), int(c.t[o])
                sg = self.psign[o]
                cp, sp_ = ipc + inv[i], ips + inv[i]
                y = st[o]
                ef, et = 2 * i, 2 * i + 1
                pf, qf = ipq + ef, ipq + 2 * nB + ef
                pt, qt = ipq + et, ipq + 2 * nB + et
                add([pf, ic + f, cp, sp_], [1.0, -y[0, 0].real, -y[0, 1].real, -sg * y[0, 1].imag], 0.0, eq=True)
                add([qf, ic + f, sp_, cp], [1.0, y[0, 0].imag, -sg * y[0, 1].real, y[0, 1].imag], 0.0, eq=True)
                add([pt, ic + t, cp, sp_], [1.0, -y[1, 1].real, -y[1, 0].real, sg * y[1, 0].imag], 0.0, eq=True)
                add([qt, ic + t, sp_, cp], [1.0, y[1, 1].imag, sg * y[1, 0].real, y[1, 0].imag], 0.0, eq=True)
                if self.CURRENT:
                    # Lemma D3: |I|^2 at each end is linear in (c, w) and at most R^2 / lo_own
                    for yaa, yab, own, oth, sgn in ((y[0, 0], y[0, 1], f, t, sg), (y[1, 1], y[1, 0], t, f, -sg)):
                        al = yaa * np.conj(yab)
                        cc = [ic + own, ic + oth, cp, sp_]
                        vv = [abs(yaa) ** 2, abs(yab) ** 2, 2 * al.real, -2 * al.imag * sgn]
                        mz = [chi[own], chi[oth], pbnd[inv[i]], pbnd[inv[i]]]
                        slack = gamma(16) * sum(abs(v) * m for v, m in zip(vv, mz))
                        add(cc, vv, float(up(self.R[o] ** 2 / clo[own] + slack, 4)))
                Pbus[f].append(pf)
                Qbus[f].append(qf)
                Pbus[t].append(pt)
                Qbus[t].append(qt)
            pqset = set(c.pq.tolist())
            for i in range(nb):
                if i == c.ref:
                    continue
                cc = Pbus[i] + [ic + i]
                vv = [1.0] * len(Pbus[i]) + [ysh[i].real]
                if i in gpos:
                    cc.append(gpos[i])
                    vv.append(-1.0)
                add(cc, vv, self.P0[i], eq=True)
                if i in pqset:
                    add(Qbus[i] + [ic + i], [1.0] * len(Qbus[i]) + [-ysh[i].imag], c.Qspec[i], eq=True)
            if self.slack_box is not None:
                # slack real injection within its unit's limits (when the problem states them)
                r_ = c.ref
                cc = Pbus[r_] + [ic + r_]
                vv = [1.0] * len(Pbus[r_]) + [ysh[r_].real]
                add(cc, vv, float(up(self.slack_box[1], 2)))
                add(cc, [-x for x in vv], float(up(-self.slack_box[0], 2)))
            for e, cs, sn in cuts[s]["th"]:
                o = B[e // 2]
                add([ipq + e, ipq + 2 * nB + e], [cs, sn], self.R[o])
            for q, n1, n2, n3 in cuts[s]["cone"]:
                a, b = self.pairs[pids[q]]
                ca = n3 - 1.0
                cb = -n3 - 1.0
                ca -= 4 * UNIT * (abs(n3) + 1)                   # round down: c >= 0, the row stays valid
                cb -= 4 * UNIT * (abs(n3) + 1)
                add([ipc + q, ips + q, ic + a, ic + b], [2 * n1, 2 * n2, ca, cb], 0.0)
            for ci, v in cuts[s].get("psd", []):
                # Lemma D4: v^H M v >= 0 for the clique matrix M of V V^H, as -(...) <= slack
                cl, ia, ib, pq = self.cliques[ci]
                al = np.conj(v[ia]) * v[ib]
                cc = list(ic + cl) + list(ipc + pq) + list(ips + pq)
                vv = list(-np.abs(v) ** 2) + list(-2 * al.real) + list(2 * al.imag)
                mz = list(chi[cl]) + list(pbnd[pq]) * 2
                add(cc, vv, float(up(gamma(16) * sum(abs(x) * m for x, m in zip(vv, mz)), 2)))
            layout[s]["row1"] = nrow[0]
            off += n
        A = sp.csr_matrix((vals, (rows, cols)), shape=(nrow[0], off))
        return A, np.array(rhs), np.array(lb), np.array(ub), layout

    @staticmethod
    def _init_cuts(lay):
        k8 = np.arange(8) * np.pi / 4
        sh = 1 - 4 * UNIT
        th = [(e, np.cos(a) * sh, np.sin(a) * sh) for e in range(2 * lay["nB"]) for a in k8]
        cone = [(q, np.cos(a) * sh, np.sin(a) * sh, 0.0) for q in range(len(lay["pids"])) for a in k8]
        return dict(th=th, cone=cone)

    def safe_bound(self, A, b, lb, ub, y):
        """Theorem D3 numerator: ``sum min(r l, r ub) - b^T y`` minus its rounding bound (t excluded)."""
        it = self.G
        keep = np.ones(A.shape[1], bool)
        keep[it] = False
        Az = A[:, keep]
        l, u_ = lb[keep], ub[keep]
        r = Az.T @ y
        num = float(np.sum(np.minimum(r * l, r * u_)) - b @ y)
        m = np.maximum(np.abs(l), np.abs(u_))
        nnz = int(np.diff(Az.tocsc().indptr).max())
        g = gamma(Az.shape[1] + A.shape[0] + nnz + 4)
        err = g * (float((abs(Az).T @ np.abs(y)) @ m) + float(np.abs(b) @ np.abs(y)))
        return num - 2 * err, num

    def conic_cuts(self, scen, cuts):
        """Conic oracle: solve the exact SOC / chordal-SDP relaxation (``min t``) with Clarabel and
        turn its dual cone multipliers into cuts of the validated formats (cone directions,
        thermal directions, clique eigenvectors). Only the choice of cuts comes from the solver;
        the proof is still the LP proof of Theorem D3. Returns the conic ``t`` (nan on failure).
        """
        import clarabel
        A, b, lb, ub, lay = self._relax_build(scen, cuts)
        n = A.shape[1]
        rows, cones = [sp.csr_matrix(A)], [clarabel.NonnegativeConeT(A.shape[0])]
        rhs = [b]
        fin = np.flatnonzero(np.isfinite(ub))
        fil = np.flatnonzero(np.isfinite(lb))
        rows += [sp.csr_matrix((np.ones(len(fin)), (np.arange(len(fin)), fin)), shape=(len(fin), n)),
                 sp.csr_matrix((-np.ones(len(fil)), (np.arange(len(fil)), fil)), shape=(len(fil), n))]
        rhs += [ub[fin], -lb[fil]]
        cones.append(clarabel.NonnegativeConeT(len(fin) + len(fil)))
        blocks = []                                      # (kind, scenario, id, first row, size)
        r0 = sum(m.shape[0] for m in rows)
        sq2 = np.sqrt(2.0)

        def block(entries, b_, cone, meta):
            nonlocal r0
            m = len(b_)
            rr, cc, vv = [], [], []
            for i, ent in enumerate(entries):
                for col, val in ent:
                    rr.append(i)
                    cc.append(col)
                    vv.append(-val)                      # s = b - A x
            rows.append(sp.csr_matrix((vv, (rr, cc)), shape=(m, n)))
            rhs.append(np.asarray(b_, float))
            cones.append(cone)
            blocks.append(meta + (r0, m))
            r0 += m
        for s_ in scen:
            L = lay[s_]
            ic, ipc, ips, ipq, nB = L["ic"], L["ipc"], L["ips"], L["ipq"], L["nB"]
            for q in range(len(L["pids"])):
                a, bb = self.pairs[L["pids"][q]]
                block([[(ic + a, 1.0), (ic + bb, 1.0)], [(ipc + q, 2.0)], [(ips + q, 2.0)],
                       [(ic + a, 1.0), (ic + bb, -1.0)]], np.zeros(4), clarabel.SecondOrderConeT(4), ("cone", s_, q))
            Rb = np.repeat(self.R[L["B"]], 2)
            for e in range(2 * nB):
                block([[], [(ipq + e, 1.0)], [(ipq + 2 * nB + e, 1.0)]], [Rb[e], 0.0, 0.0],
                      clarabel.SecondOrderConeT(3), ("th", s_, e))
            if self.PSD:
                for ci, (cl, ia, ib, pq) in enumerate(self.cliques):
                    m = len(cl)
                    E = {}
                    for x in range(m):
                        E[(x, x)] = E[(x + m, x + m)] = [(ic + cl[x], 1.0)]
                    for x, y, q in zip(ia, ib, pq):
                        E[(x, y)] = E[(x + m, y + m)] = [(ipc + q, 1.0)]
                        E[(x, y + m)] = [(ips + q, -1.0)]
                        E[(y, x + m)] = [(ips + q, 1.0)]
                    ents = []
                    for j in range(2 * m):
                        for i in range(j + 1):
                            sc_ = 1.0 if i == j else sq2
                            ents.append([(col, sc_ * v) for col, v in E.get((i, j), [])])
                    block(ents, np.zeros(len(ents)), clarabel.PSDTriangleConeT(2 * m), ("psd", s_, ci))
        Abig = sp.vstack(rows).tocsc()
        q_ = np.zeros(n)
        q_[self.G] = 1.0
        # fallback (D.4): if a solve fails numerically, retry with stronger regularization and
        # looser tolerances; if every attempt fails, the last finite dual still chooses cuts. Any
        # direction gives a valid cut (Lemmas D2, D4), so an unconverged dual costs strength only.
        sol, z, conv = None, None, False
        for reg, tol, it in ((1e-7, 1e-8, 400), (1e-4, 1e-5, 800)):
            st = clarabel.DefaultSettings()
            st.verbose = False
            st.max_iter = it
            st.static_regularization_constant = reg
            st.tol_feas = st.tol_gap_abs = st.tol_gap_rel = tol
            st.equilibrate_max_iter = 50
            sol = clarabel.DefaultSolver(sp.csc_matrix((n, n)), q_, Abig, np.concatenate(rhs), cones, st).solve()
            if str(sol.status) in ("Solved", "AlmostSolved"):
                z, conv = np.asarray(sol.z), True
                break
            self.log(f"conic oracle: status {sol.status} (regularization {reg:.0e})")
            zz = np.asarray(sol.z)
            if np.all(np.isfinite(zz)) and np.abs(zz).max() > 0:
                z = zz
        self.conic_status = str(sol.status)
        if z is None:
            return np.nan
        if not conv:
            self.log("conic oracle: using the last unconverged dual to choose cuts")
        self.conic_x, self.conic_lay = np.asarray(sol.x), lay
        added = 0
        for kind, s_, idx, r, m in blocks:
            zz = z[r:r + m]
            if kind == "cone" and zz[0] > 1e-9 and np.linalg.norm(zz[1:]) > 1e-9:
                d = -zz[1:] / np.linalg.norm(zz[1:])
                cuts[s_]["cone"].append((int(idx), float(d[0]) * (1 - 4 * UNIT), float(d[1]) * (1 - 4 * UNIT),
                                         float(d[2]) * (1 - 4 * UNIT)))
                added += 1
            elif kind == "th" and np.linalg.norm(zz[1:]) > 1e-9:
                d = -zz[1:] / np.linalg.norm(zz[1:]) * (1 - 4 * UNIT)
                cuts[s_]["th"].append((int(idx), float(d[0]), float(d[1])))
                added += 1
            elif kind == "psd" and np.abs(zz).max() > 1e-9:
                mm = int(round((np.sqrt(8 * m + 1) - 1) / 2))
                Z = np.zeros((mm, mm))
                order = [(i, j) for j in range(mm) for i in range(j + 1)]
                for val, (i, j) in zip(zz, order):
                    Z[i, j] = Z[j, i] = val if i == j else val / sq2
                lam, V = np.linalg.eigh(Z)
                h = mm // 2
                top = np.argsort(lam)[::-1][:self.PSD_DUAL_MAX or None]
                for w_, v in zip(lam[top], V.T[top]):
                    if w_ > self.PSD_DUAL_REL * max(lam.max(), 1e-30):
                        cuts[s_].setdefault("psd", []).append((int(idx), v[:h] + 1j * v[h:]))
                        added += 1
        self.log(f"conic oracle: t {sol.obj_val:+.4e}, {added} cuts from the dual, {sol.solve_time:.1f}s")
        return float(sol.obj_val) if conv else np.nan

    def relax(self, k, W, cuts=None, rounds=40, tol=1e-7):
        """Theorems D2-D3 on scenarios ``{k} U {(k, j): j in W}``.

        Returns ``(proved, bound, t_lp, u_R, cuts)``: ``proved`` if the safe bound is positive.
        """
        scen = [(int(k),)] + [(int(k), int(j)) for j in W]
        cuts = {} if cuts is None else cuts
        out = None
        flat = 0
        conic_done = not self.CONIC
        for rnd in range(rounds):
            self._check("relax")
            if any(s not in cuts for s in scen):
                _, _, _, _, lay = self._relax_build(scen, {s: dict(th=[], cone=[]) for s in scen})
                for s in scen:
                    if s not in cuts:
                        cuts[s] = self._init_cuts(lay[s])
            if not conic_done:
                self.conic_t = self.conic_cuts(scen, cuts)
                conic_done = True
            A, b, lb, ub, lay = self._relax_build(scen, cuts)
            cvec = np.zeros(A.shape[1])
            cvec[self.G] = 1.0
            tl = time.time()
            r = linprog(cvec, A_ub=A, b_ub=b, bounds=np.column_stack([lb, ub]), method="highs",
                        options=dict(time_limit=self.LP_LIMIT))
            if r.status != 0:
                self.log(f"relax |W|={len(W)} round {rnd}: LP {A.shape[0]}x{A.shape[1]} status {r.status} "
                         f"({r.message}) after {time.time() - tl:.1f}s")
                return False, -np.inf, np.nan, None, cuts
            y = np.maximum(-r.ineqlin.marginals, 0.0)
            bound, num = self.safe_bound(A, b, lb, ub, y)
            self.last_weight = {s: float(y[lay[s]["row0"]:lay[s]["row1"]].sum()) for s in scen}
            self.log(f"relax |W|={len(W)} round {rnd}: LP {A.shape[0]}x{A.shape[1]} {time.time() - tl:.1f}s, "
                     f"t {r.fun:+.3e}, safe bound {bound:+.3e}")
            out = (bound > 0, bound, float(r.fun), r.x[:self.G].copy(), cuts)
            if bound > 0:
                return out
            # t = 0: the relaxation is feasible on these scenarios; cuts rarely change that, so a
            # run of such rounds ends the attempt (giving up a proof is always sound)
            flat = flat + 1 if r.fun <= 1e-12 else 0
            if flat >= self.STALL:
                break
            z = r.x
            added = 0
            for s in scen:
                L = lay[s]
                nB, ipq, ipc, ips, ic = L["nB"], L["ipq"], L["ipc"], L["ips"], L["ic"]
                p, q = z[ipq:ipq + 2 * nB], z[ipq + 2 * nB:ipq + 4 * nB]
                Rb = np.repeat(self.R[L["B"]], 2)
                mag = np.hypot(p, q)
                for e in np.flatnonzero(mag > Rb * (1 + tol)):
                    sh = (1 - 4 * UNIT) / mag[e]
                    cuts[s]["th"].append((int(e), p[e] * sh, q[e] * sh))
                    added += 1
                npair = len(L["pids"])
                cw, sw = z[ipc:ipc + npair], z[ips:ips + npair]
                a, bb = self.pairs[L["pids"], 0], self.pairs[L["pids"], 1]
                ca, cb = z[ic + a], z[ic + bb]
                v = np.stack([2 * cw, 2 * sw, ca - cb], 1)
                nv = np.linalg.norm(v, axis=1)
                for qq in np.flatnonzero(nv > (ca + cb) + tol):
                    n_ = v[qq] / nv[qq] * (1 - 4 * UNIT)
                    cuts[s]["cone"].append((int(qq), float(n_[0]), float(n_[1]), float(n_[2])))
                    added += 1
                if self.PSD:
                    C = z[ic:ic + self.c.nb]
                    for ci, (cl, ia, ib, pq) in enumerate(self.cliques):
                        M = np.diag(C[cl]).astype(complex)
                        M[ia, ib] = z[ipc + pq] + 1j * z[ips + pq]
                        M[ib, ia] = np.conj(M[ia, ib])
                        lam, vec = np.linalg.eigh(M)
                        if lam[0] < -tol * max(1.0, float(np.trace(M).real)):
                            cuts[s].setdefault("psd", []).append((ci, vec[:, 0].copy()))
                            added += 1
            if added == 0:
                break
        return out

    def witness(self, k, W, cuts):
        """Deletion filter over scenarios: an irreducible subset of ``W`` that keeps the proof.

        Scenarios whose rows carry no weight in the last proof are dropped first: the multiplier
        restricted to the other rows is the same proof, since no other row touches their
        variables. The rest are tried in order of increasing weight.
        """
        wt = getattr(self, "last_weight", {})
        full = list(W)
        W = [j for j in W if wt.get((int(k), int(j)), 1.0) > 0]
        W.sort(key=lambda j: wt.get((int(k), int(j)), 1.0))
        self.witness_minimal = True
        try:
            if len(W) < len(full) and not self.relax(k, W, cuts)[0]:
                W = full
        except _Timeout:                          # a proof is never discarded for lack of time
            self.witness_minimal = False
            self.log("witness: budget reached, keeping the proved set")
            return full
        self.log(f"witness: {len(W)} of {len(full)} scenarios carry weight")
        for j in list(W):
            trial = [x for x in W if x != j]
            try:
                if self.relax(k, trial, cuts)[0]:
                    W = trial
            except _Timeout:
                self.witness_minimal = False      # W still carries a proof; it is not irreducible
                self.log("witness: budget reached, keeping the current (proved) set")
                break
        return W

    def secure_witness(self, k, W, order=None, max_iter=40, certify=True):
        """Deletion filter for a secure ``k`` (D.4b): an irreducible ``W' subset W`` that is *sufficient*.

        ``W'`` is sufficient if Algorithm D1 run from ``u = 0`` on ``{k} U {(k, j): j in W'}`` alone
        ends feasible at a control that keeps every scenario of ``k`` within limits. Removing any
        one partner from the result breaks this. Partners are tried in ``order`` (default: as given).
        The final control is proved secure by Theorem D1 over every scenario.
        Returns a dict with ``witness``, ``sufficient`` (``W`` itself was), ``u``, ``worst``, ``trials``
        and ``cert``.
        """
        k = int(k)
        J = self.partners(k)
        scen_all = [(k,)] + [(k, int(j)) for j in J]
        Ys = {s: self.net.Y_of(s) for s in scen_all}
        trials = [0]

        viol = {}

        def test(Wt):
            trials[0] += 1
            viol.clear()
            scen = [(k,)] + [(k, int(j)) for j in Wt]
            status, u, xs, _, _ = self.slp(k, scen, Ys, np.zeros(self.G), max_iter=max_iter)
            if status != "feasible":
                return None
            _, ok, H, _ = self.evaluate(scen_all, Ys, u, xs)
            for s in scen_all[1:]:
                v = np.inf if not ok[s] else float(np.max(H[s]))
                if v > 0:
                    viol[s[1]] = v
            if not all(ok.values()):
                return None
            worst = max(float(np.max(H[s])) for s in scen_all)
            return (u, worst) if worst <= 0 else None

        W = [int(j) for j in (W if order is None else order)]
        n_in = len(W)
        res = test(W)
        out = dict(k=k, n_in=n_in, sufficient=res is not None, added=[])
        # not sufficient: the SLP on W alone took another path; add the partners violated at its
        # control (largest first, at most ADD per round) until W is sufficient
        for _ in range(5):
            if res is not None or not viol:
                break
            new = sorted((j for j in viol if j not in W), key=lambda j: -viol[j])[:self.ADD]
            if not new:
                break
            W += new
            out["added"] += new
            res = test(W)
        if res is None:
            out.update(witness=W, trials=trials[0])
            return out
        for j in list(W):
            trial = [x for x in W if x != j]
            r = test(trial)
            self.log(f"secure witness: drop {j}: {'kept out' if r is not None else 'needed'} ({len(trial)} left)")
            if r is not None:
                W, res = trial, r
        u, worst = res
        out.update(witness=sorted(W), u=u.tolist(), worst=worst, trials=trials[0],
                   redispatch=float(np.abs(u).sum() * self.c.base))
        if certify:
            cert = self.certify(k, u, J)
            out["cert"] = {x: cert[x] for x in ("ok", "n_cert", "n_scen", "max_margin", "max_rad")}
        return out

    # ------------------------------------------------------------------ Algorithm D2
    def first(self, k, rounds=6, max_iter=40, verbose=None):
        """Algorithm D2 on one first contingency; past ``BUDGET`` seconds it ends as undecided."""
        if verbose is not None:
            self.verbose = verbose
        self._t0, self._k = time.time(), int(k)
        t_start = self._t0
        self._phase = "start"
        try:
            try:
                rec = self._first(int(k), rounds, max_iter)
            except _Timeout as e:
                self.log(f"budget of {self.BUDGET:.0f}s reached in {e}")
                rec = getattr(self, "_rec", None) or dict(k=int(k))
                rec.update(status="undecided", reason=f"timeout in {e}", time=time.time() - self._t0)
            if rec["status"] == "undecided" and self.MINIMAX:
                rec = self._minimax_phase(int(k), rec)
                rec["time"] = time.time() - t_start
            return rec
        finally:
            self._t0, self._rec = None, None

    def _minimax_phase(self, k, rec):
        """Step 4 of Algorithm D2: multistart minimax search (D.4c) with its own budget."""
        ev = rec.get("evidence")
        starts = [("evidence", ev["u"])] if ev else []
        budget, self.BUDGET = self.BUDGET, self.MS_BUDGET
        self._t0 = time.time()
        try:
            ms = self.multistart(k, starts=starts, n_random=self.MS_RANDOM)
        finally:
            self.BUDGET = budget
        rec["minimax"] = {x: ms[x] for x in ("runs", "best") if x in ms}
        if ev is not None and ms["best"] < ev["upper"]:
            ev.update(upper=ms["best"], u=ms["u"], by="minimax")
        cert = ms.get("cert")
        if cert is not None and cert["ok"]:
            u = np.asarray(ms["u"])
            rec.update(status="pass0" if not np.any(u) else "pass_rd", u=ms["u"], cert=cert, found_by="minimax",
                       redispatch=float(np.abs(u).sum() * self.c.base), witness=[])
        return rec

    def _first(self, k, rounds, max_iter):
        t0 = time.time()
        J = self.partners(k)
        scen = [(k,)] + [(k, int(j)) for j in J]
        Ys = {s: self.net.Y_of(s) for s in scen}
        rec = self._rec = dict(k=k, n_scen=len(scen))
        u = np.zeros(self.G)
        X0 = None
        W = set()
        cuts = {}
        for rnd in range(rounds):
            self.log(f"round {rnd}: SLP over {len(scen)} scenarios")
            status, u, xs, coll, hist = self.slp(k, scen, Ys, u, X0, max_iter=max_iter)
            self.log(f"round {rnd}: SLP {status} after {len(hist)} iterations")
            rec.setdefault("slp", []).append(dict(status=status, iters=len(hist), worst=hist[-1] if hist else None))
            if status == "feasible":
                self.log("certify (Theorem D1)")
                cert = self.certify(k, u, J)
                rec["cert"] = cert
                self.log(f"certify: ok {cert['ok']}, margin {cert['max_margin']:+.5f}")
                if cert["ok"]:
                    rec.update(status="pass0" if not np.any(u) else "pass_rd", u=u.tolist(),
                               redispatch=float(np.abs(u).sum() * self.c.base),
                               witness=sorted({s[1] for s in coll if len(s) == 2}), time=time.time() - t0)
                    return rec
            # the conflict set: scenarios within ACTIVE of the worst value where the SLP stopped
            # (a witness comes from these; Theorem D4 bounds it by G + 1)
            viol = {s: (np.inf if s not in xs else float(np.max(self.h(xs[s], s)))) for s in scen if len(s) == 2}
            self._evidence(rec, k, u, xs, viol)
            top = hist[-1] if hist else 0.0
            W = self._grow(W, {s: v for s, v in viol.items() if v > top - self.ACTIVE and v > 0})
            proved, bound, tlp, uR, cuts = self.relax(k, sorted(W), cuts)
            rec.setdefault("relax", []).append(dict(W=len(W), proved=bool(proved), bound=float(bound), t=tlp))
            ev = rec.get("evidence")
            if ev is not None and np.isfinite(bound):
                ev["lower"] = max(ev.get("lower", -np.inf), float(bound))
            if proved:
                wit = self.witness(k, sorted(W), cuts)
                rec.update(status="fail", witness=wit, witness_minimal=self.witness_minimal,
                           bound=float(bound), time=time.time() - t0)
                return rec
            if uR is None:
                break
            # add the scenarios that violate at the relaxation's control, restart the SLP there
            xs2, ok2, H2, _ = self.evaluate(scen, Ys, uR, xs)
            viol = {s: (np.inf if not ok2[s] else float(np.max(H2[s]))) for s in scen if len(s) == 2}
            W = self._grow(W, {s: v for s, v in viol.items() if v > 0})
            u, X0 = uR, xs2
        rec.update(status="undecided", W=sorted(W), time=time.time() - t0)
        return rec

    def _evidence(self, rec, k, u, xs, viol):
        """Keep the best control the SLP has found (smallest worst criterion over all scenarios).

        For an undecided contingency this is the evidence of insecurity: ``upper`` is the worst
        criterion at that control (no control found does better), ``lower`` the best relaxation
        bound (Theorem D3; the minimax value lies in ``[lower, upper]``), and ``scen``/``row``
        locate the binding criterion so the AC point can be re-checked independently."""
        worst = dict(viol)
        if (k,) in xs:
            worst[(k,)] = float(np.max(self.h(xs[(k,)], (k,))))
        s_max = max(worst, key=worst.get)
        up_ = worst[s_max]
        ev = rec.get("evidence")
        if ev is None or up_ < ev["upper"]:
            row = int(np.argmax(self.h(xs[s_max], s_max))) if s_max in xs else -1
            rec["evidence"] = dict(upper=float(up_), u=np.asarray(u).tolist(), scen=list(s_max), row=row,
                                   lower=ev["lower"] if ev else -np.inf)

    def _grow(self, W, viol):
        """Add at most ``ADD`` new partners to ``W``, largest violation first (Theorem D4: a
        witness has at most ``G + 1`` scenarios, and in practice one or two)."""
        new = sorted((s for s in viol if s[1] not in W), key=lambda s: -viol[s])[:self.ADD]
        return set(W) | {s[1] for s in new}

    def run(self, ks=None, verbose=True):
        ks = self.E if ks is None else ks
        out = []
        for k in ks:
            r = self.first(int(k))
            out.append(r)
            if verbose:
                print(k, r["status"], f"{r['time']:.1f}s", r.get("redispatch", ""), r.get("witness", ""), flush=True)
        return out
