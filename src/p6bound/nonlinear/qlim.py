"""Generator reactive limits (PV -> PQ switching) for the AC reference.

The screening tests of Parts C and F use the fixed-PV model: every generator bus holds its voltage with
unlimited reactive output. Real N-1-1 voltage studies enforce the limits, and a generator that reaches
one stops holding its voltage. This module gives the reference with limits:

* :func:`bus_qlim`: reactive injection limits per bus, ``Qg_min - Qd <= Q_i <= Qg_max - Qd`` (p.u.,
  summed over the in-service generators at the bus); the slack is unlimited;
* :func:`newton_qlim`: rectangular Newton (:meth:`ACCase.newton`) inside the usual outer loop. A PV bus
  whose ``Q`` leaves its range becomes PQ at the violated limit; a bus held at ``Qmax`` returns to PV when
  its voltage rises above the setpoint (at ``Qmin``: falls below it). The variables do not change, only
  the equation rows (``|V|^2 = Vset^2`` or ``Q = limit``);
* :func:`with_types`: a shallow copy of the case with a given PV set and the PQ-at-limit injections, so
  that :class:`p6bound.nonlinear.polar.Polar` (and every screening test) can be built on the switched model.

A solution of the switched model is a solution of the limited model when every remaining PV bus has
``Q`` inside its range and every switched bus is on the correct side of its setpoint; :func:`consistent`
checks exactly that.
"""
from __future__ import annotations

import copy

import numpy as np

__all__ = ["bus_qlim", "newton_qlim", "with_types", "consistent", "q_inj"]

# MATPOWER column indices
_GEN_BUS, _QMAX, _QMIN, _GEN_STATUS = 0, 3, 4, 7
_QD = 3


def bus_qlim(c):
    """``(qlo, qhi)`` per bus in p.u.: generator limits at the bus minus the reactive load (inf off PV)."""
    nb = c.nb
    on = c.gen[:, _GEN_STATUS] > 0
    gb = c.gen[on, _GEN_BUS].astype(int)
    qmax = np.zeros(nb)
    qmin = np.zeros(nb)
    np.add.at(qmax, gb, c.gen[on, _QMAX])
    np.add.at(qmin, gb, c.gen[on, _QMIN])
    qd = c.bus[:, _QD].real
    qlo = (qmin - qd) / c.base
    qhi = (qmax - qd) / c.base
    lim = np.zeros(nb, bool)
    lim[getattr(c, "pv_all", c.pv)] = True
    qlo = np.where(lim, qlo, -np.inf)
    qhi = np.where(lim, qhi, np.inf)
    return qlo, qhi


def q_inj(c, Y, V):
    """Reactive injection ``Im(V conj(Y V))`` per bus (p.u.)."""
    return (V * np.conj(Y @ V)).imag


def with_types(c, pv, qspec=None):
    """Shallow copy of ``c`` whose PV buses are ``pv``; the others become PQ at ``qspec`` (default ``c.Qspec``).

    Buses of ``c.pv`` left out of ``pv`` keep ``Vset`` (unused) and take ``qspec`` as their injection.
    """
    d = copy.copy(c)
    pv = np.sort(np.asarray(pv, int))
    d.pv = pv
    d.pq = np.array(sorted(set(range(c.nb)) - set(pv.tolist()) - {c.ref}), int)
    d.Qspec = c.Qspec.copy() if qspec is None else np.asarray(qspec, float).copy()
    if hasattr(d, "_pqs"):
        del d._pqs
    return d


def consistent(c0, pv, Y, V, qlo, qhi, tol=1e-6):
    """True when ``V`` (a solution of the switched model with PV set ``pv``) solves the limited model."""
    Q = q_inj(c0, Y, V)
    vm = np.abs(V)
    pv = np.asarray(pv, int)
    sw = np.setdiff1d(getattr(c0, "pv_all", c0.pv), pv)
    ok = np.all((Q[pv] >= qlo[pv] - tol) & (Q[pv] <= qhi[pv] + tol))
    at_hi = sw[np.abs(Q[sw] - qhi[sw]) <= np.abs(Q[sw] - qlo[sw])]      # held at the nearer limit
    at_lo = np.setdiff1d(sw, at_hi)
    ok &= np.all(vm[at_hi] <= c0.Vset[at_hi] + tol) and np.all(vm[at_lo] >= c0.Vset[at_lo] - tol)
    return bool(ok)


def newton_qlim(c, Y, x0, qlo=None, qhi=None, tol=1e-9, maxit=30, maxouter=30, pv0=None):
    """Solve with reactive limits. Returns ``(x, converged, pv, qspec, switched)``.

    ``pv0``: starting PV set (default ``c.pv``). The generator buses are ``c.pv_all`` for a case built with
    ``qlim=True`` (its base already switched), else ``c.pv``. ``switched``: number of type changes made.
    """
    gen = np.asarray(getattr(c, "pv_all", c.pv), int)
    if qlo is None:
        qlo, qhi = bus_qlim(c)
    pv = np.array(c.pv if pv0 is None else pv0, int)
    qspec = c.Qspec.copy()
    held = {}                                      # bus -> "hi" | "lo"
    for b in np.setdiff1d(gen, pv):
        held[int(b)] = "hi" if abs(c.Qspec[b] - qhi[b]) <= abs(c.Qspec[b] - qlo[b]) else "lo"
    x = x0.copy()
    nsw = 0
    for _ in range(maxouter):
        d = with_types(c, pv, qspec)
        x, conv, _ = d.newton(Y, x, tol=tol, maxit=maxit)
        if not conv:
            return x, False, pv, qspec, nsw
        V = d.V_of(x)
        Q = q_inj(c, Y, V)
        vm = np.abs(V)
        change = False
        # PV -> PQ: the worst violation first keeps the loop from oscillating
        over = [(Q[b] - qhi[b], int(b), "hi") for b in pv if Q[b] > qhi[b] + 1e-9]
        over += [(qlo[b] - Q[b], int(b), "lo") for b in pv if Q[b] < qlo[b] - 1e-9]
        # PQ -> PV: a held bus whose voltage crossed back over its setpoint
        back = [b for b, side in held.items()
                if (side == "hi" and vm[b] > c.Vset[b] + 1e-9) or (side == "lo" and vm[b] < c.Vset[b] - 1e-9)]
        for b in back:
            del held[b]
            pv = np.union1d(pv, [b])
            qspec[b] = c.Qspec[b]
            change = True
            nsw += 1
        for _, b, side in sorted(over, reverse=True):
            held[b] = side
            pv = np.setdiff1d(pv, [b])
            qspec[b] = qhi[b] if side == "hi" else qlo[b]
            change = True
            nsw += 1
        if not change:
            return x, True, pv, qspec, nsw
    return x, False, pv, qspec, nsw


class QCheck:
    """Reactive-limit consistency of a screened-out pair (Proposition G1).

    For a pair screened out by :meth:`APriori.pair_direct` (``full=True``) on a case built with ``qlim=True``,
    the fixed-type solution in the pair's enclosure box is a solution of the limited model when

    * every PV bus ``i`` keeps ``qlo_i <= Q_i <= qhi_i``, with
      ``Q_i in Q_i(0) - sum_o Q_o,i(0) + h^p_i . yhat +- (|h^p_i| . (iota + r) + R_i)``: ``h_i`` the gradient of
      the branch flows at ``i`` in edge coordinates (``h^p`` without the pair's branches), ``yhat +- iota`` the
      enclosure of ``y^L_p``, ``r`` the remainder bound on every edge coordinate, and ``R_i`` the second-order
      term of the live branches at ``i`` from the interval Hessians on the pair box ``B`` at ``|y| <= t``;
    * every bus held at ``qhi`` keeps ``v <= Vset`` (at ``qlo``: ``v >= Vset``), from the same enclosure.

    Then no generator changes type, so the screening test's bounds hold for the limited model too. Pairs that
    fail are not claimed either way (they go to evaluation).
    """

    def __init__(self, ap):
        from .rounding import up
        self.up = up
        p = ap.p
        c = p.c
        self.ap, self.p, self.c = ap, p, c
        nl, nb = c.nl, c.nb
        self.qlo, self.qhi = (c.qlo, c.qhi) if getattr(c, "qlim", False) else bus_qlim(c)
        self.pvb = np.asarray(c.pv, int)                           # buses that hold their voltage
        self.held = dict(getattr(c, "held", {}))
        Y, Yf, Yt = c.ybus(())
        V = c.V0
        self.Q0 = q_inj(c, Y, V)
        If, It = Yf @ V, Yt @ V
        self.Qf = (V[c.f] * np.conj(If)).imag                        # branch reactive flows at both sides
        self.Qt = (V[c.t] * np.conj(It)).imag
        vm, va = np.abs(V), np.angle(V)
        Yf, Yt = Yf.tocsr(), Yt.tocsr()
        b = np.arange(nl)
        yff, yft = np.asarray(Yf[b, c.f]).ravel(), np.asarray(Yf[b, c.t]).ravel()
        ytt, ytf = np.asarray(Yt[b, c.t]).ravel(), np.asarray(Yt[b, c.f]).ravel()
        th = va[c.f] - va[c.t]
        vf, vt = vm[c.f], vm[c.t]
        # Q_f = -B_ff vf^2 + vf vt (G_ft sin th - B_ft cos th); Q_t the same with f <-> t and -th
        self.hf_th = vf * vt * (yft.real * np.cos(th) + yft.imag * np.sin(th))
        self.hf_vo = vf * (yft.real * np.sin(th) - yft.imag * np.cos(th))
        self.ht_th = -vt * vf * (ytf.real * np.cos(-th) + ytf.imag * np.sin(-th))
        self.ht_vo = vt * (ytf.real * np.sin(-th) - ytf.imag * np.cos(-th))
        # own-voltage partials (needed only where the own end is PQ: held buses never appear as own here,
        # since only PV buses are checked for Q)
        import scipy.sparse as sp
        ef, et = p.ef, p.et
        rows, cols, vals = [], [], []
        pos = -np.ones(nb, int)
        pos[self.pvb] = np.arange(len(self.pvb))
        self.pos = pos
        for side_bus, oth_e, hth, hvo in ((c.f, et, self.hf_th, self.hf_vo), (c.t, ef, self.ht_th, self.ht_vo)):
            m = pos[side_bus] >= 0
            rows += [pos[side_bus[m]]]
            cols += [b[m]]
            vals += [hth[m]]
            m2 = m & (oth_e >= 0)
            rows += [pos[side_bus[m2]]]
            cols += [oth_e[m2]]
            vals += [hvo[m2]]
        rows, cols, vals = map(np.concatenate, (rows, cols, vals))
        self.H = sp.csr_matrix((vals, (rows, cols)), shape=(len(self.pvb), ap.nc))
        self.Habs = abs(self.H)

    def _rq(self, T, B):
        """Second-order bound ``R_i`` per PV bus (rows of ``T``, ``B``), all branches at ``i`` (live or not)."""
        p, c, nl = self.p, self.c, self.c.nl
        out = np.zeros((len(T), len(self.pvb)))
        for r in range(len(T)):
            t, bx = T[r], B[r]
            tb = np.minimum(bx[:nl], 1e3)
            uf = np.where(p.ef >= 0, bx[np.maximum(p.ef, 0)], 0.0)
            ut = np.where(p.et >= 0, bx[np.maximum(p.et, 0)], 0.0)
            hs = p.branch_hessian_terminal(tb, uf, ut)
            st = t[:nl]
            sf = np.where(p.ef >= 0, t[np.maximum(p.ef, 0)], 0.0)
            s_t = np.where(p.et >= 0, t[np.maximum(p.et, 0)], 0.0)
            for side, bus, so in ((hs[0]["Q"], c.f, s_t), (hs[1]["Q"], c.t, sf)):
                # own voltage fixed at a PV bus: only (theta, other v) terms
                val = 0.5 * side["tt"] * st ** 2 + side["to"] * st * so
                m = self.pos[bus] >= 0
                np.add.at(out[r], self.pos[bus[m]], val[m])
        return self.up(out, 16)

    def _dir_tables(self):
        """Signed tables for :meth:`directional`: ``H E Z0`` and, per element, ``H E X_o D^R_o``, with the excess
        of the rigorous absolute tables over the computed ones (``G0 - |E Z0|``, ``F_o - |E X_o D^R_o|``)."""
        if hasattr(self, "_HM0"):
            return
        ap, p = self.ap, self.p
        ap._direct_tables()
        M0 = np.asarray(p.Esp @ p.Jinv)
        self._M0 = M0
        self._HM0 = np.asarray(self.H @ M0)
        self._exc0 = np.asarray(self.Habs @ np.maximum(ap.G0 - np.abs(M0), 0.0))
        R = p.DR.shape[1]
        nel = len(ap.el)
        self._FS = np.zeros((nel, ap.nc, R))
        self._HF = np.zeros((nel, len(self.pvb), R))
        self._excF = np.zeros((nel, len(self.pvb), R))
        for q, o in enumerate(ap.el):
            FS = np.asarray(p.Esp @ (p.AU[o] @ p.DR[o]))
            act = (np.arange(R) < p.rank[o]).astype(float)[None]
            self._FS[q] = FS * act
            self._HF[q] = np.asarray(self.H @ self._FS[q])
            self._excF[q] = np.asarray(self.Habs @ np.maximum(ap.F_el[q] - np.abs(self._FS[q]), 0.0))

    def _hsub(self, o):
        """Entries of ``H`` that belong to branch ``o`` (rows of its PV ends): ``(rows, edge cols, values)``."""
        c, p = self.c, self.p
        rows, cols, vals = [], [], []
        for bus, hth, hvo, oe in ((c.f[o], self.hf_th[o], self.hf_vo[o], p.et[o]),
                                  (c.t[o], self.ht_th[o], self.ht_vo[o], p.ef[o])):
            g = self.pos[bus]
            if g < 0:
                continue
            rows.append(g); cols.append(o); vals.append(hth)
            if oe >= 0:
                rows.append(g); cols.append(int(oe)); vals.append(hvo)
        return rows, cols, vals

    def directional(self, K, J, T, B):
        """F.15: ``|h^p_i (y - y^L_p)| <= |h^p_i E J_p^-1| Rhat_B(t)`` per PV bus, with the pair's branches taken
        out of ``h`` exactly, and ``|h^p E J_p^-1| <= |h^p E Z0| + exc0 + (|h^p E X D^R| + excF) |N^-1| W``
        (Woodbury in the normalized coordinates of Proposition F7). The absolute bound ``|h| G Rhat`` sums the
        branch flows at a bus in absolute value; this one keeps their cancellation. Rows of ``T``, ``B`` from
        :meth:`APriori.pair_direct` (``full=True``); ``inf`` where ``T`` is not finite."""
        up, ap, p = self.up, self.ap, self.p
        self._dir_tables()
        n = len(K)
        out = np.full((n, len(self.pvb)), np.inf)
        fin = np.flatnonzero(np.isfinite(T).all(1))                     # B is inf on free coordinates
        if not len(fin):
            return out
        K, J = np.asarray(K), np.asarray(J)
        Nb, good = ap._ninv(K[fin], J[fin])
        for q, i in enumerate(fin):
            if not good[q]:
                continue
            k, j = int(K[i]), int(J[i])
            pk, pj = ap.pos[k], ap.pos[j]
            coef = ap.term_coef(B[i])
            rh = up(ap.rhat(T[i][None], np.array([[k, j]]), coef[None])[0], 2)
            HM = self._HM0.copy()
            HFk, HFj = self._HF[pk].copy(), self._HF[pj].copy()
            for o in (k, j):                                         # h^p: without the pair's branches
                rr_, cc_, vv_ = self._hsub(o)
                for g, e, v in zip(rr_, cc_, vv_):
                    HM[g] -= v * self._M0[e]
                    HFk[g] -= v * self._FS[pk][e]
                    HFj[g] -= v * self._FS[pj][e]
            base = up((np.abs(HM) + self._exc0) @ rh, p.nvar)
            W = np.concatenate([ap.W_el[pk], ap.W_el[pj]], 0)
            w = up(Nb[q] @ up(W @ rh, p.nvar), 8)
            Fd = np.concatenate([np.abs(HFk) + self._excF[pk], np.abs(HFj) + self._excF[pj]], 1)
            out[i] = up(base + up(Fd @ w, 8), 4)
        return out

    def check(self, K, J, T, B, R, YH, IO, margin=0.0, directional=False):
        """``ok`` per pair (rows from :meth:`APriori.pair_direct` with ``full=True``) and the Q enclosure. With
        ``directional`` the remainder term is the smaller of ``|h| r`` and :meth:`directional`."""
        up = self.up
        c, p = self.c, self.p
        n = len(K)
        fin = np.isfinite(T).all(1) & np.isfinite(R).all(1)
        ok = fin.copy()
        lo = np.full((n, len(self.pvb)), -np.inf)
        hi = np.full((n, len(self.pvb)), np.inf)
        idx = np.flatnonzero(fin)
        if not len(idx):
            return ok, lo, hi
        yh, io, r = YH[idx], IO[idx], R[idx]
        cen = self.Q0[self.pvb][None] + np.asarray((self.H @ yh.T).T)
        rem = np.asarray((self.Habs @ r.T).T)
        if directional:
            rem = np.minimum(rem, self.directional(np.asarray(K)[idx], np.asarray(J)[idx], T[idx], B[idx]))
        rad = np.asarray((self.Habs @ io.T).T) + rem + self._rq(T[idx], B[idx])
        # the pair's branches: remove their base flow and linear term at their PV ends
        for q, i in enumerate(idx):
            for o in (int(K[i]), int(J[i])):
                for bus, Qb, hth, hvo, oe in ((c.f[o], self.Qf[o], self.hf_th[o], self.hf_vo[o], p.et[o]),
                                              (c.t[o], self.Qt[o], self.ht_th[o], self.ht_vo[o], p.ef[o])):
                    g = self.pos[bus]
                    if g < 0:
                        continue
                    lin = hth * yh[q, o] + (hvo * yh[q, oe] if oe >= 0 else 0.0)
                    cen[q, g] -= Qb + lin
        rad = up(rad + 1e-12 * (np.abs(cen) + 1), 4)
        lo[idx], hi[idx] = cen - rad, cen + rad
        ok[idx] = np.all((lo[idx] >= self.qlo[self.pvb] + margin) & (hi[idx] <= self.qhi[self.pvb] - margin), 1)
        # held buses: on the right side of the setpoint
        for bsw, side in self.held.items():
            e = p.col_v[bsw] - p.nth + c.nl if p.col_v[bsw] >= 0 else -1
            if e < 0:
                continue
            v = p.vm[bsw] + yh[:, e]
            vr = up(io[:, e] + r[:, e], 2)
            good = (v + vr <= c.Vset[bsw]) if side == "hi" else (v - vr >= c.Vset[bsw])
            ok[idx] &= good
        return ok, lo, hi


# ---------------------------------------------------------------------- evaluation with limits (Part F)
def base_enclosure(p, iters=300):
    """Theorem C3 at a polar model's own base (no outage, no perturbation): the radius ``rho`` (edge
    coordinates) of the AC solution around the base point, from the base residual and the inverse defect.
    ``None`` when the fixed point fails."""
    from .rounding import inverse_radius, up
    Z = p.Jinv
    nl = p.c.nl
    live = np.ones(nl, bool)
    live[getattr(p, "_out", [])] = False
    rr = float(inverse_radius(p.eps0))
    aZ = np.abs(Z)
    zhat = aZ.max(0)
    ed = aZ @ p.r0 + rr * (zhat @ p.r0)
    dy = up(p.Eapply(np.abs(ed), True)[0], p.nvar)
    G = up(np.abs(np.asarray(p.Esp @ Z)), 2)

    def GR(v):
        return up(G @ v + rr * (zhat @ v) * p.Erow, p.nvar)

    rho = dy.copy()
    conv = False
    for _ in range(iters):
        Rb, _ = p._rbar(rho[None], live[None])
        new = dy + GR(Rb[0])
        conv = bool(np.all(np.abs(new - rho) <= 1e-13 + 1e-9 * new))
        rho = np.where(np.isfinite(new), np.minimum(new, 1e3), 1e3)
        if conv or rho.max() >= 1e3:
            break
    Rb, Nfun = p._rbar(rho[None], live[None])
    w = np.ones_like(rho)
    for _ in range(40):
        Mw = GR(Nfun(w[None])[0])
        w = Mw / max(Mw.max(), 1e-300) + 1e-3
    rho2 = rho + max(1e-14, 0.5 * rho.max()) * w
    Rb, Nfun = p._rbar(rho2[None], live[None])
    spec = float(np.max(GR(Nfun(w[None])[0]) / w))
    ok = conv and bool(np.all(dy + GR(Rb[0]) <= rho2)) and spec < 1 and p.eps0 < 1 and rho2.max() < 1e3
    return rho2 if ok else None


def bus_q_interval(p, rho):
    """Reactive injection interval per bus over the enclosure ``|y - y_b| <= rho`` of a polar model's base.

    Each branch-end power is expanded at the base: ``|S - S_b| <= |grad S| rho + 1/2 sum |d2 S| rho^2`` in
    terminal coordinates; the bus shunt term is ``v^2 conj(ysh)``, constant at a PV bus (its magnitude is fixed).
    Returns ``(Q, radius)`` per bus (the radius is valid at PV buses, where only angles and neighbours move).
    """
    from .rounding import gamma, up
    c = p.c
    nb, nl = c.nb, c.nl
    V = p.V
    vm, va = np.abs(V), np.angle(V)
    Q = (V * np.conj(p.Y @ V)).imag
    rad = np.zeros(nb)
    for a, own, oth, sg, eo, ex in ((0, c.f, c.t, 1.0, p.ef, p.et), (1, c.t, c.f, -1.0, p.et, p.ef)):
        yo, yx = p.st[:, a, a], p.st[:, a, 1 - a]
        e0, e1 = np.maximum(eo, 0), np.maximum(ex, 0)
        ro = np.where(eo >= 0, rho[e0], 0.0)
        rx = np.where(ex >= 0, rho[e1], 0.0)
        rt = rho[:nl]
        A, B = np.abs(yx), np.abs(yo)
        VO, VX = vm[own] + ro, vm[oth] + rx
        g_th = vm[own] * vm[oth] * A
        g_vo = 2 * vm[own] * B + vm[oth] * A
        g_vx = vm[own] * A
        lin = g_th * rt + g_vo * ro + g_vx * rx
        r2 = 0.5 * (VO * VX * A * rt ** 2 + 2 * VX * A * rt * ro + 2 * VO * A * rt * rx + 2 * B * ro ** 2
                    + 2 * A * ro * rx)
        np.add.at(rad, own, lin + r2 + gamma(16) * (VO ** 2 * B + VO * VX * A))
    return Q, up(rad + gamma(8) * np.abs(Q), 8)


def evaluate_limited(c, O, x0, qlo=None, qhi=None, tol=1e-11):
    """Evaluation of outage ``O`` under reactive limits (Part F with limits).

    Newton with switching (:func:`newton_qlim`) from ``x0``; a polar model of the switched network at the
    solution; Theorem C3 at its base (:func:`base_enclosure`); and the consistency check of the limited model
    over the enclosure: every remaining PV bus's ``Q`` interval inside its range, every held bus's voltage on
    the right side of its setpoint. Returns a dict with ``ok``, ``vm`` and ``rad`` (per bus, PQ buses of the
    switched model; 0 at PV buses), ``switched`` (type changes) and ``pv``.
    """
    from .polar import Polar
    if qlo is None:
        qlo, qhi = (c.qlo, c.qhi) if getattr(c, "qlim", False) else bus_qlim(c)
    Y = c.ybus(tuple(O))[0]
    x, conv, pv, qspec, nsw = newton_qlim(c, Y, x0, qlo, qhi, tol=tol)
    res = dict(ok=False, switched=nsw, pv=pv, x=x)
    if not conv:
        res["why"] = "no_solution"
        return res
    d = with_types(c, pv, qspec)
    d.branch = c.branch.copy()
    d.branch[list(O), 10] = 0
    V = d.V_of(x)
    S = V * np.conj(d.ybus(())[0] @ V)
    d.V0 = V
    d.Pspec = S.real
    d.Qspec = np.where(np.isin(np.arange(c.nb), d.pq), qspec, S.imag)
    try:
        p = Polar(c=d, rigorous=True)
    except Exception as exc:                                     # singular Jacobian at the solution
        res["why"] = f"polar: {exc!r}"
        return res
    p._out = list(O)
    rho = base_enclosure(p)
    if rho is None:
        res["why"] = "no_enclosure"
        return res
    Qc, Qr = bus_q_interval(p, rho)
    gen = np.asarray(getattr(c, "pv_all", c.pv), int)
    good = bool(np.all((Qc[pv] - Qr[pv] >= qlo[pv] - 1e-12) & (Qc[pv] + Qr[pv] <= qhi[pv] + 1e-12)))
    held = np.setdiff1d(gen, pv)
    vm = np.abs(V)
    rad = np.zeros(c.nb)
    ev = c.nl + p.col_v[d.pq] - p.nth
    rad[d.pq] = rho[ev]
    for b in held:
        at_hi = abs(qspec[b] - qhi[b]) <= abs(qspec[b] - qlo[b])
        good &= bool(vm[b] + rad[b] <= c.Vset[b]) if at_hi else bool(vm[b] - rad[b] >= c.Vset[b])
    res.update(ok=good, vm=vm, rad=rad, why=None if good else "inconsistent")
    return res


# ---------------------------------------------------------------------- switched-base screening (F.15)
def switched_case(c, W):
    """The limited case ``c`` (built with ``qlim=True``) with the generator buses ``W`` (bus -> ``"hi"`` or
    ``"lo"``) also held at that limit, re-solved for the intact network with fixed types. Returns the case, or
    ``None`` when the intact switched network has no solution. Its ``held`` records ``W`` with the base's held
    buses, so :class:`QCheck` on a model of it checks the consistency of the whole switch set."""
    W = {int(b): s for b, s in W.items()}
    pv = np.array([b for b in c.pv if int(b) not in W], int)
    qspec = c.Qspec.copy()
    for b, s in W.items():
        qspec[b] = c.qhi[b] if s == "hi" else c.qlo[b]
    d = with_types(c, pv, qspec)
    d.branch = c.branch.copy()
    Y = d.ybus(())[0]
    x, conv, _ = d.newton(Y, d.x_of(c.V0), tol=1e-11)
    if not conv:
        return None
    V = d.V_of(x)
    S = V * np.conj(Y @ V)
    d.V0 = V
    d.Pspec = S.real
    d.Qspec = np.where(np.isin(np.arange(c.nb), d.pq), qspec, S.imag)
    d.held = dict(getattr(c, "held", {}))
    d.held.update(W)
    return d


def predicted_switch(qc, lo, hi):
    """Predicted switch set per pair from the fixed-type Q interval ``[lo, hi]`` of :meth:`QCheck.check`: the PV
    buses whose interval midpoint lies beyond a limit. It is only a guess; the switched model's own check
    decides."""
    mid = 0.5 * (lo + hi)
    pvb = qc.pvb
    out = []
    for m in mid:
        W = {int(b): "hi" for b in pvb[m > qc.qhi[pvb]]}
        W.update({int(b): "lo" for b in pvb[m < qc.qlo[pvb]]})
        out.append(tuple(sorted(W.items())))
    return out


def screen_switched(c, prm, K, J, cand, W, min_group=50, log=None):
    """F.15: voltage enclosures, without Newton, for pairs whose generators switch.

    ``cand``: indices of pairs to try (they failed the fixed-type Q check); ``W``: a predicted switch set per
    pair (:func:`predicted_switch`). Pairs are grouped by switch set. For each set with at least ``min_group``
    pairs: :func:`switched_case`, a polar model of it, the direct pair test (Proposition F7) on the group, and
    :class:`QCheck` on that model, which checks every remaining PV bus's ``Q`` range and every held bus's side
    of its setpoint, ``W`` included. A pair that passes has a fixed-type solution of the switched model that is a
    solution of the limited model, enclosed by the direct test's box; its PQ voltage intervals are returned.
    This is the standard of :func:`evaluate_limited` (existence, uniqueness only within the switched model).

    Returns ``(vlo, vhi, info)``: ``vlo``, ``vhi`` are dicts pair index -> per-bus voltage interval (``nb``),
    ``info`` per group.
    """
    import collections

    from .apriori import APriori
    from .polar import Polar
    from .rounding import UNIT, up
    groups = collections.defaultdict(list)
    for i in cand:
        if W[i]:
            groups[W[i]].append(i)
    vlo, vhi, info = {}, {}, []
    for Wk, idx in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(idx) < min_group:
            break
        t0 = __import__("time").time()
        d = switched_case(c, dict(Wk))
        rec = dict(W=[list(x) for x in Wk], pairs=len(idx), ok=0)
        if d is None:
            rec["why"] = "no_base"
            info.append(rec)
            continue
        try:
            p = Polar(c=d, rigorous=True)
            a = APriori(p, **prm)
        except Exception as exc:                                     # singular model at the switched base
            rec["why"] = f"model: {exc!r}"
            info.append(rec)
            continue
        idx = np.asarray(idx, int)
        k, j = np.asarray(K)[idx], np.asarray(J)[idx]
        okd, bd, T, B, R, YH, IO = a.pair_direct(k, j, a.coupling(k, j), full=True)
        qok = QCheck(a).check(k, j, T, B, R, YH, IO, directional=True)[0] & okd
        vm = np.abs(d.V0)
        ev = c.nl + p.col_v[d.pq] - p.nth
        for q in np.flatnonzero(qok):
            rad = up(IO[q, ev] + R[q, ev], 2)
            v = vm[d.pq] + YH[q, ev]
            lo_, hi_ = vm.copy(), vm.copy()                          # PV buses of the switched model: Vset
            lo_[d.pq] = v - rad - 4 * UNIT * np.abs(v)
            hi_[d.pq] = v + rad + 4 * UNIT * np.abs(v)
            vlo[int(idx[q])], vhi[int(idx[q])] = lo_, hi_
        rec.update(ok=int(qok.sum()), direct=int(okd.sum()), seconds=round(__import__("time").time() - t0, 1))
        info.append(rec)
        if log:
            log(rec)
    return vlo, vhi, info
