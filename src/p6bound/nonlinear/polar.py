"""AC equations in polar edge coordinates, and the edge-space remainder enclosure (plan C.6, C.8).

Why edge coordinates
--------------------
In rectangular coordinates the remainder of a pair is bus-local, but the box it lives in
is not small: a distant outage rotates whole areas relative to the slack, the rectangular
deviation of every bus in the area is about ``|V| phi``, and constant-power load currents
rotate with it (remainder about ``|I| phi^2`` per bus). A uniform a priori bound in that
form is vacuous (plan Sec. 4.3).

In polar form the power at the terminals of branch ``b`` depends only on
``(theta_f - theta_t, v_f, v_t)``:

    S_f = v_f^2 conj(a) + v_f v_t conj(b) e^{j theta},   S_t = v_t^2 conj(d) + v_t v_f conj(c) e^{-j theta}

with ``[[a, b], [c, d]]`` the branch's admittance stamp. So the mismatch is
``f(x) = sum_b C_b h_b(E_b x) + shunts(v) - S`` and the Taylor remainder of a pair depends
on ``delta`` only through the edge coordinates ``y = (dtheta_b, dv_i)``. A rigid rotation of
an area has ``dtheta_b = 0`` inside it and costs nothing.

Theorem C3 (edge-space enclosure)
---------------------------------
With ``J_p = J - sum_o C_o h_o' E_o`` (rank <= 3 per branch, Woodbury) and
``q_p = sum_o C_o h_o(E_o x_b)``, the AC pair solution satisfies
``y = y^L + E J_p^-1 R(y)``, ``y^L = E J_p^-1 q_p``, ``R = -sum_{b not in O} C_b r_b - r_sh``.
On the box ``|y - 0| <= t`` each ``r_b`` is bounded by its exact interval Hessian, so
``rho >= |E J_p^-1| Rbar(|y^L| + rho)`` plus spectral radius of ``|E J_p^-1| N(t)`` below
one encloses a unique AC solution in the box (Banach in a weighted max-norm on the range
of ``E``). Voltage magnitudes are coordinates, so ``|v_m^AC - v_m - dv^L_m| <= rho_vm``
with no curvature term.

Model data and rounding (plan C.8)
----------------------------------
The model is defined by doubles: the branch stamps (from pandapower's ``Yf``, ``Yt``), the
bus shunts ``ysh`` (what is left of ``diag(Y)``), the specified ``S`` and the base point
``x_b``. ``rigorous=True`` (the default) bounds every floating-point step against this
model: the base residual ``f(x_b)``, the rounding in ``J``, ``q_o`` and the rank-3 branch
terms, and the defect of every computed inverse (:mod:`p6bound.nonlinear.rounding`, Lemmas R1, R2).
``rigorous=False`` is the earlier float-only enclosure, kept to measure what rounding costs.

Magnitude differences (plan C.6')
---------------------------------
The edge coordinates also carry ``d_b = v_f - v_t`` per branch. Each branch term has two
valid majorants, in ``(theta_b, v_f, v_t)`` and in ``(theta_b, v_own, d_b)``; C3 uses the
smaller one per branch (``forms``), which is again a monotone majorant with a valid Lipschitz
bound. The reactive losses ``|b| (v_f - v_t)^2`` are what the difference form captures.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from .ac import ACCase
from .cim import two_sided
from .rounding import UNIT, DenseDefect, WoodburyDefect, gamma, inverse_radius, model_stamps, up

__all__ = ["Polar"]


def _max_abs_trig(phi, t):
    """Max of ``|cos|`` and ``|sin|`` over ``[phi - t, phi + t]`` (elementwise, rounded up)."""
    lo, hi = phi - t, phi + t
    has_c = np.floor(hi / np.pi) >= np.ceil(lo / np.pi)                     # k pi inside
    has_s = np.floor(hi / np.pi - 0.5) >= np.ceil(lo / np.pi - 0.5)         # pi/2 + k pi inside
    C = np.where(has_c, 1.0, np.minimum(1.0, np.maximum(np.abs(np.cos(lo)), np.abs(np.cos(hi))) + 8 * UNIT))
    S = np.where(has_s, 1.0, np.minimum(1.0, np.maximum(np.abs(np.sin(lo)), np.abs(np.sin(hi))) + 8 * UNIT))
    return C, S


def _dS(Y, V):
    """MATPOWER ``dS/dVa``, ``dS/dVm`` (sparse) and their absolute-value majorants."""
    Y = sp.csr_matrix(Y)
    I = Y @ V
    vm = np.abs(V)
    dV, dVn, dI = sp.diags(V), sp.diags(V / vm), sp.diags(I)
    dVa = 1j * dV @ np.conj(dI - Y @ dV)
    dVm = dV @ np.conj(Y @ dVn) + np.conj(dI) @ dVn
    A = abs(Y)
    aI = A @ vm
    aVa = sp.diags(vm) @ (sp.diags(aI) + A @ sp.diags(vm))
    aVm = sp.diags(vm) @ A + sp.diags(aI)
    return dVa.tocsr(), dVm.tocsr(), aVa.tocsr(), aVm.tocsr()


class Polar:
    """Polar power-mismatch formulation of an :class:`p6bound.nonlinear.ac.ACCase`, in edge coordinates."""

    def __init__(self, lam=1.0, name="case118", c=None, rigorous=True, forms=("terminal", "diff"), elements=None):
        c = ACCase(lam, name=name) if c is None else c
        self.c = c
        self.rigorous = rigorous
        self.forms = tuple(forms)                     # branch majorants used by C3 (C.6 / C.6')
        nb, ref = c.nb, c.ref
        Y, Yf, Yt = c.ybus(())
        self.Y = Y.tocsr()
        self.V = c.V0
        self.th = np.angle(self.V)
        self.vm = np.abs(self.V)
        self.S = c.Pspec + 1j * c.Qspec
        self.nsb = np.array([i for i in range(nb) if i != ref])
        self.pq = np.array(c.pq)
        nth, npq = len(self.nsb), len(self.pq)
        self.nth, self.npq = nth, npq
        self.nvar = nth + npq
        self.col_th = -np.ones(nb, int)
        self.col_th[self.nsb] = np.arange(nth)
        self.col_v = -np.ones(nb, int)
        self.col_v[self.pq] = nth + np.arange(npq)
        self.row_p, self.row_q = self.col_th, self.col_v              # P rows at non-slack, Q at PQ
        self.f, self.t = c.f, c.t
        self._stamps(Yf.tocsr(), Yt.tocsr())
        self.J = self.jac()
        self.Jinv = np.linalg.inv(self.J)
        self._base_rounding()
        self._branch_terms()
        nl = c.nl
        # H.10 elements: one per branch by default; ``elements`` (a list of branch sets) makes each element a zone
        # (breaker-to-breaker section) whose outage removes all its branches and the buses it isolates
        self.el_br = np.arange(nl)[:, None]
        self.el_dead = [()] * nl
        self.ne, self.R, self.Lmax = nl, 4, 4
        if elements is not None:
            self._zone_terms(elements)
        self._edges()

    # ------------------------------------------------------------------ equations
    def full(self, x):
        th, vm = self.th.copy(), self.vm.copy()
        th[self.nsb] = x[:self.nth]
        vm[self.pq] = x[self.nth:]
        return th, vm

    def xb(self):
        return np.r_[self.th[self.nsb], self.vm[self.pq]]

    def mismatch(self, x, Y=None):
        Y = self.Y if Y is None else Y
        th, vm = self.full(x)
        V = vm * np.exp(1j * th)
        dS = V * np.conj(Y @ V) - self.S
        return np.r_[dS.real[self.nsb], dS.imag[self.pq]]

    def _blocks(self, dVa, dVm, part=None):
        rows_p, rows_q, cth, cv = self.nsb, self.pq, self.nsb, self.pq
        if part is None:
            re, im = (lambda M: M.real), (lambda M: M.imag)
        else:
            re = im = (lambda M: M)
        return sp.bmat([[re(dVa[rows_p][:, cth]), re(dVm[rows_p][:, cv])],
                        [im(dVa[rows_q][:, cth]), im(dVm[rows_q][:, cv])]]).tocsr()

    def jac(self, x=None, Y=None, sparse=False):
        Y = self.Y if Y is None else Y
        th, vm = self.full(self.xb() if x is None else x)
        dVa, dVm, _, _ = _dS(Y, vm * np.exp(1j * th))
        J = self._blocks(dVa, dVm)
        return J if sparse else J.toarray()

    def newton(self, x0, Y, tol=1e-10, maxit=30):
        """Sparse Newton. Returns ``x`` and convergence."""
        x, _, conv = self.newton_step(x0, Y, tol, maxit)
        return x, conv

    def newton_step(self, x0, Y, tol=1e-12, maxit=30):
        """Sparse Newton; also returns the size of the last step (an error estimate)."""
        x = x0.copy()
        Y = sp.csr_matrix(Y)
        last = np.inf
        for _ in range(maxit):
            F = self.mismatch(x, Y)
            if np.abs(F).max() < tol:
                dx = spl.spsolve(self.jac(x, Y, sparse=True).tocsc(), F)
                return x, float(np.abs(dx).max()), True
            try:
                dx = spl.spsolve(self.jac(x, Y, sparse=True).tocsc(), F)
            except RuntimeError:
                return x, last, False
            if not np.all(np.isfinite(dx)):
                return x, last, False
            x = x - dx
            last = float(np.abs(dx).max())
            if last > 10:
                return x, last, False
        return x, last, bool(np.abs(self.mismatch(x, Y)).max() < tol)

    # ------------------------------------------------------------------ model data
    def _stamps(self, Yf, Yt):
        """2x2 admittance stamp of every branch (model data), and the bus shunts left over."""
        self.st, self.ysh, self.dY, self.deg = model_stamps(self.Y, Yf, Yt, self.f, self.t)

    def _base_rounding(self):
        """Bounds on ``|J - J_model|``, the base residual ``|f_model(x_b)|``, and the base defect."""
        V = self.vm * np.exp(1j * self.th)
        self.gc = gamma(int(self.deg.max()) + 16)
        _, _, aVa, aVm = _dS(self.Y, V)
        Jabs = self._blocks(aVa, aVm, "abs")
        _, _, dVa, dVm = _dS(self.dY, V)                      # sensitivity to |Y - Y_model|
        self.dJ = (self.gc * Jabs + self._blocks(dVa, dVm, "abs")).tocsr()
        aS = self.vm * (abs(self.Y) @ self.vm) + np.abs(self.S)
        dS = self.vm * (self.dY @ self.vm)
        rb = np.abs(self.mismatch(self.xb())) + self.gc * np.r_[aS[self.nsb], aS[self.pq]] \
            + np.r_[dS[self.nsb], dS[self.pq]]
        self.r0 = up(rb, 8)
        if self.rigorous:
            self.base = DenseDefect(self.Jinv, self.J, self.dJ)
            self.eps0 = self.base.eps()
        else:
            self.base, self.eps0 = None, 0.0

    def _branch_terms(self):
        """``J - J_{-o} = U Sigma V^T`` (rank <= 3) and the released power ``q_o``, from local formulas."""
        nl, n = self.c.nl, self.nvar
        R = 4
        VT = np.stack([self.V[self.f], self.V[self.t]], 1)              # (nl, 2)
        aVT = np.abs(VT)
        st = self.st
        I = np.einsum("nab,nb->na", st, VT)
        ST = VT * np.conj(I)
        eye = np.eye(2)[None]
        Vn = VT / aVT
        dVa = 1j * VT[:, :, None] * np.conj(eye * I[:, :, None] - st * VT[:, None, :])
        dVm = VT[:, :, None] * np.conj(st * Vn[:, None, :]) + eye * (np.conj(I) * Vn)[:, :, None]
        aI = np.einsum("nab,nb->na", np.abs(st), aVT)
        aVa = aVT[:, :, None] * (eye * aI[:, :, None] + np.abs(st) * aVT[:, None, :])
        aVm = aVT[:, :, None] * np.abs(st) + eye * aI[:, :, None]
        Lc = np.concatenate([np.concatenate([dVa.real, dVm.real], 2), np.concatenate([dVa.imag, dVm.imag], 2)], 1)
        La = np.concatenate([np.concatenate([aVa, aVm], 2), np.concatenate([aVa, aVm], 2)], 1)
        T = np.stack([self.f, self.t], 1)
        rows = np.concatenate([self.row_p[T], self.row_q[T]], 1)          # (nl, 4), -1 = no equation
        cols = np.concatenate([self.col_th[T], self.col_v[T]], 1)
        g12 = gamma(12)
        self._bloc = dict(Lc=Lc, La=La, rows=rows, cols=cols)          # per branch, for zones (H.10)
        self.U = np.zeros((nl, n, R))
        self.Vt = np.zeros((nl, n, R))
        self.sig = np.ones((nl, R))
        self.rank = np.zeros(nl, int)
        self.q = np.zeros((nl, n))
        self.dq = np.zeros((nl, n))
        self.rows, self.cols = rows, cols
        self.Uloc = np.zeros((nl, 4, R))
        self.Vloc = np.zeros((nl, 4, R))
        self.rep = np.zeros((nl, 4, 4))                                  # |true term - U S V^T|, local
        aST = aVT * aI
        for o in range(nl):
            rm, cm = rows[o] >= 0, cols[o] >= 0
            L = Lc[o][np.ix_(rm, cm)]
            P, s, Qt = np.linalg.svd(L)
            keep = s > 1e-10 * max(s.max(), 1e-300)
            r = int(keep.sum())
            Pk, sk, Qk = P[:, keep], s[keep], Qt[keep]
            self.U[o][rows[o][rm], :r] = Pk
            self.Vt[o][cols[o][cm], :r] = Qk.T
            self.Uloc[o][np.flatnonzero(rm), :r] = Pk
            self.Vloc[o][np.flatnonzero(cm), :r] = Qk.T
            self.sig[o, :r] = sk
            self.rank[o] = r
            err = np.abs(L - (Pk * sk) @ Qk) + gamma(8) * (np.abs(Pk) * sk) @ np.abs(Qk) + g12 * La[o][np.ix_(rm, cm)]
            self.rep[o][np.ix_(rm, cm)] = up(err, 8)
            for a in range(2):
                if rows[o, a] >= 0:
                    self.q[o, rows[o, a]] = ST[o, a].real
                    self.dq[o, rows[o, a]] = g12 * aST[o, a]
                if rows[o, 2 + a] >= 0:
                    self.q[o, rows[o, 2 + a]] = ST[o, a].imag
                    self.dq[o, rows[o, 2 + a]] = g12 * aST[o, a]
        # A^-1 U_o and V_o^T A^-1 from the local factors (U, V have <= 4 nonzero rows)
        ridx, cidx = np.maximum(rows, 0), np.maximum(cols, 0)
        self.AU = np.empty((nl, n, R))
        self.VA = np.empty((nl, R, n))
        for a in range(0, nl, 256):
            s_ = slice(a, a + 256)
            self.AU[s_] = np.einsum("ick,ckr->cir", self.Jinv[:, ridx[s_]], self.Uloc[s_])
            self.VA[s_] = np.einsum("ckr,ckj->crj", self.Vloc[s_], self.Jinv[cidx[s_], :])
        Koo = np.zeros((nl, R, R))
        for o in range(nl):
            r = self.rank[o]
            Koo[o] = np.eye(R)
            Koo[o, :r, :r] = np.diag(1 / self.sig[o, :r]) - self.Vt[o, :, :r].T @ self.AU[o, :, :r]
        self.Koo = Koo
        self.DL, self.DR, _ = two_sided(Koo)
        for o in range(nl):
            r = self.rank[o]
            for M in (self.DL, self.DR):
                M[o, r:, :] = 0
                M[o, :, r:] = 0

    def _zone_terms(self, elements):
        """H.10: zone elements. Element ``e`` is a set of branches removed together; the buses all of whose branches
        are in the set are *dead* (isolated): their equations become ``theta_i = theta_i0``, ``|V_i| = |V_i0|``, so the
        Jacobian stays nonsingular and a load or generator on them is lost with the zone.

        ``J - J_{-e}`` lives on the zone's buses: the removed branches' local blocks summed, and on a dead bus's rows
        the base row minus the unit row. Its truncated SVD gives ``U Sigma V^T`` with rank at most twice the number of
        buses (4 for a single branch, as before). The released power ``q_e`` is the sum of the branches' (zero on
        dead rows: the new equations hold at the base point), and the local error bound ``rep`` adds the summation
        rounding, the base Jacobian's rounding on dead rows (``dJ``) and the SVD residual."""
        c, n = self.c, self.nvar
        b = self._bloc
        els = [tuple(int(x) for x in np.atleast_1d(e)) for e in elements]
        ne = len(els)
        deg = np.bincount(np.r_[self.f, self.t], minlength=c.nb)
        J = self.J
        dJ = self.dJ.toarray() if sp.issparse(self.dJ) else np.asarray(self.dJ)
        info = []
        for B in els:
            Bl = list(B)
            buses = np.unique(np.r_[self.f[Bl], self.t[Bl]])
            inc = np.bincount(np.r_[self.f[Bl], self.t[Bl]], minlength=c.nb)
            # the reference bus has no equations: a zone isolating it islands the rest (singular K_oo; it then fails
            # every test downstream, as islanding branches do)
            dead = [int(i) for i in buses if inc[i] == deg[i] and i != c.ref]
            rows = np.array([r for i in buses for r in (self.row_p[i], self.row_q[i]) if r >= 0], int)
            cols = np.array([v for i in buses for v in (self.col_th[i], self.col_v[i]) if v >= 0], int)
            ri = {int(r): a for a, r in enumerate(rows)}
            ci = {int(v): a for a, v in enumerate(cols)}
            L = np.zeros((len(rows), len(cols)))
            La = np.zeros_like(L)
            q = np.zeros(n)
            dq = np.zeros(n)
            aq = np.zeros(n)
            for o in Bl:
                rr, cc = b["rows"][o], b["cols"][o]
                for x in range(4):
                    if rr[x] < 0:
                        continue
                    for y in range(4):
                        if cc[y] >= 0:
                            L[ri[int(rr[x])], ci[int(cc[y])]] += b["Lc"][o][x, y]
                            La[ri[int(rr[x])], ci[int(cc[y])]] += b["La"][o][x, y]
                q += self.q[o]
                dq += self.dq[o]
                aq += np.abs(self.q[o])
            extra = np.zeros_like(L)
            for i in dead:                               # dead bus: base row minus the unit row
                for r in (self.row_p[i], self.row_q[i]):
                    if r < 0:
                        continue
                    L[ri[int(r)]] = J[r, cols]
                    L[ri[int(r)], ci[int(r)]] -= 1.0
                    La[ri[int(r)]] = np.abs(J[r, cols])
                    extra[ri[int(r)]] = dJ[r, cols]
                    q[r] = dq[r] = aq[r] = 0.0
            P, sv, Qt = np.linalg.svd(L)
            keep = sv > 1e-10 * max(sv.max(), 1e-300)
            r_ = int(keep.sum())
            Pk, sk, Qk = P[:, keep], sv[keep], Qt[keep]
            err = (np.abs(L - (Pk * sk) @ Qk) + gamma(8 + len(rows)) * (np.abs(Pk) * sk) @ np.abs(Qk)
                   + gamma(12 + len(Bl)) * La + extra)
            info.append(dict(dead=dead, rows=rows, cols=cols, P=Pk, s=sk, Q=Qk, r=r_, rep=up(err, 8),
                             q=q, dq=up(dq + gamma(len(Bl)) * aq, 2)))
        R = max(4, max(x["r"] for x in info))
        Lm = max(4, max(max(len(x["rows"]), len(x["cols"])) for x in info))
        self.ne, self.R, self.Lmax = ne, R, Lm
        self.el_br = -np.ones((ne, max(len(B) for B in els)), int)
        for e, B in enumerate(els):
            self.el_br[e, :len(B)] = B
        self.el_dead = [tuple(x["dead"]) for x in info]
        self.U = np.zeros((ne, n, R))
        self.Vt = np.zeros((ne, n, R))
        self.sig = np.ones((ne, R))
        self.rank = np.zeros(ne, int)
        self.q = np.zeros((ne, n))
        self.dq = np.zeros((ne, n))
        self.rows = -np.ones((ne, Lm), int)
        self.cols = -np.ones((ne, Lm), int)
        self.Uloc = np.zeros((ne, Lm, R))
        self.Vloc = np.zeros((ne, Lm, R))
        self.rep = np.zeros((ne, Lm, Lm))
        for e, x in enumerate(info):
            nr, nc_, r_ = len(x["rows"]), len(x["cols"]), x["r"]
            self.rows[e, :nr], self.cols[e, :nc_] = x["rows"], x["cols"]
            self.U[e][x["rows"], :r_] = x["P"]
            self.Vt[e][x["cols"], :r_] = x["Q"].T
            self.Uloc[e, :nr, :r_] = x["P"]
            self.Vloc[e, :nc_, :r_] = x["Q"].T
            self.sig[e, :r_] = x["s"]
            self.rank[e] = r_
            self.rep[e, :nr, :nc_] = x["rep"]
            self.q[e], self.dq[e] = x["q"], x["dq"]
        ridx, cidx = np.maximum(self.rows, 0), np.maximum(self.cols, 0)
        self.AU = np.einsum("ick,ckr->cir", self.Jinv[:, ridx], self.Uloc)
        self.VA = np.einsum("ckr,ckj->crj", self.Vloc, self.Jinv[cidx, :])
        Koo = np.zeros((ne, R, R))
        for e in range(ne):
            r_ = self.rank[e]
            Koo[e] = np.eye(R)
            Koo[e, :r_, :r_] = np.diag(1 / self.sig[e, :r_]) - self.Vt[e, :, :r_].T @ self.AU[e, :, :r_]
        self.Koo = Koo
        self.DL, self.DR, _ = two_sided(Koo)
        for e in range(ne):
            r_ = self.rank[e]
            for M in (self.DL, self.DR):
                M[e, r_:, :] = 0
                M[e, :, r_:] = 0

    def branches_of(self, O):
        """The branches of the elements ``O`` (one tuple per element)."""
        return [tuple(int(b) for b in self.el_br[o] if b >= 0) for o in np.atleast_1d(O)]

    def outage(self, O):
        """``(branches, dead buses)`` of the simultaneous outage of the elements ``O``."""
        br = sorted({b for t in self.branches_of(O) for b in t})
        deg = np.bincount(np.r_[self.f, self.t], minlength=self.c.nb)
        inc = (np.bincount(np.r_[self.f[br], self.t[br]], minlength=self.c.nb) if br
               else np.zeros(self.c.nb, int))
        dead = [int(i) for i in range(self.c.nb) if deg[i] > 0 and inc[i] == deg[i]]
        return tuple(br), tuple(dead)

    def newton_outage(self, O, x0=None, tol=1e-10, maxit=30):
        """Sparse Newton for the simultaneous outage of the elements ``O``, with the dead buses' equations replaced
        by ``x_i = x_i0`` (as in :meth:`_zone_terms`). Returns ``x``, convergence and the dead buses."""
        br, dead = self.outage(O)
        Y = sp.csr_matrix(self.c.ybus(br)[0])
        xb = self.xb()
        x = xb.copy() if x0 is None else x0.copy()
        dr = np.array([r for i in dead for r in (self.row_p[i], self.row_q[i]) if r >= 0], int)
        if len(dr):
            dm = np.zeros(self.nvar)
            dm[dr] = 1.0
            Dl, Dd = sp.diags(1.0 - dm), sp.diags(dm)

        def F_(x):
            F = self.mismatch(x, Y)
            F[dr] = x[dr] - xb[dr]
            return F
        for _ in range(maxit):
            F = F_(x)
            if np.abs(F).max() < tol:
                return x, True, dead
            Jm = self.jac(x, Y, sparse=True)
            if len(dr):
                Jm = Dl @ Jm + Dd                        # dead rows: the unit row
            try:
                dx = spl.splu(sp.csc_matrix(Jm)).solve(F)
            except RuntimeError:
                return x, False, dead
            if not np.all(np.isfinite(dx)) or np.abs(dx).max() > 10:
                return x, False, dead
            x = x - dx
        return x, bool(np.abs(F_(x)).max() < tol), dead

    def _rep_matrix(self, O):
        """Sparse bound on ``|true branch terms - U S V^T|`` for the elements in ``O``."""
        r, c, v = [], [], []
        L = self.rows.shape[1]
        for o in O:
            for a in range(L):
                for b in range(L):
                    if self.rows[o, a] >= 0 and self.cols[o, b] >= 0 and self.rep[o, a, b] > 0:
                        r.append(self.rows[o, a]); c.append(self.cols[o, b]); v.append(self.rep[o, a, b])
        return sp.csr_matrix((v, (r, c)), shape=(self.nvar, self.nvar))

    def _edges(self):
        """Edge coordinates ``y = E delta``: angle differences, PQ magnitudes, magnitude differences.

        Layout ``[dtheta_b (nl), dv_i (PQ buses), dd_b (nl)]`` with ``d_b = v_f - v_t``; the
        slices ``vsl`` and ``dsl`` select the magnitudes and the differences.
        """
        nl, npq = self.c.nl, self.npq
        r, c_, v = [], [], []
        for b in range(nl):
            for bus, sgn in ((self.f[b], 1.0), (self.t[b], -1.0)):
                if self.col_th[bus] >= 0:
                    r.append(b); c_.append(self.col_th[bus]); v.append(sgn)
                if self.col_v[bus] >= 0:
                    r.append(nl + npq + b); c_.append(self.col_v[bus]); v.append(sgn)
        r += list(nl + np.arange(npq)); c_ += list(self.nth + np.arange(npq)); v += [1.0] * npq
        self.nc = 2 * nl + npq
        self.vsl, self.dsl = slice(nl, nl + npq), slice(nl + npq, 2 * nl + npq)
        self.Esp = sp.csr_matrix((v, (r, c_)), shape=(self.nc, self.nvar))
        self.Eabs = abs(self.Esp)
        self.Erow = np.asarray(self.Eabs.sum(1)).ravel()
        a, b_, c_, d = (self.st[:, 0, 0], self.st[:, 0, 1], self.st[:, 1, 0], self.st[:, 1, 1])
        self.wf, self.wt = np.abs(b_), np.abs(c_)
        self.af, self.at = np.conj(a), np.conj(d)
        self.thb = self.th[self.f] - self.th[self.t]
        self.phf = self.thb - np.angle(b_)                 # phase of conj(b) e^{j theta}
        self.pht = -self.thb - np.angle(c_)
        self.vf, self.vt = self.vm[self.f], self.vm[self.t]
        # own-magnitude coefficients A = conj(a) + conj(b) e^{j theta} at the base (from, to)
        self.Af = self.af + self.wf * np.exp(1j * self.phf)
        self.At = self.at + self.wt * np.exp(1j * self.pht)
        # edge-coordinate index of each terminal magnitude (-1: fixed magnitude), and of d_b
        self.ef = np.where(self.col_v[self.f] >= 0, nl + self.col_v[self.f] - self.nth, -1)
        self.et = np.where(self.col_v[self.t] >= 0, nl + self.col_v[self.t] - self.nth, -1)
        self.edd = nl + npq + np.arange(nl)

    def branch_hessian(self, tb, uf, ut, ud):
        """Interval Hessian majorants of the branch terms over a box (plan C.6').

        With ``d = v_f - v_t`` the from-side term is ``h = A(theta) v_f^2 + B(theta) v_f d``,
        ``A = conj(a) + conj(b) e^{j theta}``, ``B = -conj(b) e^{j theta}`` (to side alike, with
        ``-theta``). ``A`` is small (charging, taps, ``|b| |dtheta|``): the large ``|b|`` curvature
        multiplies ``v_f d``, which is small when the magnitudes move together. Returns, for
        each side and for P and Q, the entries ``(tt, tv, td, vv, vd)`` over the coordinates
        ``(theta_b, v_own, d_b)`` (``dd = 0``).
        """
        m2 = np.minimum(2.0, tb)
        out = []
        for ph, w, A0, a, vown, voth, uo, ux in ((self.phf, self.wf, self.Af, self.af, self.vf, self.vt, uf, ut),
                                                 (self.pht, self.wt, self.At, self.at, self.vt, self.vf, ut, uf)):
            C, S = _max_abs_trig(ph, tb)
            vbo, vbx = vown + uo, voth + ux
            side = {}
            # |Re A| <= min(|Re A0| + |b| min(2, t), |Re conj(a)| + |b| max|cos|), Im alike (both valid)
            for part, g, h, A in (("P", C, S, np.minimum(np.abs(A0.real) + w * m2, np.abs(a.real) + w * C)),
                                  ("Q", S, C, np.minimum(np.abs(A0.imag) + w * m2, np.abs(a.imag) + w * S))):
                side[part] = dict(tt=vbo * vbx * w * g, tv=(vbo + vbx) * w * h, td=vbo * w * h,
                                  vv=2 * A, vd=w * g + 0 * tb)
            out.append(side)
        return out

    @property
    def E(self):
        """Dense edge matrix (built on demand; use ``Esp`` on large systems)."""
        return self.Esp.toarray()

    def Eapply(self, X, absolute=False):
        """``X E^T`` for a batch of row vectors (``|E|`` if ``absolute``)."""
        return np.asarray(((self.Eabs if absolute else self.Esp) @ np.atleast_2d(X).T).T)

    # ------------------------------------------------------------------ pair algebra
    def pair_K(self, K, J):
        n, R = len(K), self.R
        M = np.zeros((n, 2 * R, 2 * R))
        M[:, :R, :R] = self.Koo[K]
        M[:, R:, R:] = self.Koo[J]
        M[:, :R, R:] = -np.einsum("nri,nis->nrs", self.VA[K], self.U[J])
        M[:, R:, :R] = -np.einsum("nri,nis->nrs", self.VA[J], self.U[K])
        return M

    def pair_inverse(self, K, J, with_P=False):
        """Dense ``J_p^-1`` for a batch, and the pair matrix ``K_O`` (and its computed inverse)."""
        M = self.pair_K(K, J)
        P = np.linalg.inv(M)
        X = np.concatenate([self.AU[K], self.AU[J]], 2)
        W = np.concatenate([self.VA[K], self.VA[J]], 1)
        Zp = self.Jinv[None] + np.einsum("nir,nrs,nsj->nij", X, P, W)
        return (Zp, M, P) if with_P else (Zp, M)

    def defect(self, O, Zp, Mc, P):
        """Lemma R2 bound on ``||I - Zp J_O||_inf`` for the computed ``Zp = Jinv + X P W``.

        ``Mc`` is the computed small matrix and ``P`` the computed inverse actually used.
        """
        O = list(O)
        X = np.concatenate([self.AU[o] for o in O], 1)
        W = np.concatenate([self.VA[o] for o in O], 0)
        U = np.concatenate([self.U[o] for o in O], 1)
        V = np.concatenate([self.Vt[o] for o in O], 1)
        S = np.diag(np.concatenate([self.sig[o] for o in O]))
        rep = self._rep_matrix(O)
        k = self.Lmax
        d = WoodburyDefect(self.base, Zp, U, S, V, X, P, W, kX=k, kW=k, kV=k, rep=rep)
        return d.eps()

    def coupling(self, K, J):
        """Two-sided coupling (Theorem C1) of the polar linear model."""
        Gkj = -self.DL[K] @ np.einsum("nri,nis->nrs", self.VA[K], self.U[J]) @ self.DR[J]
        Gjk = -self.DL[J] @ np.einsum("nri,nis->nrs", self.VA[J], self.U[K]) @ self.DR[K]
        return np.maximum(np.linalg.norm(Gkj, 2, axis=(1, 2)), np.linalg.norm(Gjk, 2, axis=(1, 2)))

    def single_inverse(self, K, with_P=False):
        """Dense ``J_{-o}^-1`` for a batch of single outages (``Jinv + AU inv(Koo) VA``)."""
        out = np.empty((len(K),) + self.Jinv.shape)
        Ps = np.empty((len(K), self.R, self.R))
        for i, o in enumerate(K):
            # An outage that islands buses leaves K_oo numerically singular (cond ~ 1e17; every other branch
            # of the test cases is below 1e7). Whether inv raises or returns garbage then depends on the LAPACK
            # build, so treat it as singular everywhere: the NaN inverse fails every screening test downstream.
            if np.linalg.cond(self.Koo[o]) > 1e13:
                Ps[i] = np.nan
            else:
                Ps[i] = np.linalg.inv(self.Koo[o])
            out[i] = self.Jinv + np.einsum("ir,rs,sj->ij", self.AU[o], Ps[i], self.VA[o])
        return (out, self.Koo[np.asarray(K)], Ps) if with_P else out

    # ------------------------------------------------------------------ Theorem C3
    def branch_hessian_terminal(self, tb, uf, ut):
        """Interval Hessian majorants in the terminal coordinates ``(theta_b, v_own, v_other)`` (plan C.6).

        Returns, per side and for P and Q, ``(tt, te, to, ee, eo)``.
        """
        out = []
        for ph, w, A, ve, vo, ue, uo in ((self.phf, self.wf, self.af, self.vf, self.vt, uf, ut),
                                         (self.pht, self.wt, self.at, self.vt, self.vf, ut, uf)):
            C, S = _max_abs_trig(ph, tb)
            vbe, vbo = ve + ue, vo + uo
            side = {}
            for part, g, h in (("P", C, S), ("Q", S, C)):
                Hab = 2 * np.abs(A.real if part == "P" else A.imag) + 0 * tb
                side[part] = dict(tt=vbe * vbo * w * g, te=vbo * w * h, to=vbe * w * h, ee=Hab, eo=w * g + 0 * tb)
            out.append(side)
        return out

    def _rbar(self, t, live):
        """Remainder majorant per equation, and the Lipschitz matrix pieces, on the box ``t``.

        ``t``: n x nc edge-box radii; ``live``: n x nl (False for the pair's branches).
        Returns ``Rbar`` (n x nvar, equation order) and ``Nfun(w)`` giving ``N(t) w``.
        """
        nl = self.c.nl
        n = len(t)
        tb = t[:, :nl]
        uf = np.where(self.ef >= 0, np.take_along_axis(t, np.maximum(self.ef, 0)[None].repeat(n, 0), 1), 0.0)
        ut = np.where(self.et >= 0, np.take_along_axis(t, np.maximum(self.et, 0)[None].repeat(n, 0), 1), 0.0)
        ud = np.minimum(t[:, self.dsl], uf + ut)                  # |dd| <= |dv_f| + |dv_t| as well
        sides = self.branch_hessian(tb, uf, ut, ud)
        term = self.branch_hessian_terminal(tb, uf, ut)
        Rb = np.zeros((n, self.nvar))
        lip = []                                         # (eq index, coord index, coefficient)
        self.form_share = []
        for H, H2, bus, uo, ux, eown, eoth in ((sides[0], term[0], self.f, uf, ut, self.ef, self.et),
                                               (sides[1], term[1], self.t, ut, uf, self.et, self.ef)):
            for part, rows in (("P", self.row_p), ("Q", self.row_q)):
                h, h2 = H[part], H2[part]
                # difference form (theta, v_own, d) and terminal form (theta, v_own, v_other)
                r1 = (0.5 * (h["tt"] * tb ** 2 + h["vv"] * uo ** 2)
                      + h["tv"] * tb * uo + h["td"] * tb * ud + h["vd"] * uo * ud)
                r2 = (0.5 * (h2["tt"] * tb ** 2 + h2["ee"] * uo ** 2)
                      + h2["te"] * tb * uo + h2["to"] * tb * ux + h2["eo"] * uo * ux)
                if self.forms == ("diff",):
                    use1 = np.ones_like(r1, bool)
                elif self.forms == ("terminal",):
                    use1 = np.zeros_like(r1, bool)
                else:
                    use1 = r1 <= r2                               # per branch: the smaller valid majorant
                self.form_share.append(use1.mean())
                r = np.where(live, np.where(use1, r1, r2), 0.0)
                eq = rows[bus]
                m = eq >= 0
                np.add.at(Rb, (slice(None), eq[m]), r[:, m])
                # gradient majorant of r_b in the chosen form: row of H times the box
                z = 0.0 * tb
                gt = np.where(use1, h["tt"] * tb + h["tv"] * uo + h["td"] * ud,
                              h2["tt"] * tb + h2["te"] * uo + h2["to"] * ux)
                gv = np.where(use1, h["vv"] * uo + h["tv"] * tb + h["vd"] * ud,
                              h2["ee"] * uo + h2["te"] * tb + h2["eo"] * ux)
                gd = np.where(use1, h["td"] * tb + h["vd"] * uo, z)
                gx = np.where(use1, z, h2["to"] * tb + h2["eo"] * uo)
                for coef, coord in ((gt, np.arange(nl)), (gv, eown), (gd, self.edd), (gx, eoth)):
                    mm = m & (coord >= 0)
                    lip.append((eq[mm], coord[mm], np.where(live, coef, 0.0)[:, mm]))
        # bus shunts at PQ buses: r = dv^2 conj(ysh)
        u = t[:, self.vsl]
        ys = np.conj(self.ysh[self.pq])
        Rb[:, self.row_p[self.pq]] += np.abs(ys.real)[None] * u ** 2
        Rb[:, self.row_q[self.pq]] += np.abs(ys.imag)[None] * u ** 2
        cpq = nl + np.arange(self.npq)
        lip.append((self.row_p[self.pq], cpq, 2 * np.abs(ys.real)[None] * u))
        lip.append((self.row_q[self.pq], cpq, 2 * np.abs(ys.imag)[None] * u))
        kmax = 8 * int(self.deg.max()) + 4

        def Nfun(wv):
            Nw = np.zeros((n, self.nvar))
            for eq, coord, coef in lip:
                np.add.at(Nw, (slice(None), eq), coef * wv[:, coord])
            return up(Nw, kmax)
        return up(Rb, kmax), Nfun

    def enclose(self, K, J=None, iters=300, rigorous=None, chunk=None):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):   # singular pairs are rejected
            return self._enclose(K, J, iters, rigorous, chunk)

    def _enclose(self, K, J=None, iters=300, rigorous=None, chunk=None):
        """Theorem C3 from the linear prediction, for pairs ``(K, J)`` or single outages ``K``.

        Returns ``ok``, ``delta^L``, ``y^L``, ``rho`` and ``spec``. With ``rigorous`` (default:
        the instance setting) the radius also covers every rounding error against the model
        (plan C.8), and the attribute ``last_eps`` holds the inverse defect of each pair.
        """
        rigorous = self.rigorous if rigorous is None else rigorous
        K = np.asarray(K)
        n = len(K)
        if chunk is None:
            chunk = max(1, int(3e8 / (self.nc * self.nvar * 8)))
        if n > chunk:
            parts, eps, diag = [], [], []
            for a in range(0, n, chunk):
                parts.append(self.enclose(K[a:a + chunk], None if J is None else np.asarray(J)[a:a + chunk],
                                          iters, rigorous, chunk))
                eps.append(self.last_eps)
                diag.append(self.last_diag)
            self.last_eps = np.concatenate(eps)
            self.last_diag = {k: np.concatenate([d[k] for d in diag]) for k in diag[0]}
            return tuple(np.concatenate([p[i] for p in parts]) for i in range(5))
        nl = self.c.nl
        if J is None:
            Jp, Ms, Ps = self.single_inverse(K, with_P=True)
            q = self.q[K]
            dq = self.dq[K]
            sets = [(int(k),) for k in K]
        else:
            J = np.asarray(J)
            Jp, Ms, Ps = self.pair_inverse(K, J, with_P=True)
            q = self.q[K] + self.q[J]
            dq = self.dq[K] + self.dq[J] + UNIT * (np.abs(self.q[K]) + np.abs(self.q[J]))
            sets = [(int(k), int(j)) for k, j in zip(K, J)]
        dL = np.einsum("nij,nj->ni", Jp, q)
        yL = self.Eapply(dL)
        G = np.abs(np.stack([self.Esp @ Z for Z in Jp]))           # |E J_p^-1| (as computed)
        live = np.ones((n, nl), bool)
        for O in (K,) if J is None else (K, J):              # the branches of each element (zones: H.10)
            for col in self.el_br[O].T:
                m = col >= 0
                live[np.arange(n)[m], col[m]] = False
        a = np.abs(yL)
        a[:, :nl] *= live                                         # removed branches carry no remainder
        a[:, self.dsl] *= live
        if rigorous:
            eps = np.array([self.defect(O, Jp[i], Ms[i], Ps[i]) for i, O in enumerate(sets)])
            rr = inverse_radius(eps)
            zhat = np.abs(Jp).max(1)                              # column maxima
            aJp = np.abs(Jp)
            qa = np.abs(q) + dq + self.r0[None]
            ed = (gamma(self.nvar) * np.einsum("nij,nj->ni", aJp, np.abs(q))
                  + np.einsum("nij,nj->ni", aJp, dq + self.r0[None]) + (rr * np.einsum("nj,nj->n", zhat, qa))[:, None])
            dy = up(self.Eapply(np.abs(ed), True) + UNIT * np.abs(yL), self.nvar)     # |y^L_true - y^L|
            G = up(G, 2)
            Erow = self.Erow[None]

            def GR(v):
                return up(np.einsum("nej,nj->ne", G, v) + (rr * np.einsum("nj,nj->n", zhat, v))[:, None] * Erow,
                          self.nvar)
        else:
            eps = np.zeros(n)
            dy = np.zeros_like(a)

            def GR(v):
                return np.einsum("nej,nj->ne", G, v)
        self.last_eps = eps
        rho = dy.copy()
        for _ in range(iters):
            Rb, _ = self._rbar(a + rho, live)
            new = dy + GR(Rb)
            conv = np.all(np.abs(new - rho) <= 1e-13 + 1e-9 * new, 1)
            rho = np.where(np.isfinite(new), np.minimum(new, 1e3), 1e3)
            if np.all(conv | (rho.max(1) >= 1e3)):
                break
        Rb, Nfun = self._rbar(a + rho, live)
        w = np.ones_like(rho)
        for _ in range(40):
            Mw = GR(Nfun(w))
            w = Mw / np.maximum(Mw.max(1, keepdims=True), 1e-300) + 1e-3
        etaw = np.maximum(1e-10, 0.5 * rho.max(1, keepdims=True))
        rho2 = rho + etaw * w
        Rb, Nfun = self._rbar(a + rho2, live)
        spec = np.max(GR(Nfun(w)) / w, 1)
        selfmap = np.all(dy + GR(Rb) <= rho2, 1)
        ok = conv & selfmap & (spec < 1) & (rho2.max(1) < 1e3) & (eps < 1)
        # first-order rounding forcing (plan C.8): dy + r zhat.Rbar per edge; the radius moves by
        # at most about forcing / (1 - spec) in the weighted max-norm
        Rb0, _ = self._rbar(a + rho, live)
        force = dy + (rr * np.einsum("nj,nj->n", zhat, Rb0))[:, None] * self.Erow[None] if rigorous else dy
        self.last_diag = dict(force=force.max(1), spec=spec, rho=rho.max(1))
        return ok, dL, yL, rho2, spec
