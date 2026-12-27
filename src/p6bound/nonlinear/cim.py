"""AC equations in current-injection form, and the AC remainder enclosure (plan Part C).

Exact structure
---------------
Unknowns ``x = (e, f, Q_pv)``: real and imaginary bus voltages at the non-slack buses, and
the reactive output at PV buses. Equations per non-slack bus ``i``:

* current balance (2 real): ``(Y V)_i - conj(S_i / V_i) = 0`` with ``S_i = P_i + j Q_i``
  (``Q_i`` fixed at PQ buses, unknown at PV buses);
* PV buses (1 real): ``|V_i|^2 - V_set^2 = 0``.

The network part ``Y V`` is linear and a branch outage subtracts an exact low-rank term
from ``Y``. All nonlinearity is bus-local. Losses, charging, taps and phase shifters stay
in ``Y``: this is the full AC model of the paper's AC study, not a lossless one.

Linear model (CIM)
------------------
One Newton step from the AC base ``x_b``: ``A_p delta = U_p Sigma_p z_p`` with
``A_p = A - U_p Sigma_p V_p^T``, ``A`` the Jacobian at ``x_b``. ``A`` is not symmetric;
Theorem C1 normalizes each element two-sidedly from the SVD of ``K_oo``.

Enclosure (Theorem C2)
----------------------
``delta = delta^L + A_p^-1 R(delta)`` with ``R`` bus-local. :func:`enclose` solves the
componentwise majorant inequality ``rho >= a + G_p r(rho)`` and checks the contraction
condition, giving a per-bus radius that provably contains the AC solution.

Chord enclosures (Theorems C2', C2'')
--------------------------------------
:meth:`CIM.enclose_chord` iterates with the fixed pair matrix and encloses the last box.
The enclosure holds for any reference point, so :meth:`CIM.enclose_refresh` refreshes the
chord matrix at a few buses (a rank ``<= 3|B|`` Woodbury update), :meth:`CIM.enclose_post`
starts from the post-``k`` AC solution, and :meth:`CIM.enclose_newton` is the last tier.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .ac import ACCase
from .rounding import DenseDefect, WoodburyDefect, gamma, inverse_radius, model_stamps, up

__all__ = ["CIM", "two_sided", "block_norm2"]


def _quiet(fn):
    """Silence floating-point warnings of iterates that diverge (they are detected and rejected)."""
    import functools

    @functools.wraps(fn)
    def wrapper(*a, **k):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return fn(*a, **k)
    return wrapper


def block_norm2(M):
    """Spectral norms of a batch of 2x2 (``...x2x2``), 2x1, 1x2 or 1x1 blocks."""
    if M.shape[-2:] == (2, 2):
        fro2 = (M ** 2).sum((-1, -2))
        det = M[..., 0, 0] * M[..., 1, 1] - M[..., 0, 1] * M[..., 1, 0]
        return np.sqrt(np.maximum(0.5 * (fro2 + np.sqrt(np.maximum(fro2 ** 2 - 4 * det ** 2, 0))), 0))
    return np.sqrt((M ** 2).sum((-1, -2)))


def two_sided(K):
    """Two-sided normalization of a batch of square ``K``: ``DL K DR = Omega`` orthogonal."""
    X, lam, Yt = np.linalg.svd(K)
    il = lam ** -0.5
    DL = np.einsum("...ab,...b,...cb->...ac", X, il, X)
    DR = np.einsum("...ba,...b,...bc->...ac", Yt, il, Yt)
    return DL, DR, X @ Yt


class CIM:
    """Current-injection AC formulation of an :class:`p6bound.nonlinear.ac.ACCase` and its linear model."""

    def __init__(self, lam=1.0, name="case118", c=None, rigorous=True, elements=None):
        """``elements`` (N2.3, as :class:`p6bound.nonlinear.polar.Polar`): a list of branch sets, each one breaker-to-breaker
        section removed as a whole; the buses it isolates are *dead*. Default: one element per branch."""
        c = ACCase(lam, name=name) if c is None else c
        self.c = c
        self.rigorous = rigorous
        nb, ref = c.nb, c.ref
        Y, Yf, Yt = c.ybus(())
        self.Ysp = Y.tocsr()
        self.Y = Y.toarray()
        self.st, self.ysh, self.dY, self.deg = model_stamps(self.Ysp, Yf, Yt, c.f, c.t)
        self.gc = gamma(int(self.deg.max()) + 12)
        self.V = c.V0
        self.S = c.Pspec + 1j * c.Qspec                        # injections at the AC base
        nsb = np.array([i for i in range(nb) if i != ref])
        self.nsb = nsb
        self.pv = np.array(c.pv)
        nv = len(nsb)
        self.ie = {int(i): n for n, i in enumerate(nsb)}       # bus -> index of e (f = +nv)
        self.iq = {int(i): 2 * nv + n for n, i in enumerate(self.pv)}
        self.nvar = 2 * nv + len(self.pv)
        self.nv = nv
        self.A = self.jacobian()
        self.Ainv = np.linalg.inv(self.A)
        self.base = DenseDefect(self.Ainv, self.A, self.dA(self.xb(), self.dY)) if rigorous else None
        self.eps0 = self.base.eps() if rigorous else 0.0
        self._branch_terms()
        self.el_br = np.arange(c.nl)[:, None]
        self.el_dead = [()] * c.nl
        self.ne, self.R, self.Lmax = c.nl, 4, 4
        self.zoned = elements is not None
        if elements is not None:
            self._zone_terms(elements)

    # ------------------------------------------------------------------ exact equations
    def unpack(self, x):
        V = self.V.copy()
        V[self.nsb] = x[:self.nv] + 1j * x[self.nv:2 * self.nv]
        Q = self.S.imag.copy()
        Q[self.pv] = x[2 * self.nv:]
        return V, Q

    def xb(self):
        return np.r_[self.V.real[self.nsb], self.V.imag[self.nsb], self.S.imag[self.pv]]

    def F(self, x, Y=None, dead=None):
        """Exact AC equations (current balance at non-slack buses, then PV magnitudes). ``dead``: the variables of
        isolated buses (:meth:`dead_vars`), whose equations are replaced by ``x_i = x_b,i``."""
        Y = self.Y if Y is None else Y
        V, Q = self.unpack(x)
        S = self.S.real + 1j * Q
        I = Y @ V - np.conj(S / V)
        I = I[self.nsb]
        c = np.abs(V[self.pv]) ** 2 - np.abs(self.V[self.pv]) ** 2
        out = np.r_[I.real, I.imag, c]
        if dead is not None and len(dead):
            out[dead] = x[dead] - self.xb()[dead]
        return out

    def jacobian(self, x=None, Y=None, dead=None):
        J = self._jacobian(x, Y)
        if dead is not None and len(dead):
            J[dead] = 0.0
            J[dead, dead] = 1.0
        return J

    def _jacobian(self, x=None, Y=None):
        Y = self.Y if Y is None else Y
        x = self.xb() if x is None else x
        V, Q = self.unpack(x)
        S = self.S.real + 1j * Q
        nsb, nv = self.nsb, self.nv
        Ys = Y[nsb][:, nsb].toarray() if sp.issparse(Y) else Y[np.ix_(nsb, nsb)]
        G, B = Ys.real, Ys.imag
        J = np.zeros((self.nvar, self.nvar))
        J[:nv, :nv], J[:nv, nv:2 * nv] = G, -B
        J[nv:2 * nv, :nv], J[nv:2 * nv, nv:2 * nv] = B, G
        w = np.conj(V[nsb])
        a = -np.conj(S[nsb]) / w ** 2               # d iota / d e
        bb = 1j * np.conj(S[nsb]) / w ** 2          # d iota / d f
        idx = np.arange(nv)
        J[idx, idx] -= a.real
        J[idx, nv + idx] -= bb.real
        J[nv + idx, idx] -= a.imag
        J[nv + idx, nv + idx] -= bb.imag
        for n, i in enumerate(self.pv):
            r = self.ie[int(i)]
            dq = -1j / np.conj(V[i])                # d iota / d Q
            J[r, 2 * nv + n] -= dq.real
            J[nv + r, 2 * nv + n] -= dq.imag
            J[2 * nv + n, r] = 2 * V[i].real
            J[2 * nv + n, nv + r] = 2 * V[i].imag
        return J

    def newton(self, x0, Y, tol=1e-10, maxit=30, dead=None):
        """Newton on the exact equations. ``tol`` is raised to the evaluation floor
        ``64 u max(|Y||V|)`` of the current residual (plan C.8, M4), which on systems with large
        admittances lies above 1e-12; a fixed tolerance would then never be met."""
        x = x0.copy()
        V0, _ = self.unpack(x)
        tol = max(tol, 64 * 2.0 ** -53 * float(np.max(abs(Y) @ np.abs(V0))))
        for it in range(maxit):
            Fx = self.F(x, Y, dead)
            if np.max(np.abs(Fx)) < tol:
                return x, True
            try:
                x = x - np.linalg.solve(self.jacobian(x, Y, dead), Fx)
            except np.linalg.LinAlgError:
                return x, False
            if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > 50:
                return x, False
        return x, np.max(np.abs(self.F(x, Y, dead))) < tol

    # ------------------------------------------------------------------ branch terms
    def _branch_terms(self):
        """``Y - Y_-o = T M4 T^T`` on the terminals; SVD gives ``U Sigma V^T`` and ``z``.

        ``M4`` is the exact real form of the model stamp. ``rep[o]`` bounds
        ``|M4 - U Sigma V^T|`` (SVD error, rank truncation) on the terminal variables.
        """
        c = self.c
        nl, nv, nb = c.nl, self.nv, c.nb
        R = 4
        self.U = np.zeros((nl, self.nvar, R))
        self.Vt = np.zeros((nl, self.nvar, R))
        self.sig = np.ones((nl, R))
        self.z = np.zeros((nl, R))
        self.rank = np.zeros(nl, int)
        self.tv = -np.ones((nl, 4), int)                                  # variable of (e_f, e_t, f_f, f_t)
        self.Uloc = np.zeros((nl, 4, R))
        self.Vloc = np.zeros((nl, 4, R))
        self.rep = np.zeros((nl, 4, 4))
        xfull = np.r_[self.V.real, self.V.imag]
        self._bM4 = []
        for o in range(nl):
            T = [int(c.f[o]), int(c.t[o])]
            d2 = self.st[o]
            M4 = np.block([[d2.real, -d2.imag], [d2.imag, d2.real]])     # (e_T, f_T) -> (Ire_T, Iim_T)
            self._bM4.append(M4)
            P, s_, Qt = np.linalg.svd(M4)
            keep = s_ > 1e-10 * s_.max()
            P, s_, Qt = P[:, keep], s_[keep], Qt[keep]
            term = [T[0], T[1], nb + T[0], nb + T[1]]
            for a_, bus in enumerate(T):
                if bus != c.ref:
                    self.tv[o, a_] = self.ie[bus]
                    self.tv[o, 2 + a_] = nv + self.ie[bus]
            m = self.tv[o] >= 0
            r = int(keep.sum())
            self.Uloc[o][m, :r] = P[m]
            self.Vloc[o][m, :r] = Qt.T[m]
            self.U[o][self.tv[o][m], :r] = P[m]
            self.Vt[o][self.tv[o][m], :r] = Qt.T[m]
            self.sig[o, :r] = s_
            self.z[o, :r] = Qt @ xfull[term]
            self.rank[o] = r
            err = np.abs(M4 - (P * s_) @ Qt) + gamma(8) * (np.abs(P) * s_) @ np.abs(Qt)
            self.rep[o] = up(err, 8) * (m[:, None] & m[None, :])
        self._btv = self.tv.copy()
        self._low_rank_tables()

    def _low_rank_tables(self):
        """``A^-1 U``, ``V^T A^-1``, ``K_oo`` and its two-sided normalization, for every element."""
        nl, R = self.U.shape[0], self.U.shape[2]
        idx = np.maximum(self.tv, 0)
        AU = np.empty((nl, self.nvar, R))
        VA = np.empty((nl, R, self.nvar))
        for a_ in range(0, nl, 256):
            s_ = slice(a_, a_ + 256)
            AU[s_] = np.einsum("ick,ckr->cir", self.Ainv[:, idx[s_]], self.Uloc[s_])
            VA[s_] = np.einsum("ckr,ckj->crj", self.Vloc[s_], self.Ainv[idx[s_], :])
        # K_oo and two-sided normalization (pad unused ranks with identity)
        self.AU, self.VA = AU, VA
        Koo = np.zeros((nl, R, R))
        for o in range(nl):
            r = self.rank[o]
            Koo[o] = np.eye(R)
            Koo[o, :r, :r] = np.diag(1 / self.sig[o, :r]) - self.Vt[o, :, :r].T @ AU[o, :, :r]
        self.Koo = Koo
        self.DL, self.DR, self.Om = two_sided(Koo)
        for o in range(nl):                                               # zero the padding
            r = self.rank[o]
            for M in (self.DL, self.DR):
                M[o, r:, :] = 0
                M[o, :, r:] = 0

    # ------------------------------------------------------------------ zones (N2.3)
    def dead_vars(self, dead):
        """Variables (e, f, and Q at a PV bus) of the buses ``dead``."""
        nv = self.nv
        pvpos = {int(i): k for k, i in enumerate(self.pv)}
        out = []
        for i in dead:
            out += [self.ie[int(i)], nv + self.ie[int(i)]] + ([2 * nv + pvpos[int(i)]] if int(i) in pvpos else [])
        return np.array(out, int)

    def outage(self, O):
        """``(branches, dead buses)`` of the simultaneous outage of the elements ``O``. A bus is dead when every
        branch at it is out. The reference bus is listed as dead too when isolated (such an outage islands the
        reference and is not a valid contingency of this model)."""
        br = sorted({int(b) for o in np.atleast_1d(O) for b in self.el_br[int(o)] if b >= 0})
        c = self.c
        deg = np.bincount(np.r_[c.f, c.t], minlength=c.nb)
        inc = np.bincount(np.r_[np.asarray(c.f)[br], np.asarray(c.t)[br]], minlength=c.nb) if br \
            else np.zeros(c.nb, int)
        return tuple(br), tuple(int(i) for i in range(c.nb) if deg[i] > 0 and inc[i] == deg[i])

    def model(self, O):
        """``(Y_c, dY, dead variables)`` of the outage of the elements ``O`` (:meth:`ypair`, :meth:`dead_vars`)."""
        br, dead = self.outage(O)
        assert self.c.ref not in dead, "the outage isolates the reference bus"
        Ys, dYp = self.ypair(br, branches=True)
        return Ys, dYp, self.dead_vars(dead)

    def additive(self, k, j):
        """Whether ``A - A_{kj} = (A - A_k) + (A - A_j)``: disjoint branch sets and no bus that only the pair
        isolates. Then the low-rank tiers apply; otherwise only the Newton tier does."""
        bk = {int(b) for b in self.el_br[k] if b >= 0}
        bj = {int(b) for b in self.el_br[j] if b >= 0}
        return not (bk & bj) and set(self.outage((k, j))[1]) == set(self.el_dead[k]) | set(self.el_dead[j])

    def _zone_terms(self, elements):
        """Zone elements (as :meth:`p6bound.nonlinear.polar.Polar._zone_terms`, in current-injection form).

        Element ``e`` removes the branch set ``B``; on the buses it isolates (*dead*) the equations become
        ``x_i = x_b,i`` (``e``, ``f``, and ``Q`` at a PV bus), so the Jacobian stays nonsingular and the bus's load or
        generation is lost. ``A - A_{-e}`` lives on the zone's variables: the branches' stamps ``M4`` summed on live
        rows, and on a dead row the base row minus the unit row. Its truncated SVD gives ``U Sigma V^T`` (rank at
        most the number of zone variables). ``rep`` bounds the SVD residual, the summation rounding and, on dead
        rows, the error ``dA`` of the computed base Jacobian, whose rows are used in place of the model's. The
        remainder ``g`` is identically zero on dead rows (:meth:`_certify`)."""
        c, n, nv = self.c, self.nvar, self.nv
        els = [tuple(int(x) for x in np.atleast_1d(e)) for e in elements]
        ne = len(els)
        deg = np.bincount(np.r_[c.f, c.t], minlength=c.nb)
        A = self.A
        dA0 = self.dA(self.xb(), self.dY).toarray()
        pvset = {int(i) for i in self.pv}
        info = []
        for B in els:
            f, t = np.asarray(c.f)[list(B)], np.asarray(c.t)[list(B)]
            buses = [int(i) for i in np.unique(np.r_[f, t])]
            inc = np.bincount(np.r_[f, t], minlength=c.nb)
            # the reference keeps its equations (an element isolating it is not a valid contingency, zones.Sections)
            dead = [i for i in buses if inc[i] == deg[i] and i != c.ref]
            idx = []
            for i in buses:
                if i == c.ref:
                    continue
                idx += [self.ie[i], nv + self.ie[i]] + ([self.iq[i]] if (i in pvset and i in dead) else [])
            idx = np.array(idx, int)
            loc = {int(v): a for a, v in enumerate(idx)}
            L = np.zeros((len(idx), len(idx)))
            La = np.zeros_like(L)
            for o in B:
                tv, M4 = self._btv[o], self._bM4[o]
                for a in range(4):
                    if tv[a] < 0:
                        continue
                    for b in range(4):
                        if tv[b] >= 0:
                            L[loc[int(tv[a])], loc[int(tv[b])]] += M4[a, b]
                            La[loc[int(tv[a])], loc[int(tv[b])]] += abs(M4[a, b])
            extra = np.zeros_like(L)
            out = np.setdiff1d(np.arange(n), idx)
            for r in self.dead_vars(dead):
                assert not np.any(A[r, out]) and not np.any(dA0[r, out]), "a dead row reaches outside its zone"
                L[loc[int(r)]] = A[r, idx]
                L[loc[int(r)], loc[int(r)]] -= 1.0
                La[loc[int(r)]] = 0.0
                extra[loc[int(r)]] = dA0[r, idx]
            P, sv, Qt = np.linalg.svd(L)
            keep = sv > 1e-10 * max(sv.max(), 1e-300)
            Pk, sk, Qk = P[:, keep], sv[keep], Qt[keep]
            err = (np.abs(L - (Pk * sk) @ Qk) + gamma(8 + len(idx)) * (np.abs(Pk) * sk) @ np.abs(Qk)
                   + gamma(len(B) + 1) * La + extra)
            info.append(dict(dead=dead, idx=idx, P=Pk, s=sk, Q=Qk, r=int(keep.sum()), rep=up(err, 8)))
        R = max(4, max(x["r"] for x in info))
        Lm = max(4, max(len(x["idx"]) for x in info))
        self.ne, self.R, self.Lmax = ne, R, Lm
        self.el_br = -np.ones((ne, max(len(B) for B in els)), int)
        for e, B in enumerate(els):
            self.el_br[e, :len(B)] = B
        self.el_dead = [tuple(x["dead"]) for x in info]
        self.U = np.zeros((ne, n, R))
        self.Vt = np.zeros((ne, n, R))
        self.sig = np.ones((ne, R))
        self.z = np.full((ne, R), np.nan)               # pair_delta (Theorem C2) is for branch elements only
        self.rank = np.zeros(ne, int)
        self.tv = -np.ones((ne, Lm), int)
        self.Uloc = np.zeros((ne, Lm, R))
        self.Vloc = np.zeros((ne, Lm, R))
        self.rep = np.zeros((ne, Lm, Lm))
        for e, x in enumerate(info):
            m, r_ = len(x["idx"]), x["r"]
            self.tv[e, :m] = x["idx"]
            self.U[e][x["idx"], :r_] = x["P"]
            self.Vt[e][x["idx"], :r_] = x["Q"].T
            self.Uloc[e, :m, :r_] = x["P"]
            self.Vloc[e, :m, :r_] = x["Q"].T
            self.sig[e, :r_] = x["s"]
            self.rank[e] = r_
            self.rep[e, :m, :m] = x["rep"]
        self._low_rank_tables()

    # ------------------------------------------------------------------ pair algebra
    def pair_K(self, K, J):
        R = self.R
        n = len(K)
        M = np.zeros((n, 2 * R, 2 * R))
        M[:, :R, :R] = self.Koo[K]
        M[:, R:, R:] = self.Koo[J]
        M[:, :R, R:] = -np.einsum("nri,nis->nrs", self.VA[K], self.U[J])
        M[:, R:, :R] = -np.einsum("nri,nis->nrs", self.VA[J], self.U[K])
        return M

    def pair_delta(self, K, J, chunk=2000):
        """Linear (CIM) prediction ``delta^L`` for pairs ``(K[n], J[n])``. Also returns ``K_O``."""
        if len(K) > chunk:
            parts = [self.pair_delta(K[a:a + chunk], J[a:a + chunk]) for a in range(0, len(K), chunk)]
            return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        M = self.pair_K(K, J)
        z = np.concatenate([self.z[K], self.z[J]], 1)
        y = np.linalg.solve(M, z[:, :, None])[:, :, 0]
        X = np.concatenate([self.AU[K], self.AU[J]], 2)
        return np.einsum("nir,nr->ni", X, y), M

    def coupling(self, K, J, chunk=5000):
        """Two-sided coupling ``c = max(|G_kj|, |G_jk|)`` (Theorem C1)."""
        if len(K) > chunk:
            return np.concatenate([self.coupling(K[a:a + chunk], J[a:a + chunk]) for a in range(0, len(K), chunk)])
        Xkj = np.einsum("nri,nis->nrs", self.VA[K], self.U[J])
        Xjk = np.einsum("nri,nis->nrs", self.VA[J], self.U[K])
        Gkj = -self.DL[K] @ Xkj @ self.DR[J]
        Gjk = -self.DL[J] @ Xjk @ self.DR[K]
        return np.maximum(np.linalg.norm(Gkj, 2, axis=(1, 2)), np.linalg.norm(Gjk, 2, axis=(1, 2)))

    def vm(self, x):
        V, _ = self.unpack(x)
        return np.abs(V)

    # ------------------------------------------------------------------ model data and rounding (C.8)
    def ypair(self, O, branches=False):
        """Model admittance after outage set ``O`` (computed, sparse) and a bound on its error.

        The model is ``Y_model - sum_{o in O} T_o st_o T_o^T`` exactly (plan C.8); the
        computed matrix differs by ``dY`` plus the rounding of the subtraction.
        """
        nb = self.c.nb
        r, c_, v, va = [], [], [], []
        O = O if branches else self.outage(O)[0]
        for o in O:
            T = [int(self.c.f[o]), int(self.c.t[o])]
            for a in range(2):
                for b in range(2):
                    r.append(T[a]); c_.append(T[b]); v.append(self.st[o, a, b]); va.append(abs(self.st[o, a, b]))
        D = sp.csr_matrix((v, (r, c_)), shape=(nb, nb))
        Da = sp.csr_matrix((va, (r, c_)), shape=(nb, nb))
        Ys = (self.Ysp - D).tocsr()
        mask = sp.csr_matrix((np.ones(len(r)), (r, c_)), shape=(nb, nb))
        mask.data[:] = 1.0
        dYp = (self.dY + gamma(len(O) + 2) * (abs(self.Ysp).multiply(mask) + Da)).tocsr()
        return Ys, dYp

    def _realabs(self, D):
        """Real-form bound ``[[D, D], [D, D]]`` of a complex entrywise bound, on the variables."""
        Ds = sp.csr_matrix(D)[self.nsb][:, self.nsb]
        Z = sp.csr_matrix((self.nv, len(self.pv)))
        top = sp.hstack([Ds, Ds, Z])
        return sp.vstack([top, top, sp.csr_matrix((len(self.pv), self.nvar))]).tocsr()

    def dA(self, x, dYp):
        """Bound on ``|jacobian(x, Y_c) - (Y_model,p - g'(x))|`` (real form)."""
        V, Q = self.unpack(x)
        nv = self.nv
        S = self.S.real + 1j * Q
        Vn = np.abs(V[self.nsb])
        g = gamma(10) * (np.abs(S[self.nsb]) / Vn ** 2 + np.abs(np.diag(self.Y)[self.nsb]))
        p = np.arange(nv)
        r = [p, p, nv + p, nv + p]
        c_ = [p, nv + p, p, nv + p]
        v = [g, g, g, g]
        for n, i in enumerate(self.pv):
            k = self.ie[int(i)]
            gq = gamma(6) / abs(V[i])
            r.append(np.array([k, nv + k])); c_.append(np.array([2 * nv + n] * 2)); v.append(np.array([gq, gq]))
        G = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c_))), shape=(self.nvar, self.nvar))
        return (G + self._realabs(dYp)).tocsr()

    def dPhi(self, x, Ys, dYp, dead=None):
        """Componentwise bound on ``|fl(F(x, Ys)) - F_model(x)|`` (on ``dead`` rows, of ``fl(x - x_b)``)."""
        V, Q = self.unpack(x)
        S = self.S.real + 1j * Q
        aV = np.abs(V)
        cur = self.gc * (abs(Ys) @ aV + np.abs(S) / aV) + dYp @ aV
        cur = cur[self.nsb]
        cv = gamma(4) * (aV[self.pv] ** 2 + np.abs(self.V[self.pv]) ** 2)
        out = up(np.r_[cur, cur, cv], 8)
        if dead is not None and len(dead):
            out[dead] = up(gamma(1) * (np.abs(x[dead]) + np.abs(self.xb()[dead])), 2)
        return out

    def pair_defect(self, O, Zp, P, parent=None, base_x=None):
        """Lemma R2 for ``Zp = Z + X P W`` of outage set ``O`` (``parent`` defaults to the base)."""
        parent = self.base if parent is None else parent
        U = np.concatenate([self.U[o] for o in O], 1)
        V = np.concatenate([self.Vt[o] for o in O], 1)
        if parent is self.base:
            X = np.concatenate([self.AU[o] for o in O], 1)
            W = np.concatenate([self.VA[o] for o in O], 0)
        else:
            X, W = base_x
        S = np.diag(np.concatenate([self.sig[o] for o in O]))
        rr, cc, vv = [], [], []
        Lm = self.Lmax
        for o in O:
            for a in range(Lm):
                for b in range(Lm):
                    if self.rep[o, a, b] > 0:
                        rr.append(self.tv[o, a]); cc.append(self.tv[o, b]); vv.append(self.rep[o, a, b])
        rep = sp.csr_matrix((vv, (rr, cc)), shape=(self.nvar, self.nvar))
        return WoodburyDefect(parent, Zp, U, S, V, X, P, W, kX=Lm, kW=Lm, kV=Lm, rep=rep)

    # ------------------------------------------------------------------ Theorem C2
    def enclose(self, K, J, delta, M, iters=200, power=30):
        """Componentwise enclosure of the AC pair solution (Theorem C2).

        ``delta`` and ``M`` come from :meth:`pair_delta`. Write ``x = x_b + delta + eps``.
        The remainder is bus-local and measured from ``x_b``, so with ``t = a + rho``
        (``a`` the group norms of ``delta``) and ``|V| >= |V_b| - t_V`` on the box:

        * current rows: ``|R^I_i| <= |S|_max t_V^2 / |V|^3 + t_V t_Q / |V|^2``,
        * PV magnitude rows: ``|R^C_i| = |dV_i|^2 <= t_V^2``.

        ``rho`` is the minimal solution of ``rho = G_p r(a + rho)``, found by monotone
        iteration from 0, with ``G_p`` the block norms of ``A_p^-1``. The map is a
        contraction when the spectral radius of ``G_p N`` is below one; ``N`` is the
        Jacobian majorant of ``R``, and the radius is bounded by Collatz-Wielandt.

        Returns ``ok`` (bool per pair) and ``rho`` (n_pairs x groups, V groups first): on
        success the AC solution exists, is unique in the box, and every bus has
        ``| |V_i^AC| - |V_b,i + delta_i| | <= rho_Vi``.
        """
        nv, npv = self.nv, len(self.pv)
        ng = nv + npv
        n = len(K)
        X = np.concatenate([self.AU[K], self.AU[J]], 2)
        W = np.concatenate([self.VA[K], self.VA[J]], 1)
        Ap = self.Ainv[None] + np.einsum("nir,nrs,nsj->nij", X, np.linalg.inv(M), W)
        e, fq, q = np.arange(nv), nv + np.arange(nv), 2 * nv + np.arange(npv)
        Gm = np.zeros((n, ng, ng))
        blk = np.empty((n, nv, nv, 2, 2))
        blk[..., 0, 0] = Ap[:, e][:, :, e]
        blk[..., 0, 1] = Ap[:, e][:, :, fq]
        blk[..., 1, 0] = Ap[:, fq][:, :, e]
        blk[..., 1, 1] = Ap[:, fq][:, :, fq]
        Gm[:, :nv, :nv] = block_norm2(blk)
        Gm[:, :nv, nv:] = np.hypot(Ap[:, e][:, :, q], Ap[:, fq][:, :, q])
        Gm[:, nv:, :nv] = np.hypot(Ap[:, q][:, :, e], Ap[:, q][:, :, fq])
        Gm[:, nv:, nv:] = np.abs(Ap[:, q][:, :, q])
        a = np.concatenate([np.hypot(delta[:, e], delta[:, fq]), np.abs(delta[:, q])], 1)
        Vb = np.abs(self.V[self.nsb])
        pvpos = np.array([self.ie[int(i)] for i in self.pv], int)
        Sabs = np.abs(self.S[self.nsb])
        Ppv, Qpv = self.S.real[self.pv], np.abs(self.S.imag[self.pv])

        def parts(t):
            tV, tQ = t[:, :nv], t[:, nv:]
            vlo = Vb[None] - tV
            bad = np.any(vlo <= 1e-3, 1)
            vlo = np.maximum(vlo, 1e-3)
            Sm = np.repeat(Sabs[None], n, 0)
            Sm[:, pvpos] = np.hypot(Ppv[None], Qpv[None] + tQ)
            tQb = np.zeros_like(tV)
            tQb[:, pvpos] = tQ
            rI = Sm * tV ** 2 / vlo ** 3 + tV * tQb / vlo ** 2
            rC = tV[:, pvpos] ** 2
            # Jacobian majorant N (eq groups x var groups), block-diagonal by bus
            nIV = 2 * Sm * tV / vlo ** 3 + tQb / vlo ** 2
            nIQ = tV[:, pvpos] / vlo[:, pvpos] ** 2
            nCV = 2 * tV[:, pvpos]
            return np.concatenate([rI, rC], 1), (nIV, nIQ, nCV), bad

        rho = np.zeros((n, ng))
        conv = np.zeros(n, bool)
        for _ in range(iters):
            r, _, bad = parts(a + rho)
            new = np.einsum("nij,nj->ni", Gm, r)
            conv = np.all(np.abs(new - rho) <= 1e-12 + 1e-9 * new, 1)
            rho = new
            if np.all(conv | bad | ~np.isfinite(rho).all(1)):
                break
        r, (nIV, nIQ, nCV), bad = parts(a + rho)
        ok = conv & ~bad & np.isfinite(rho).all(1)
        # Collatz-Wielandt bound on the spectral radius of G N
        w = np.ones((n, ng))
        for _ in range(power):
            Nw = np.zeros((n, ng))
            Nw[:, :nv] = nIV * w[:, :nv]
            Nw[:, pvpos] += nIQ * w[:, nv:]
            Nw[:, nv:] = nCV * w[:, pvpos]
            Mw = np.einsum("nij,nj->ni", Gm, Nw)
            w = Mw / np.maximum(Mw.max(1, keepdims=True), 1e-300) + 1e-12
        Nw = np.zeros((n, ng))
        Nw[:, :nv] = nIV * w[:, :nv]
        Nw[:, pvpos] += nIQ * w[:, nv:]
        Nw[:, nv:] = nCV * w[:, pvpos]
        Mw = np.einsum("nij,nj->ni", Gm, Nw)
        spec = np.max(Mw / w, 1)
        ok &= spec < 1
        return ok, rho, spec

    # ------------------------------------------------------------------ Theorem C2'
    def _apply_inv(self, K, J, Minv, r):
        """``A_p^-1 r`` for a batch, by Woodbury (no factorization of A_p)."""
        y = r @ self.Ainv.T
        X = np.concatenate([self.AU[K], self.AU[J]], 2)
        W = np.concatenate([self.VA[K], self.VA[J]], 1)
        return y + np.einsum("nir,nrs,ns->ni", X, Minv, np.einsum("nsj,nj->ns", W, r))

    @_quiet
    def enclose_chord(self, K, J, steps=6, iters=200):
        """Chord-iteration enclosure (Theorem C2').

        ``x^(m+1) = x^(m) - A_p^-1 F_p(x^(m))`` with the fixed pair matrix ``A_p`` (Woodbury
        only). On the box ``|x - x^(m)| <= rho`` (groupwise) the chord map ``T`` has
        componentwise Lipschitz matrix ``G_p N(t)``, ``t = |x^(m) - x_b| + rho``, because
        ``T'(y) = A_p^-1 (g'(y) - g'(x_b))``. If ``rho >= s + G_p N(t) rho`` with ``s`` the
        groupwise last step, and the spectral radius of ``G_p N(t)`` is below one, then
        ``T`` maps the box into itself and contracts, so the AC solution exists in the box
        and is unique there.

        Returns ``ok``, the final iterate ``x`` (n x nvar) and ``rho`` (n x groups).
        """
        nv, npv = self.nv, len(self.pv)
        ng = nv + npv
        n = len(K)
        delta, M = self.pair_delta(K, J)
        Minv = np.linalg.inv(M)
        xb = self.xb()
        Ys = [self.c.ybus((int(k), int(j)))[0] for k, j in zip(K, J)]
        x = xb[None] + delta
        prev = x.copy()
        for _ in range(steps):
            F = np.array([self.F(x[i], Ys[i]) for i in range(n)])
            if np.all(np.abs(F).max(1) < 1e-13):
                break
            prev = x
            x = x - self._apply_inv(K, J, Minv, F)
            x = np.where(np.isfinite(x), x, prev)
        F = np.array([self.F(x[i], Ys[i]) for i in range(n)])
        step = self._apply_inv(K, J, Minv, F)                     # next chord step from x
        e, fq, q = np.arange(nv), nv + np.arange(nv), 2 * nv + np.arange(npv)
        s = np.concatenate([np.hypot(step[:, e], step[:, fq]), np.abs(step[:, q])], 1)
        dev = x - xb[None]
        a = np.concatenate([np.hypot(dev[:, e], dev[:, fq]), np.abs(dev[:, q])], 1)
        Gm = self._block_inverse_norms(K, J, M)
        Vb = np.abs(self.V[self.nsb])
        pvpos = np.array([self.ie[int(i)] for i in self.pv], int)
        Sabs = np.abs(self.S[self.nsb])
        Ppv, Qpv = self.S.real[self.pv], np.abs(self.S.imag[self.pv])

        def Nmaj(t):
            tV, tQ = t[:, :nv], t[:, nv:]
            vlo = Vb[None] - tV
            bad = np.any(vlo <= 1e-3, 1)
            vlo = np.maximum(vlo, 1e-3)
            Sm = np.repeat(Sabs[None], n, 0)
            Sm[:, pvpos] = np.hypot(Ppv[None], Qpv[None] + tQ)
            tQb = np.zeros_like(tV)
            tQb[:, pvpos] = tQ
            return (2 * Sm * tV / vlo ** 3 + tQb / vlo ** 2, tV[:, pvpos] / vlo[:, pvpos] ** 2,
                    2 * tV[:, pvpos]), bad

        def Napply(parts, w):
            nIV, nIQ, nCV = parts
            Nw = np.zeros_like(w)
            Nw[:, :nv] = nIV * w[:, :nv]
            Nw[:, pvpos] += nIQ * w[:, nv:]
            Nw[:, nv:] = nCV * w[:, pvpos]
            return np.einsum("nij,nj->ni", Gm, Nw)

        rho = s.copy()
        conv = np.zeros(n, bool)
        for _ in range(iters):
            parts, bad = Nmaj(a + rho)
            new = s + Napply(parts, rho)
            conv = np.all(np.abs(new - rho) <= 1e-13 + 1e-9 * new, 1)
            rho = new
            if np.all(conv | bad | ~np.isfinite(rho).all(1)):
                break
        # Inflate along a Perron-type vector w (N w <= q w, q < 1): rho' = rho + eta w gives
        # s + N rho' = rho + eta N w <= rho + q eta w < rho', robust to rounding.
        parts, bad = Nmaj(a + rho)
        w = np.ones((n, ng))
        for _ in range(40):
            Mw = Napply(parts, w)
            w = Mw / np.maximum(Mw.max(1, keepdims=True), 1e-300) + 1e-3
        eta = np.maximum(1e-10, 0.5 * rho.max(1, keepdims=True))
        rho2 = rho + eta * w
        parts, bad = Nmaj(a + rho2)
        Nw = Napply(parts, w)
        spec = np.max(Nw / w, 1)
        selfmap = np.all(s + Napply(parts, rho2) <= rho2, 1)
        ok = selfmap & ~bad & np.isfinite(rho2).all(1) & (spec < 1)
        rho = rho2
        return ok, x, rho, spec

    # ------------------------------------------------------------------ Theorem C2''
    def _pair_inverse(self, K, J, M, with_P=False):
        """Dense ``A_p^-1`` for a batch, by Woodbury from ``A^-1`` (``Ainv + X inv(M) W``)."""
        X = np.concatenate([self.AU[K], self.AU[J]], 2)
        W = np.concatenate([self.VA[K], self.VA[J]], 1)
        P = np.linalg.inv(M)
        Ap = self.Ainv[None] + np.einsum("nir,nrs,nsj->nij", X, P, W)
        return (Ap, P) if with_P else Ap

    def _local_index(self, buses):
        """Variable indices (e, f, and Q if PV) of the non-slack buses at positions ``buses``."""
        nv = self.nv
        pvpos = {self.ie[int(i)]: n for n, i in enumerate(self.pv)}
        idx = []
        for p in buses:
            idx += [p, nv + p] + ([2 * nv + pvpos[p]] if p in pvpos else [])
        return np.array(idx, int)

    @_quiet
    def enclose_refresh(self, K, J, nref=8, rounds=4, steps=8, iters=200, steps0=None, rigorous=None):
        """Chord enclosure with a bus-local low-rank refresh of the chord matrix (Theorem C2'').

        ``g'`` is bus-local, so moving the reference point from ``x_b`` to ``x_r`` (equal to
        ``x_b`` except at a bus set ``B``, where it equals the current iterate) changes the
        chord matrix only on the rows and columns of ``B``:
        ``A_r = A_p + (J(x_r) - J(x_b))``, a rank ``<= 3|B|`` update applied by Woodbury on
        ``A_p^-1``. The chord map ``T = x - A_r^-1 Phi_p`` has ``T'(y) = A_r^-1 (g'(y) - g'(x_r))``,
        so the enclosure of Theorem C2' holds unchanged with ``G_p`` replaced by the block
        norms of ``A_r^-1`` and ``t`` measured from ``x_r``. ``B`` is chosen greedily: the buses
        with the largest column contributions ``(G 1)^T N(t)`` to the Lipschitz matrix; its size
        starts at ``nref`` and doubles each round for the pairs still not enclosed. Round 0 is
        Theorem C2' itself (``steps0`` chord steps, default ``steps``).

        Returns ``ok``, ``x``, ``rho``, ``spec`` like :meth:`enclose_chord`, and ``used``, the
        refresh size at which each pair was enclosed (0: none needed, -1: not enclosed).
        """
        rigorous = self.rigorous if rigorous is None else rigorous
        K, J = np.asarray(K), np.asarray(J)
        M = self.pair_K(K, J)
        Ap, P = self._pair_inverse(K, J, M, with_P=True)
        mods = [self.model((int(k), int(j))) for k, j in zip(K, J)]
        defs = [self.pair_defect((int(k), int(j)), Ap[i], P[i]) for i, (k, j) in enumerate(zip(K, J))] \
            if rigorous else None
        return self._refresh_loop(Ap, self.xb(), mods, nref, rounds, steps, defs, steps0)

    def post_base(self, k, tol=1e-13):
        """Post-``k`` AC solution ``x_k`` (from ``x_b``), ``A_k^-1``, convergence, ``A_k`` and its error bound."""
        Yk, dYk, dk = self.model((int(k),))
        xk, conv = self.newton(self.xb(), Yk, tol=tol, dead=dk)
        Jk = self.jacobian(xk, Yk, dk)
        return xk, np.linalg.inv(Jk), conv, Jk, self.dA(xk, dYk)

    @_quiet
    def enclose_post(self, k, J, base=None, nref=8, rounds=4, steps=8, rigorous=None):
        """Theorem C2'' from the post-``k`` reference point (pairs ``(k, J[n])``).

        Theorem C2' holds for any reference ``x_r`` with chord matrix ``Y_p - g'(x_r)``. With
        ``x_r = x_k``, the AC solution after outage ``k`` alone, the chord matrix is
        ``A_k - U_j Sigma_j V_j^T``: one factorization per element ``k`` and a rank ``<= 4``
        Woodbury term per partner ``j``. The branch terms do not depend on the base point
        (admittance stamps are additive), so ``U_j``, ``Sigma_j``, ``V_j`` are reused.
        """
        rigorous = self.rigorous if rigorous is None else rigorous
        xk, Akinv, conv, Jk, dAk = self.post_base(k) if base is None else base
        J = np.asarray(J)
        n = len(J)
        if not conv:
            self.last_eps = np.full(n, np.nan)
            return (np.zeros(n, bool), np.repeat(xk[None], n, 0), np.full((n, self.nv + len(self.pv)), np.inf),
                    np.full(n, np.inf), np.full(n, -1))
        Ap = np.empty((n,) + Akinv.shape)
        defs = [] if rigorous else None
        basek = DenseDefect(Akinv, Jk, dAk) if rigorous else None
        for i, j in enumerate(J):
            Uj, Vj = self.U[j], self.Vt[j]
            AU, VA = Akinv @ Uj, Vj.T @ Akinv
            Mj = np.diag(1 / self.sig[j]) - Vj.T @ AU
            Pj = np.linalg.inv(Mj)
            Ap[i] = Akinv + AU @ Pj @ VA
            if rigorous:
                defs.append(self.pair_defect((int(j),), Ap[i], Pj, parent=basek, base_x=(AU, VA)))
        mods = [self.model((int(k), int(j))) for j in J]
        return self._refresh_loop(Ap, xk, mods, nref, rounds, steps, defs)

    @_quiet
    def enclose_newton(self, K, J, tol=1e-12, rigorous=None):
        """Last tier: Newton iterate and the full refresh (one factorization per pair).

        This is Theorem C2' with ``x_r`` the Newton iterate itself, i.e. a Krawczyk-type
        enclosure at the solution. It is the expensive path, kept for the few pairs the
        low-rank tiers leave.
        """
        rigorous = self.rigorous if rigorous is None else rigorous
        n = len(K)
        ok = np.zeros(n, bool)
        X = np.repeat(self.xb()[None], n, 0)
        rho = np.full((n, self.nv + len(self.pv)), np.inf)
        eps = np.full(n, np.nan)
        for i, (k, j) in enumerate(zip(K, J)):
            br, dead = self.outage((int(k), int(j)))
            if self.c.ref in dead:
                continue
            Y, dYp, dv = self.model((int(k), int(j)))
            x, conv = self.newton(self.xb(), Y, tol=tol, dead=dv)
            if not conv:
                continue
            Jx = self.jacobian(x, Y, dv)
            Z = np.linalg.inv(Jx)
            d = [DenseDefect(Z, Jx, self.dA(x, dYp))] if rigorous else None
            res = self._certify(x[None], x[None], Z[None], [(Y, dYp, dv)], d)
            ok[i], X[i], rho[i] = res[0][0], res[1][0], res[2][0]
            eps[i] = self.last_eps[0]
        self.last_eps = eps
        return ok, X, rho

    @_quiet
    def enclose_tiers(self, K, J, steps0=40, nref=8, rounds=4, steps=8, rigorous=None, chunk=None):
        """All tiers of plan C.5 for a batch of pairs: C2', C2'' refresh, post-k, Newton.

        Returns ``ok``, ``tier`` (0 C2', 1 refresh, 2 post-k, 3 Newton, -1 none), ``x``,
        ``rho`` and ``eps`` (the inverse defect bound used by the enclosing tier).
        """
        rigorous = self.rigorous if rigorous is None else rigorous
        K, J = np.asarray(K), np.asarray(J)
        n = len(K)
        if chunk is None:
            chunk = max(1, min(200, int(2e8 / (self.nvar ** 2 * 8))))
        ok = np.zeros(n, bool)
        tier = np.full(n, -1)
        X = np.repeat(self.xb()[None], n, 0)
        rho = np.full((n, self.nv + len(self.pv)), np.inf)
        eps = np.full(n, np.nan)
        # N2.3: a pair that isolates a bus neither element isolates alone is not a sum of the two low-rank terms
        lr = np.flatnonzero([self.additive(int(k), int(j)) for k, j in zip(K, J)]) if self.ne != self.c.nl \
            or any(self.el_dead) else np.arange(n)
        for a in range(0, len(lr), chunk):
            s_ = lr[a:a + chunk]
            o, x, r, _, used = self.enclose_refresh(K[s_], J[s_], nref, rounds, steps, steps0=steps0,
                                                    rigorous=rigorous)
            ok[s_], X[s_], rho[s_] = o, x, r
            tier[s_] = np.where(o, np.where(used == 0, 0, 1), -1)
            eps[s_] = self.last_eps
        left = np.setdiff1d(lr, np.flatnonzero(ok))
        # the post-k base is the element of the pair with the larger single-outage deviation
        bases = {int(e): self.post_base(e) for e in np.unique(np.r_[K[left], J[left]])}
        size = {e: (np.abs(b[0] - self.xb()).max() if b[2] else -np.inf) for e, b in bases.items()}
        first = np.array([k if size[int(k)] >= size[int(j)] else j for k, j in zip(K[left], J[left])], int)
        other = np.where(first == K[left], J[left], K[left])
        for k in np.unique(first):
            sel = first == k
            idx, partners = left[sel], other[sel]
            for a in range(0, len(idx), chunk):
                ii, jj = idx[a:a + chunk], partners[a:a + chunk]
                o, x, r, _, _ = self.enclose_post(k, jj, base=bases[int(k)], nref=nref, rounds=rounds, steps=steps,
                                                  rigorous=rigorous)
                ok[ii[o]], X[ii[o]], rho[ii[o]], tier[ii[o]] = True, x[o], r[o], 2
                eps[ii[o]] = self.last_eps[o]
        left = np.flatnonzero(~ok)
        if len(left):
            o, x, r = self.enclose_newton(K[left], J[left], rigorous=rigorous)
            ok[left[o]], X[left[o]], rho[left[o]], tier[left[o]] = True, x[o], r[o], 3
            eps[left[o]] = self.last_eps[o]
        return ok, tier, X, rho, eps

    def _refresh_loop(self, Ap, x0, mods, nref, rounds, steps, defs=None, steps0=None):
        """Chord steps from reference ``x0`` with chord inverses ``Ap``, then refresh rounds.

        ``mods``: per pair ``(Y_c, dY)`` (computed model admittance and its error bound);
        ``defs``: per pair defect bound of ``Ap`` (rigorous mode) or ``None``.
        """
        n = len(Ap)
        Ys = [m[0] for m in mods]
        ds = [m[2] if len(m) > 2 else None for m in mods]
        Jb = self.jacobian(x0)
        x = x0[None] - np.einsum("nij,nj->ni", Ap, np.array([self.F(x0, Y, d) for Y, d in zip(Ys, ds)]))
        Ar = Ap.copy()
        cur = list(defs) if defs is not None else None
        xr = np.repeat(x0[None], n, 0)
        best = None
        used = np.full(n, -1)
        best_eps = np.full(n, np.nan)
        for rnd in range(rounds + 1):
            for _ in range(steps0 if (rnd == 0 and steps0) else steps):
                F = np.array([self.F(x[i], Ys[i], ds[i]) for i in range(n)])
                if np.all(np.abs(F).max(1) < 1e-13):
                    break
                xn = x - np.einsum("nij,nj->ni", Ar, F)
                x = np.where(np.isfinite(xn), xn, x)
            res = self._certify(x, xr, Ar, mods, cur)
            size = 0 if rnd == 0 else nref * 2 ** (rnd - 1)
            if best is None:
                best = res
                used[res[0]] = 0
                best_eps = self.last_eps.copy()
            else:
                upd = res[0] & ~best[0]
                used[upd] = size
                best_eps[upd] = self.last_eps[upd]
                best = tuple(np.where(upd.reshape((-1,) + (1,) * (b.ndim - 1)), r, b) for r, b in zip(res, best))
            if rnd == rounds or best[0].all():
                break
            # pick B from the column contributions to G N at the current box, and refresh
            score = res[4]
            for i in np.flatnonzero(~best[0]):
                B = np.argsort(score[i])[::-1][:nref * 2 ** rnd]
                idx = self._local_index(B)
                xr_i = x0.copy()
                xr_i[idx] = x[i, idx]
                Jr = self.jacobian(xr_i)
                D = (Jr - Jb)[np.ix_(idx, idx)]                    # bus-local, Y cancels
                if ds[i] is not None and len(ds[i]):
                    D[np.isin(idx, ds[i])] = 0.0                   # dead rows are x_i = x_b,i at every point
                # A_r = A_p + E D E^T: Z_r = Z + X P W, X = Z E, W = E^T Z, P = -(I + D E^T Z E)^-1 D
                ApE, EAp = Ap[i][:, idx], Ap[i][idx, :]
                C = np.eye(len(idx)) + D @ ApE[idx, :]
                Pi = -(np.linalg.inv(C) @ D)
                Ar[i] = Ap[i] + ApE @ (Pi @ EAp)
                xr[i] = xr_i
                if defs is not None:
                    E = np.zeros((self.nvar, len(idx)))
                    E[idx, np.arange(len(idx))] = 1.0
                    blk = gamma(12) * (np.abs(Jr) + np.abs(Jb))[np.ix_(idx, idx)]
                    rep = sp.csr_matrix((blk.ravel(), (np.repeat(idx, len(idx)), np.tile(idx, len(idx)))),
                                        shape=(self.nvar, self.nvar))
                    cur[i] = WoodburyDefect(defs[i], Ar[i], E, -D, E, ApE, Pi, EAp, kX=0, kW=0, kV=1, rep=rep)
        self.last_eps = best_eps
        return best[:4] + (used,)

    def _certify(self, x, xr, Ainv, mods, defs=None, iters=200):
        """Theorem C2' enclosure for iterate ``x``, reference ``xr`` and chord inverse ``Ainv``.

        With ``defs`` (rigorous mode, plan C.8) ``Ainv`` is any computed approximation of
        ``(Y_model,p - g'(x_r))^-1`` with the given defect bounds: by Lemma R1 the true inverse
        lies within ``eps/(1 - eps) 1 zhat^T`` of it, and the step bound covers the rounding in
        evaluating ``F``. Without ``defs`` the computed quantities are used as they are.
        """
        nv, npv = self.nv, len(self.pv)
        ng = nv + npv
        n = len(x)
        Ys = [m[0] if isinstance(m, tuple) else m for m in mods]
        ds = [m[2] if isinstance(m, tuple) and len(m) > 2 else None for m in mods]
        F = np.array([self.F(x[i], Ys[i], ds[i]) for i in range(n)])
        step = np.einsum("nij,nj->ni", Ainv, F)
        e, fq, q = np.arange(nv), nv + np.arange(nv), 2 * nv + np.arange(npv)
        Gm = self._group_norms(Ainv)
        if defs is not None:
            eps = np.array([d.eps() for d in defs])
            rr = inverse_radius(eps)
            aZ = np.abs(Ainv)
            zhat = aZ.max(1)
            dF = np.array([self.dPhi(x[i], mods[i][0], mods[i][1], ds[i]) for i in range(n)])
            aF = np.abs(F)
            stepb = (np.abs(step) + gamma(self.nvar) * np.einsum("nij,nj->ni", aZ, aF)
                     + np.einsum("nij,nj->ni", aZ, dF) + (rr * np.einsum("nj,nj->n", zhat, aF + dF))[:, None])
            stepb = up(stepb, self.nvar)
            s = up(np.concatenate([np.hypot(stepb[:, e], stepb[:, fq]), stepb[:, q]], 1), 4)
            zg = np.concatenate([np.hypot(zhat[:, e], zhat[:, fq]), zhat[:, q]], 1)
            Gm = up(Gm, 8) + (np.sqrt(2) * rr)[:, None, None] * zg[:, None, :]
        else:
            eps = np.zeros(n)
            s = np.concatenate([np.hypot(step[:, e], step[:, fq]), np.abs(step[:, q])], 1)
        self.last_eps = eps
        dev = x - xr
        a = up(np.concatenate([np.hypot(dev[:, e], dev[:, fq]), np.abs(dev[:, q])], 1), 4)
        Vr = np.abs(xr[:, e] + 1j * xr[:, fq])
        pvpos = np.array([self.ie[int(i)] for i in self.pv], int)
        P = self.S.real[self.nsb]
        Qr = np.repeat(self.S.imag[self.nsb][None], n, 0)
        Qr[:, pvpos] = xr[:, q]
        live = np.ones((n, nv))                          # the remainder is identically zero on dead rows
        for i, d in enumerate(ds):
            if d is not None and len(d):
                live[i, d[d < nv]] = 0.0

        def Nmaj(t):
            tV, tQ = t[:, :nv], t[:, nv:]
            vlo = Vr - tV
            bad = np.any(vlo <= 1e-3, 1)
            vlo = np.maximum(vlo, 1e-3) * (1 - 4e-16)
            Qm = np.abs(Qr)
            Qm[:, pvpos] += tQ
            Sm = np.hypot(P[None], Qm)
            tQb = np.zeros_like(tV)
            tQb[:, pvpos] = tQ
            return (live * up(2 * Sm * tV / vlo ** 3 + tQb / vlo ** 2, 8),
                    live[:, pvpos] * up(tV[:, pvpos] / vlo[:, pvpos] ** 2, 4), live[:, pvpos] * 2 * tV[:, pvpos]), bad

        def Ndiag(parts, w):
            nIV, nIQ, nCV = parts
            Nw = np.zeros_like(w)
            Nw[:, :nv] = nIV * w[:, :nv]
            Nw[:, pvpos] += nIQ * w[:, nv:]
            Nw[:, nv:] = nCV * w[:, pvpos]
            return Nw

        def Napply(parts, w):
            return up(np.einsum("nij,nj->ni", Gm, Ndiag(parts, w)), 2 * ng)

        rho = s.copy()
        for _ in range(iters):
            parts, bad = Nmaj(a + rho)
            new = s + Napply(parts, rho)
            conv = np.all(np.abs(new - rho) <= 1e-13 + 1e-9 * new, 1)
            rho = np.where(np.isfinite(new), new, np.inf)
            if np.all(conv | bad | ~np.isfinite(rho).all(1)):
                break
        rho = np.where(np.isfinite(rho), rho, 1e3)
        parts, bad = Nmaj(a + rho)
        w = np.ones((n, ng))
        for _ in range(40):
            Mw = Napply(parts, w)
            w = Mw / np.maximum(Mw.max(1, keepdims=True), 1e-300) + 1e-3
        eta = np.maximum(1e-10, 0.5 * rho.max(1, keepdims=True))
        rho2 = rho + eta * w
        parts, bad = Nmaj(a + rho2)
        spec = np.max(Napply(parts, w) / w, 1)
        selfmap = np.all(s + Napply(parts, rho2) <= rho2, 1)
        ok = selfmap & ~bad & np.isfinite(rho2).all(1) & (spec < 1) & (eps < 1)
        # bus scores for the refresh: column sums of G times the V-group diagonal of N
        colsum = Gm.sum(1)
        nIV = parts[0].copy()
        nIV[:, pvpos] += parts[2]
        score = colsum[:, :nv] * nIV
        score[:, pvpos] += colsum[:, nv:] * parts[1]
        return ok, x, rho2, spec, score

    def _group_norms(self, Ap):
        nv, npv = self.nv, len(self.pv)
        ng = nv + npv
        n = len(Ap)
        e, fq, q = np.arange(nv), nv + np.arange(nv), 2 * nv + np.arange(npv)
        Gm = np.zeros((n, ng, ng))
        blk = np.empty((n, nv, nv, 2, 2))
        blk[..., 0, 0] = Ap[:, e][:, :, e]
        blk[..., 0, 1] = Ap[:, e][:, :, fq]
        blk[..., 1, 0] = Ap[:, fq][:, :, e]
        blk[..., 1, 1] = Ap[:, fq][:, :, fq]
        Gm[:, :nv, :nv] = block_norm2(blk)
        Gm[:, :nv, nv:] = np.hypot(Ap[:, e][:, :, q], Ap[:, fq][:, :, q])
        Gm[:, nv:, :nv] = np.hypot(Ap[:, q][:, :, e], Ap[:, q][:, :, fq])
        Gm[:, nv:, nv:] = np.abs(Ap[:, q][:, :, q])
        return Gm

    def _block_inverse_norms(self, K, J, M):
        nv, npv = self.nv, len(self.pv)
        ng = nv + npv
        n = len(K)
        X = np.concatenate([self.AU[K], self.AU[J]], 2)
        W = np.concatenate([self.VA[K], self.VA[J]], 1)
        Ap = self.Ainv[None] + np.einsum("nir,nrs,nsj->nij", X, np.linalg.inv(M), W)
        e, fq, q = np.arange(nv), nv + np.arange(nv), 2 * nv + np.arange(npv)
        Gm = np.zeros((n, ng, ng))
        blk = np.empty((n, nv, nv, 2, 2))
        blk[..., 0, 0] = Ap[:, e][:, :, e]
        blk[..., 0, 1] = Ap[:, e][:, :, fq]
        blk[..., 1, 0] = Ap[:, fq][:, :, e]
        blk[..., 1, 1] = Ap[:, fq][:, :, fq]
        Gm[:, :nv, :nv] = block_norm2(blk)
        Gm[:, :nv, nv:] = np.hypot(Ap[:, e][:, :, q], Ap[:, fq][:, :, q])
        Gm[:, nv:, :nv] = np.hypot(Ap[:, q][:, :, e], Ap[:, q][:, :, fq])
        Gm[:, nv:, nv:] = np.abs(Ap[:, q][:, :, q])
        return Gm
