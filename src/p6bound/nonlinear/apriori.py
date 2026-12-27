"""A priori AC remainder bounds for pairs from single-element quantities (plan Theorem C4).

Everything lives in the edge coordinates of :mod:`p6bound.nonlinear.polar`. For a pair ``(k, j)``
the AC solution is enclosed, and its voltage remainder bounded, without forming the pair
matrix ``|E J_p^-1|``. The pair check uses per-element vectors and pair scalars that come
from matrix products over all elements (the same cost class as the couplings).

Ingredients (proofs in paper3_ac_screening/notes/part_c_ac_formulation.md, C.7)
-----------------------------------------------------
* ``Rhat``: convex quadratic majorant of the remainder, from the interval Hessian of every
  branch on a fixed cap box, shifted to be diagonally dominant (PSD, entrywise larger).
* Lemma (super-solution): if ``a + G Rhat(t) < t`` strictly, the AC solution exists, is
  unique in the minimal box, and ``|y - y^L| <= G Rhat(t)``.
* ``G_p <= G_k + zeta_j eta_j^T + (zeta_k + zeta_j)(eta_k + eta_j)^T c / (1 - c)``.
* ``|y^L - y^k - y^j| <= hypot(zeta_k, zeta_j) pibar / (1 - c)``, with
  ``pibar = hypot(|D^L_k V_k^T delta^j|, |D^L_j V_j^T delta^k|)``.

Single elements get ``ttilde^o``, the minimal solution of ``t = a^o + G_o Rhat_o(t) / alpha``.
The pair box is ``t = ttilde^k + ttilde^j + (pibar + theta)(zeta_k + zeta_j)`` and the pair
passes when ``theta >= kappa + beta (pibar + theta)^2`` has a root and ``t`` stays inside the
cap box. Then the voltage remainder at bus ``m`` is at most
``rho^k_m + rho^j_m + theta (zeta_k,m + zeta_j,m)``.

Per-pair gain (Part F, F.7)
---------------------------
``gain="pair"`` replaces the element bound of the interaction group's second-order gain,
``2 (mu_k + mu_j + ...)``, by the exact ratio ``max_e (G0 Rhat(z))_e / z_e`` for
``z = zeta_k + zeta_j`` (:meth:`APriori.pair_gain`). It is never larger, and it costs one
product with ``G0`` per pair.

Rounding (plan C.8)
-------------------
When the :class:`Polar` instance is rigorous, every computed input is replaced by an upper
bound on its exact counterpart: ``G_o`` and ``G_0`` get the rank-one term of Lemma R1, the
exposures ``zeta``, ``eta`` and the cross terms ``pi`` get the corresponding rank-one
corrections from ``r_0 = eps_0 / (1 - eps_0)``, and the coupling becomes
``c + (r_0 + gamma) (max(L_k R_j, L_j R_k) + max(L_k R_k, L_j R_j))``, which also covers
the deviation of the computed normalization from an orthogonal one
(``||C^-1 - D^-1|| <= (c + d) / (1 - c - d)`` when ``||D - Omega|| <= d``).

Scaling
-------
``elements`` restricts the per-element tables to a subset of branches (all by default), so
that large systems can be studied on a sample. Pairs must have both elements in the subset.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .polar import Polar
from .rounding import UNIT, gamma, inverse_radius, up

__all__ = ["APriori"]


class APriori:
    # H.17: the two ends of the speed / accuracy trade (paper3_ac_screening/docs/07_accuracy_and_speed.md). "tight" is the
    # most accurate test the method offers: the whole pair operator kept exact, the Picard search run to convergence,
    # 12 power steps for the inflation direction, 8 box rounds. "fast" is what the end-to-end runs use: exact
    # cancellation on a 64 x 128 block around the outage when the operator is large, a 3% search tolerance, 2 power
    # steps, 5 box rounds. Both are rigorous; "fast" proves somewhat fewer pairs, for much less time.
    PROFILES = {
        "tight": dict(whole_max=np.inf, tol=1e-6, perron=12, pair_rounds=8),
        "fast": dict(whole_max=2e5, tol=3e-2, perron=2, pair_rounds=5),
    }

    def __init__(self, p: Polar, cap_th=0.5, cap_v=0.15, alphas=(0.15, 0.25, 0.35, 0.45, 0.49), floor=1e-2,
                 elements=None, chunk=None, cap_d=None, form="terminal", gain="element", boxes="global",
                 box_kappa=1.5, box_floor=1e-3, box_rounds=8, split="both", shift="unit", vector=True, neumann=4,
                 direct=True, dense=False, direct_solver="iter", block="auto", pair_rounds=None, single_op="auto",
                 pair_start="singles", profile="fast", whole_max=None):
        assert gain in ("element", "pair", "shaped") and boxes in ("global", "element")
        self.boxes, self.box_kappa, self.box_floor, self.box_rounds = boxes, box_kappa, box_floor, box_rounds
        assert profile in self.PROFILES
        self.profile = profile
        prof = self.PROFILES[profile]
        # H.9: box rounds of the pair tests (singles: box_rounds); Picard tolerance and power steps of the pair search
        self.pair_rounds = prof["pair_rounds"] if pair_rounds is None else pair_rounds
        self.pair_tol, self.pair_perron = prof["tol"], prof["perron"]
        assert pair_start in ("linear", "singles")
        # H.16: the direct test starts a pair's box and Picard iteration from its two single fixed points where both
        # elements proved in their own box ("singles"), instead of from the pair's linear part ("linear")
        self.pair_start = pair_start
        self.dense = dense                                   # F.16: dense pair matrix in the direct test
        # H.5: rows x columns of the dense pair operator kept exact; None: all. "auto": all while the operator has at
        # most the profile's ``whole_max`` entries (always, in "tight"), else 64 x 128 around the outage
        wm = prof["whole_max"] if whole_max is None else whole_max
        self.block = (None if p.nc * p.nvar <= wm else (64, 128)) if block == "auto" else block
        # H.15: the single fixed points through the factored operator of the pair test (the shared |M0| product in
        # batches, the rank-R correction, exact cancellation on a block) instead of a dense |E J_o^-1| per element;
        # "auto": when the operator is large (the rule of ``block``)
        self.single_op = (p.nc * p.nvar > 2e5) if single_op == "auto" else bool(single_op)
        assert direct_solver in ("iter", "ray", "hybrid")
        self.direct_solver = direct_solver                   # H.2: closed-form box ("ray"), or ray then iteration
        self.trace = None                                    # a list collects the direct test's iterates
        assert split in ("convex", "cs", "both", "exact")
        assert shift != "none" or split == "exact", "without the PSD shift only the exact expansion is valid"
        self.split = split
        self.vector = vector                     # F.12: componentwise exact-family test
        self.neumann = neumann                   # F.12: Neumann rounds of the second profile (0: off)
        self.direct = direct                     # F.13: direct pair fixed point for the pairs the scan misses
        self.shift = shift
        self.p = p
        self.gain = gain
        self.floor = floor
        nl, npq = p.c.nl, p.npq
        self.nl, self.nc = nl, p.nc
        self.el = np.arange(p.ne) if elements is None else np.asarray(elements)     # element ids (H.10: zones)
        self.pos = -np.ones(p.ne, int)
        self.pos[self.el] = np.arange(len(self.el))
        self.alphas = np.array(alphas)
        self.form = form
        cap_d = (cap_v if form == "vdiff" else np.inf) if cap_d is None else cap_d
        self.cap = np.r_[np.full(nl, cap_th), np.full(npq, cap_v), np.full(nl, cap_d)]
        # weights of the PSD shift (fixed per coordinate, so the coefficients stay monotone in the box)
        if isinstance(shift, str) and shift in ("unit", "none"):
            self.shift_w = None
        elif isinstance(shift, str) and shift in ("cap", "box"):
            self.shift_w = np.where(np.isfinite(self.cap), self.cap, 1.0)
        else:
            self.shift_w = np.asarray(shift, float)
        self.rig = p.rigorous
        self.r0 = float(inverse_radius(p.eps0)) + gamma(8) if self.rig else 0.0
        self.zhat0 = np.abs(p.Jinv).max(0)
        self.chunk = chunk or max(1, int(2e8 / (self.nc * p.nvar * 8)))
        with np.errstate(over="ignore", invalid="ignore"):     # diverged single elements are rejected
            self._terms()
            self._base_tables()
            if self.single_op:
                self._direct_tables(signed=True)
            self._singles()
            self._pair_tables()

    # ------------------------------------------------------------------ Rhat
    def _zero_removed(self, a, O):
        """Zero, in each row of ``a`` (edge coordinates), the angle and difference slots of the branches of element
        ``O[row]``: a removed branch carries no remainder."""
        p = self.p
        r = np.arange(len(a))
        for col in p.el_br[np.asarray(O)].T:
            m = col >= 0
            a[r[m], col[m]] = 0.0
            a[r[m], p.dsl.start + col[m] if isinstance(p.dsl, slice) else p.dsl[col[m]]] = 0.0

    def _sides(self, cap):
        """Per-branch interval Hessian majorants on the box ``|y| <= cap`` (plan C.6 / C.6')."""
        p, nl = self.p, self.nl
        tb = cap[:nl]
        uf = np.where(p.ef >= 0, cap[np.maximum(p.ef, 0)], 0.0)
        ut = np.where(p.et >= 0, cap[np.maximum(p.et, 0)], 0.0)
        if self.form == "vdiff":
            ud = np.minimum(cap[p.dsl], uf + ut)
            return p.branch_hessian(tb, uf, ut, ud), ("tt", "tv", "td", "vv", "vd"), ud
        return p.branch_hessian_terminal(tb, uf, ut), ("tt", "te", "to", "ee", "eo"), None

    def _blocks_H(self, cap, weights=None):
        """``(H, coord, eq)`` per side and part: the 3x3 diagonally dominant majorant of every branch."""
        p, nl = self.p, self.nl
        sides, keys, ud = self._sides(cap)
        if self.form == "vdiff":
            third = [np.where(ud > 0, p.edd, -1)] * 2
        else:
            third = [p.et, p.ef]
        for Hs, eown, oth, bus in ((sides[0], p.ef, third[0], p.f), (sides[1], p.et, third[1], p.t)):
            for part, rows in (("P", p.row_p), ("Q", p.row_q)):
                h = Hs[part]
                H = np.zeros((nl, 3, 3))                    # coords: theta_b, own v, (d_b | other v)
                H[:, 0, 0] = h[keys[0]]
                H[:, 0, 1] = H[:, 1, 0] = h[keys[1]]
                H[:, 0, 2] = H[:, 2, 0] = h[keys[2]]
                H[:, 1, 1] = h[keys[3]]
                H[:, 1, 2] = H[:, 2, 1] = h[keys[4]]
                coord = np.stack([np.arange(nl), eown, oth], 1)
                present = coord >= 0
                H *= present[:, :, None] & present[:, None, :]
                wv = self.shift_w if weights is None else weights
                if self.shift == "none":
                    off = np.zeros((nl, 3))
                elif wv is None:
                    off = H.sum(2) - np.einsum("naa->na", H)
                else:                                       # weighted: H_aa w_a >= sum_b H_ab w_b, still PSD
                    wc = np.where(present, wv[np.maximum(coord, 0)], 1.0)
                    off = (np.einsum("nab,nb->na", H, wc) - np.einsum("naa->na", H) * wc) / wc
                H[:, [0, 1, 2], [0, 1, 2]] += off               # (generalized) diagonal dominance: PSD, >= H
                yield H, coord, rows[bus]

    # the six distinct entries of each symmetric 3 x 3 block, in coefficient order
    _ENT = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))

    def _terms(self):
        """The structure of ``Rhat(s) = sum coef s_a s_b`` (H.9 layout).

        Per side and part of every branch, the interval Hessian majorant is a symmetric 3 x 3 block on the
        coordinates ``(theta_b, own v, third)``; the coefficients hold its six distinct entries (halved), ordered by
        entry, then block, then branch, then the shunt terms. Absent coordinates and absent equations have zero
        coefficients (and are masked again in :meth:`_form`). The structure does not depend on the box;
        :meth:`term_coef` gives the coefficients for any box (per-element boxes, F.8). ``t_c`` holds those of the
        global cap box.
        """
        p, nl = self.p, self.nl
        own = np.arange(nl)[:, None]
        bc, bp, be = [], [], []
        for _, coord, eq in self._blocks_H(self.cap):
            present = coord >= 0
            bc.append(np.where(present, coord, own))         # absent: a finite slot, masked by bp
            bp.append(present)
            be.append(eq)
        bcoord, bpres, self._beq = np.stack(bc), np.stack(bp), np.stack(be)            # (nb, nl, 3), (nb, nl)
        self._bcT = np.ascontiguousarray(np.moveaxis(bcoord, 2, 0))                    # (3, nb, nl)
        self._bpT = np.ascontiguousarray(np.moveaxis(bpres, 2, 0))
        self._beqok = (self._beq >= 0)
        nb = len(bc)
        ys = np.conj(p.ysh[p.pq])
        self._cv = self.nl + np.arange(p.npq)
        self._shunt, self._shunt_rows = [], []
        for val, rows in ((np.abs(ys.real), p.row_p), (np.abs(ys.imag), p.row_q)):
            self._shunt.append(val)
            self._shunt_rows.append(rows[p.pq])
        self._nblk = 6 * nb * nl                            # block coefficients, then the 2 npq shunt terms
        bl = np.flatnonzero(self._beqok.reshape(-1))      # block-summation matrix (one value per block)
        self._Mblk = sp.csr_matrix((np.ones(len(bl)), (self._beq.reshape(-1)[bl], bl)), shape=(p.nvar, nb * nl))
        self.t_c = self.term_coef(self.cap)
        self.kmax = 9 * 2 * int(p.deg.max()) + 2

    def _pack(self, H):
        """Coefficients from blocks ``H`` (``(..., nb, nl, 3, 3)``): the six entries halved, absent equations zeroed."""
        C = np.stack([0.5 * H[..., a, b] for a, b in self._ENT], -3)                  # (..., 6, nb, nl)
        C = C * self._beqok
        lead = C.shape[:-3]
        shunt = [np.broadcast_to(v, lead + (len(v),)) for v in self._shunt]
        return np.concatenate([C.reshape(lead + (-1,))] + shunt, -1)

    def term_coef(self, cap, weights=None):
        """Coefficients of ``Rhat`` valid on the box ``|y| <= cap`` (the layout of :meth:`_terms`).

        ``weights``: the weights of the PSD shift. With ``shift="box"`` they are the box itself (the
        best diagonal shift at the box's corner: the cross terms are at most doubled).
        """
        if weights is None and self.shift == "box":
            weights = np.where(np.isfinite(cap) & (cap > 0), cap, 1.0)
        return self._pack(np.stack([H for H, _, _ in self._blocks_H(cap, weights)]))

    def term_coefs(self, caps):
        """:meth:`term_coef` for a batch of boxes (rows of ``caps``), vectorized over the boxes for the difference
        form without a PSD shift (the direct test), row by row otherwise."""
        caps = np.atleast_2d(caps)
        if self.form != "vdiff" or self.shift != "none" or self.shift_w is not None:
            return np.stack([self.term_coef(b) for b in caps])
        p, nl, n = self.p, self.nl, len(caps)
        tb = caps[:, :nl]
        uf = np.where(p.ef >= 0, caps[:, np.maximum(p.ef, 0)], 0.0)
        ut = np.where(p.et >= 0, caps[:, np.maximum(p.et, 0)], 0.0)
        ud = np.minimum(caps[:, p.dsl], uf + ut)
        sides = p.branch_hessian(tb, uf, ut, ud)
        third = ud > 0
        out = np.zeros((n, 6, len(self._beq), nl))
        q = 0
        for Hd, eown in ((sides[0], p.ef), (sides[1], p.et)):
            pv = eown >= 0
            for part in ("P", "Q"):
                h = Hd[part]
                # entries (tt, tv, td, vv, vd, dd = 0), times the presence of both coordinates
                out[:, 0, q] = 0.5 * h["tt"]
                out[:, 1, q] = 0.5 * h["tv"] * pv
                out[:, 2, q] = 0.5 * h["td"] * third
                out[:, 3, q] = 0.5 * h["vv"] * pv
                out[:, 4, q] = 0.5 * h["vd"] * (pv & third)
                q += 1
        out *= self._beqok
        return np.concatenate([out.reshape(n, -1)] + [np.broadcast_to(v, (n, len(v))) for v in self._shunt], 1)

    def _form(self, X, Y, coef=None, exclude=None, sym=False):
        """``sum coef X_a Y_b`` per equation (``+ X_b Y_a`` with ``sym``) for batches ``X``, ``Y`` (n x nc), block by
        block: per branch side and part the symmetric 3 x 3 form on the gathered coordinates (six coefficients),
        then one sum per equation. ``exclude``: branches per row whose blocks are dropped. Rounded up as the
        term-by-term sum (at most ``kmax - 2`` products of three factors per equation, in any order)."""
        X, Y = np.atleast_2d(X), np.atleast_2d(Y)
        n, nl = len(X), self.nl
        cf = self.t_c[None] if coef is None else np.atleast_2d(coef)
        C = cf[:, :self._nblk].reshape(len(cf), 6, -1, nl)
        pres = self._bpT[None]
        same = Y is X

        def gather(Z):                    # absent slots have zero coefficients: mask only non-finite input
            g = Z[:, self._bcT]                                                         # (n, 3, nb, nl)
            return g if np.isfinite(Z).all() else np.where(pres, g, 0.0)
        xs = gather(X)
        ys = xs if same else gather(Y)
        val = np.zeros((n,) + self._beq.shape)
        pr = np.empty_like(val)
        for e, (a, b) in enumerate(self._ENT):
            np.multiply(xs[:, a], ys[:, b], out=pr)
            if a != b:                                    # C symmetric: both off-diagonal entries at once
                if same:
                    pr *= 2.0
                else:
                    pr += xs[:, b] * ys[:, a]
            pr *= C[:, e]
            val += pr
        if sym:                                           # the form is symmetric in X, Y
            val *= 2.0
        if exclude is not None:                           # elements per row -> their branches (H.10)
            ex = self.p.el_br[np.asarray(exclude).reshape(n, -1)].reshape(n, -1)
            r = np.arange(n)
            for col in ex.T:
                m = col >= 0
                val[r[m], :, col[m]] = 0.0
        out = np.asarray((self._Mblk @ val.reshape(n, -1).T).T)
        sh = cf[:, self._nblk:]
        xv, yv = X[:, self._cv], Y[:, self._cv]
        sv = (2 * xv * yv) if sym else xv * yv
        m = len(self._cv)
        for q, rows in enumerate(self._shunt_rows):
            out[:, rows] += sh[:, q * m:(q + 1) * m] * sv
        return up(out, self.kmax)

    def rhat(self, S, exclude=None, coef=None):
        """``Rhat(s)`` per equation for a batch ``S`` (n x nc); ``exclude``: branch per row.

        ``coef``: coefficients (``T`` or ``n x T``, from :meth:`term_coef`); default the global box.
        """
        S = np.atleast_2d(S)
        return self._form(S, S, coef, exclude)

    def rhat_bil(self, T, P, exclude=None, coef=None):
        """``2 Q(t, d)`` per equation, the bilinear form of :meth:`rhat` (``Rhat(s) = Q(s, s)``), for batches ``T``,
        ``P >= 0``. It bounds the change of the remainder: ``|R(y) - R(y')| <= 2 Q(t, |y - y'|)`` whenever
        ``|y|, |y'| <= t <= B`` (the coefficients being those of the box ``B``), since ``|grad R_i(z)| <= H_i |z|``
        with ``H_i`` the interval Hessian majorant and the coefficients are ``H_i / 2`` (no PSD shift) or larger."""
        return self._form(T, P, coef, exclude, sym=True)

    def pair_post(self, K, J, X, grow=1.05, floor=1e-7, steps=40, dense=None, chunk=None):
        """Newton first, then the proof (H.4): a rigorous box around a computed pair solution ``X`` (rows, the
        variables of :class:`Polar`), with the pair operator anchored at the base (no factorization at ``X``).

        For the exact post-outage mismatch ``F_p``, ``y* = E (x* - x_b)`` and
        ``Phi(y) = y^L_p - E J_p^-1 R(y)`` (the fixed-point form of C.7, whose fixed points are the AC solutions),
        ``y* - Phi(y*) = E J_p^-1 F_p(x*)``, so ``|Phi(y*) - y*| <= r* = G (|fl F_p(x*)| + dF)`` with ``G`` the pair
        operator (dense, F.16, or factored, F.13) and ``dF`` the rounding of the mismatch. On the box
        ``|y - y*| <= rho`` every point has ``|y| <= t = |y*| + rho``, so by :meth:`rhat_bil`
        ``|Phi(y) - y*| <= r* + G 2Q_B(t, rho)``. If that is ``< rho`` and ``t <= B``, ``Phi`` maps the box into
        itself and an AC solution lies within ``rho`` of ``x*`` in every edge coordinate, in particular
        ``|Vm - Vm*| <= rho`` at the PQ buses. ``rho`` is the Picard iterate of ``rho = r* + G 2Q(t(rho), rho)``
        from ``r*`` (a linear map up to second order, since ``r*`` is at the residual's size), inflated by 10%.
        The box is ``B = grow |y*| + floor``; where ``rho`` does not fit, one more round with ``B = |y*| + 2 rho``.

        The test passes when the outage contraction factor at the solution is below 1; it needs a solution
        from elsewhere (Newton), so it does not skip work: it is the proof that accompanies a brute-force solve.
        Returns ``ok`` and the PQ voltage radius around ``X`` (``inf`` where not ok).
        """
        self._direct_tables()
        p = self.p
        dense = self.dense if dense is None else dense
        K, J, X = np.asarray(K), np.asarray(J), np.atleast_2d(X)
        n = len(K)
        ok = np.zeros(n, bool)
        bound = np.full((n, p.npq), np.inf)
        chunk = chunk or (self._dense_chunk() if dense else 64)
        gF = gamma(int(p.deg.max()) + 8)
        aS = np.abs(p.S)
        xb = p.xb()
        with np.errstate(over="ignore", invalid="ignore"):
            for c0 in range(0, n, chunk):
                s_ = np.arange(c0, min(n, c0 + chunk))
                Ks, Js = K[s_], J[s_]
                k, j = self.pos[Ks], self.pos[Js]
                if dense:
                    op, good = self._gdense(k, j, Ks, Js)

                    def G(V, r, op=op):
                        return op.mv(V, r)
                else:
                    Nb, good = self._ninv(Ks, Js)
                    Fp = np.concatenate([self.F_el[k], self.F_el[j]], 2)
                    Wp = np.concatenate([self.W_el[k], self.W_el[j]], 1)

                    def G(V, r, Nb=Nb, Fp=Fp, Wp=Wp):
                        return self._gp8(V, Fp[r], Nb[r], Wp[r])
                m = len(s_)
                Xs = X[s_]
                rv = np.empty((m, p.nvar))
                for q, (kk, jj) in enumerate(zip(Ks, Js)):
                    br, dead = p.outage([int(kk), int(jj)])                # elements -> branches, isolated buses
                    Y = p.c.ybus(br)[0].tocsr()
                    Fx = p.mismatch(Xs[q], Y)
                    th, vm = p.full(Xs[q])
                    aYV = abs(Y) @ vm                                    # |Y| |V|
                    db = up(gF * (vm * aYV + aS), 2)
                    rv[q] = up(np.abs(Fx) + np.r_[db[p.nsb], db[p.pq]], 1)
                    dr = [r for i in dead for r in (p.row_p[i], p.row_q[i]) if r >= 0]
                    if dr:                                               # dead rows: x_i = x_b,i (H.10)
                        dd = np.abs(Xs[q][dr] - xb[dr])
                        rv[q][dr] = up(dd + 2 * UNIT * (dd + np.abs(xb[dr])), 1)
                r = np.arange(m)
                rstar = G(rv, r)
                d = Xs - xb
                yc = p.Eapply(d)
                e1 = up(4 * UNIT * (p.Eapply(np.abs(d), True) + np.abs(yc)), 2)   # |E(x* - x_b) - fl|
                c0v = up(np.abs(yc) + e1, 1)
                B = grow * c0v + floor
                ex = np.stack([Ks, Js], 1)
                for rnd in range(2):                          # second round: box widened to |y*| + 2 rho
                    coef = np.stack([self.term_coef(B[i]) for i in range(m)])

                    def T(rho, rows, coef=coef):
                        return G(self.rhat_bil(c0v[rows] + rho, rho, ex[rows], coef[rows]), rows)
                    rho = rstar.copy()
                    for _ in range(steps):
                        new = rstar + T(rho, r)
                        new = np.where(np.isfinite(new), new, 1e3)
                        done = np.all(np.abs(new - rho) <= 1e-3 * new + 1e-300, 1)
                        rho = new
                        if done.all() or (rho.max(1) > 1e2).all():
                            break
                    rho2 = up(1.1 * rho + 1e-15 * (1 + c0v.max(1, keepdims=True)), 1)
                    chk = np.all(up(rstar + T(rho2, r), 1) < rho2, 1) & np.all(c0v + rho2 <= B, 1)
                    if chk.all() or rnd == 1:
                        break
                    B = np.where(chk[:, None], B, np.maximum(B, c0v + 2.0 * np.minimum(rho2, 1.0)))
                hit = good & chk & np.all(np.isfinite(rho2), 1)
                ok[s_] = hit
                bound[s_[hit]] = rho2[hit][:, p.vsl]
        return ok, bound

    # ------------------------------------------------------------------ single elements
    def _base_tables(self):
        """``G0 >= |E J^-1|`` of the exact model, entrywise (Lemma R1 when rigorous)."""
        p = self.p
        G0 = np.abs(p.Esp @ p.Jinv)
        if self.rig:
            G0 = up(G0 + self.r0 * self.zhat0[None] * p.Erow[:, None], 2)
        self.G0 = G0
        el = self.el
        aU, aV = np.abs(p.U[el]), np.abs(p.Vt[el])
        # || |D^L||V^T| 1 || and || zhat^T |U||D^R| || per element (exposure norms of the rigorous terms)
        self.Lo = np.linalg.norm(np.einsum("ors,ois->or", np.abs(p.DL[el]), aV), axis=1)
        self.Ro = np.linalg.norm(np.einsum("i,oir,ors->os", self.zhat0, aU, np.abs(p.DR[el])), axis=1)

    def _singles(self, iters=500):
        """Single fixed points ``t = a^o + G_o Rhat_o(t) / alpha`` on the grid of ``alpha``."""
        p, el = self.p, self.el
        ne, ng = len(el), len(self.alphas)
        self.delta = np.zeros((ne, p.nvar))
        self.derr = np.zeros((ne, p.nvar))                                     # |delta_true - delta|
        self.a = np.zeros((ne, self.nc))
        self.tt = np.zeros((ng, ne, self.nc))
        self.light = np.zeros((ng, ne), bool)
        self.eps = np.zeros(ne)
        if self.boxes == "element":                      # per-element boxes (F.8); the global ones stay
            self.tt_el = np.zeros((ng, ne, self.nc))
            self.light_el = np.zeros((ng, ne), bool)
            self.box_el = np.zeros((ng, ne, self.nc))
        Erow = p.Erow
        for c0 in range(0, ne, self.chunk):
            ii = np.arange(c0, min(ne, c0 + self.chunk))
            K = el[ii]
            Ji, Ms, Ps = p.single_inverse(K, with_P=True)
            d = np.einsum("nij,nj->ni", Ji, p.q[K])
            G = None if self.single_op else np.abs(np.stack([p.Esp @ Z for Z in Ji]))       # |E J_o^-1|
            if self.rig:
                eps = np.array([p.defect((int(o),), Ji[n], Ms[n], Ps[n]) for n, o in enumerate(K)])
                rr = inverse_radius(eps)
                aJ = np.abs(Ji)
                zh = aJ.max(1)
                qa = np.abs(p.q[K]) + p.dq[K] + p.r0[None]
                err = (gamma(p.nvar) * np.einsum("nij,nj->ni", aJ, np.abs(p.q[K]))
                       + np.einsum("nij,nj->ni", aJ, p.dq[K] + p.r0[None])
                       + (rr * np.einsum("nj,nj->n", zh, qa))[:, None])
                err = up(err, p.nvar)
                G = None if G is None else up(G, 2)
            else:
                eps, rr, zh, err = np.zeros(len(K)), np.zeros(len(K)), np.zeros((len(K), p.nvar)), 0.0 * d
            self.eps[ii] = eps
            self.delta[ii], self.derr[ii] = d, err
            a = up(np.abs(p.Eapply(d)) + p.Eapply(err, True), 4)
            self._zero_removed(a, K)                             # the removed branches have no remainder
            self.a[ii] = a

            if self.single_op:
                continue                         # H.15: the fixed points run below, in large batches

            def GR(v, idx=None, G=G, rr=rr, zh=zh):
                # rows idx of the chunk (all by default); G[i] @ v is a BLAS product on a view, no copy of G
                idx = np.arange(len(v)) if idx is None else np.asarray(idx)
                Gv = np.empty((len(idx), G.shape[1]))
                for q, i in enumerate(idx):
                    Gv[q] = G[i] @ v[q]
                return up(Gv + (rr[idx] * np.einsum("nj,nj->n", zh[idx], v))[:, None] * Erow[None], p.nvar)
            self._alpha_grid(ii, K, a, GR, iters)
        if self.single_op:
            # H.15: the operator bounds |E J_o^-1| of the exact model (no radius term for a computed inverse), and
            # needs no dense inverse per element, so a batch shares one |M0| product (a matrix-matrix product)
            nb = self._single_batch()
            for c0 in range(0, ne, nb):
                ii = np.arange(c0, min(ne, c0 + nb))
                op = self._gdense(ii, None, el[ii], None)[0]

                def GR(v, idx=None, op=op):
                    return op.mv(v, None if idx is None else np.asarray(idx))
                self._alpha_grid(ii, el[ii], self.a[ii], GR, iters)
        self.rho = self.tt - self.a[None]                                      # single remainder radii
        # exposures: zeta_o (rows of E X D^R), eta_o (columns of D^L V^T J^-1)
        DR, DL = p.DR[el], p.DL[el]
        self.zeta = np.linalg.norm(np.stack([p.Esp @ X for X in p.AU[el]]) @ DR, axis=2)
        self.eta = np.linalg.norm(DL @ p.VA[el], axis=1)
        if self.rig:
            self.zeta += self.r0 * Erow[None] * self.Ro[:, None]
            self.eta += self.r0 * self.zhat0[None] * self.Lo[:, None]
            self.zeta, self.eta = up(self.zeta, 8), up(self.eta, 8)
        self.zeta += self.floor * self.zeta.max(1, keepdims=True)              # profile floor (only enlarges)

    def _single_batch(self):
        """Elements per batch of the single operators: their factors, their two block arrays and the iterates in
        about 150 MB."""
        p = self.p
        bsz = self.nc * p.nvar if self.block is None else self.block[0] * self.block[1]
        return max(1, min(256, int(1.5e8 / (8 * (4 * self.nc * p.R + 4 * p.R * p.nvar + 8 * self.nc + 2 * bsz)))))

    def _alpha_grid(self, ii, K, a, GR, iters):
        """The single fixed points of elements ``ii`` (ids ``K``, linear parts ``a``) on the grid of ``alpha``, in
        the global box and, with per-element boxes, in their own."""
        for g, al in enumerate(self.alphas):
            t, done, strict = self._fixed(a, GR, K, al, None, iters)
            self.light[g, ii] = done & strict & np.all(t <= self.cap[None], 1)
            self.tt[g, ii] = t
            if self.boxes == "element":
                self._refine(ii, K, a, GR, g, al, iters)

    def _fixed(self, a, GR, K, al, coef, iters=500, box=None):
        """Minimal fixed point of ``t = a + GR(Rhat_K(t)) / al`` and a strict super-solution near it.

        With ``box``, rows whose iterate leaves the box stop early (``out``): Picard iterates increase
        monotonically from ``a`` to the minimal fixed point, so that fixed point is not in the box.
        """
        t = a.copy()
        n = len(K)
        done = np.zeros(n, bool)
        out = np.zeros(n, bool)

        def cf(r):
            return None if coef is None else np.atleast_2d(coef)[r]
        step = np.ones_like(t)                              # the last Picard increment per row
        for _ in range(iters):                              # only rows still iterating (``GR(v, rows)``)
            r = np.flatnonzero(~(done | out) & (t.max(1) < 1e3))
            if not len(r):
                break
            new = a[r] + GR(self.rhat(t[r], K[r], cf(r)), r) / al
            new = np.where(np.isfinite(new), np.minimum(new, 1e3), 1e3)
            done[r] = np.all(np.abs(new - t[r]) <= 1e-14 + 1e-10 * new, 1)
            step[r] = np.where(np.isfinite(new - t[r]), np.abs(new - t[r]), 1.0)
            t[r] = new
            if box is not None:
                out[r] |= np.any(new > box[r], 1)
        if box is not None:
            self._last_out = out
        # Picard iterates approach the minimal fixed point from below, so inflate along a
        # Perron-type vector of the derivative M w = G (Rhat(t + w) - Rhat(t - w)) / (2 alpha)
        # and check the strict super-solution inequality of the Lemma. H.15: only rows whose iteration converged
        # can be used (callers require ``done``), so only they are checked; Picard is itself a power iteration of
        # that derivative, so its last increment is tried first at the smallest inflation (as in the pair test,
        # H.9 #2), and 30 power steps only for the converged rows it does not prove. Any direction gives a valid
        # check; rows left unchecked keep the smallest inflation along the Picard direction.
        t = np.minimum(t, 1e3)
        base, strict = t, np.zeros(len(K), bool)
        w1 = step / np.maximum(step.max(1, keepdims=True), 1e-300) + 1e-3
        out_t = base + np.maximum(1e-12, 0.02 * (base - a).max(1, keepdims=True)) * w1

        lim = self.cap[None] if box is None else box               # where the callers need the result to lie

        def check(rows, w, facs, fit=False):
            for fac in facs:                               # smallest inflation that works
                rr = rows[~strict[rows]]
                if not len(rr):
                    return
                tf = base[rr] + np.maximum(1e-12, fac * (base[rr] - a[rr]).max(1, keepdims=True)) * w[rr]
                sf = np.all(a[rr] + GR(self.rhat(tf, K[rr], cf(rr)), rr) / al < tf, 1)
                if fit:                                    # the Picard direction counts only where it fits the box
                    sf &= np.all(tf <= np.broadcast_to(lim, tf.shape) if box is None else tf <= lim[rr], 1)
                if fac == facs[0]:
                    out_t[rr] = tf
                out_t[rr[sf]] = tf[sf]
                strict[rr[sf]] = True

        conv = np.flatnonzero(done)
        check(conv, w1, (0.02,), fit=True)
        r = conv[~strict[conv]]
        if len(r):
            w = np.ones_like(t)
            for _ in range(30):
                Mw = GR(self.rhat(t[r] + w[r], K[r], cf(r)) - self.rhat(t[r] - w[r], K[r], cf(r)), r) / (2 * al)
                w[r] = Mw / np.maximum(Mw.max(1, keepdims=True), 1e-300) + 1e-3
            check(r, w, (0.02, 0.1, 0.5))
        return out_t, done, strict

    def _refine(self, ii, K, a, GR, g, al, iters):
        """Per-element boxes (F.8): grow ``B`` from the linear part until the fixed point fits in it.

        The majorant on ``|y| <= B`` is valid for every ``t <= B``, so an element is self-screening with box
        ``B`` when the strict super-solution ``t`` satisfies ``t <= B`` (Lemma of C.7 on that box).
        """
        n = len(K)
        free = ~np.isfinite(self.cap)                       # coordinates the majorant does not box
        B = np.minimum(self.cap[None], self.box_kappa * a + self.box_floor)
        B[:, free] = np.inf
        todo = np.ones(n, bool)
        for _ in range(self.box_rounds):
            idx = np.flatnonzero(todo)
            if not len(idx):
                break
            coef = self.term_coefs(B[idx])
            t, done, strict = self._fixed(a[idx], lambda v, r, idx=idx: GR(v, idx[r]), K[idx], al, coef, iters, B[idx])
            ok = done & strict & np.all(t <= B[idx], 1)
            for r, i in enumerate(idx):
                if ok[r]:
                    self.light_el[g, ii[i]] = True
                    self.tt_el[g, ii[i]] = t[r]
                    self.box_el[g, ii[i]] = B[i]
                    todo[i] = False
                elif np.all(B[i] >= self.cap):
                    todo[i] = False                         # the global box was reached
                else:
                    grow = self.box_kappa * t[r] + self.box_floor if np.all(t[r] < 1e3) else 2 * B[i]
                    B[i] = np.minimum(self.cap, np.maximum(grow, 1.25 * B[i]))
                    B[i, free] = np.inf
        miss = ~self.light_el[g, ii]
        self.tt_el[g, ii[miss]] = self.tt[g, ii[miss]]       # fall back to the global box
        self.light_el[g, ii[miss]] = self.light[g, ii[miss]]
        self.box_el[g, ii[miss]] = self.cap

    def _pair_tables(self):
        p, el = self.p, self.el
        self.chi = np.stack([self.eta @ self.rhat(tt, el).T for tt in self.tt])          # [g, l, o]
        Rz = self.rhat(self.zeta)
        self.etaRz = self.eta @ Rz.T                                           # [l, o] = eta_l . Rhat(zeta_o)
        G0 = self.G0
        num = up(Rz @ G0.T, p.nvar)
        self.mu = (num / self.zeta).max(1)                                     # G0 Rhat(zeta_o) <= mu_o zeta_o
        DLV = np.einsum("orR,oRi->ori", p.DL[el], p.Vt[el].transpose(0, 2, 1))  # D^L_o V_o^T
        self.pi = np.linalg.norm(np.einsum("kri,ji->kjr", DLV, self.delta), axis=2)   # pi[k, j]
        if self.rig:
            aDLV = np.abs(DLV)
            self.pi = up(self.pi + np.linalg.norm(np.einsum("kri,ji->kjr", aDLV, self.derr), axis=2), 8)
        self.chi, self.etaRz, self.mu = up(self.chi, 8), up(self.etaRz, 8), up(self.mu, 8)

    # ------------------------------------------------------------------ pair test
    def coupling(self, K, J):
        """Coupling of the pair, enlarged by the rounding of the computed normalization (C.8)."""
        c = self.p.coupling(K, J)
        if not self.rig:
            return c
        k, j = self.pos[K], self.pos[J]
        Lk, Lj, Rk, Rj = self.Lo[k], self.Lo[j], self.Ro[k], self.Ro[j]
        return up(c, 64) + self.r0 * (np.maximum(Lk * Rj, Lj * Rk) + np.maximum(Lk * Rk, Lj * Rj))

    def pair_gain(self, K, J, c=None, chunk=1000):
        """Per-pair second-order gain of the interaction direction ``z = zeta_k + zeta_j``.

        ``G_p Rhat(z) <= g z`` with ``g = max_e (G0 Rhat(z))_e / z_e + (1 + c/(1-c)) (eta_k + eta_j) . Rhat(z)``
        (Woodbury: ``G_p <= G0 + zeta_k eta_k^T + zeta_j eta_j^T + z (eta_k + eta_j)^T c/(1-c)``). It is at
        most the element form ``2 (mu_k + mu_j + sum_{l,o} eta_l . Rhat(zeta_o) (1 + c/(1-c)))``, since
        ``Rhat(z) <= 2 Rhat(zeta_k) + 2 Rhat(zeta_j)`` and ``G0 Rhat(zeta_o) <= mu_o zeta_o``. Cost: one
        product with ``G0`` per pair.
        """
        K, J = np.asarray(K), np.asarray(J)
        c = self.coupling(K, J) if c is None else c
        k, j = self.pos[K], self.pos[J]
        cf = c / (1 - c)
        out = np.empty(len(k))
        nv = self.p.nvar
        for i in range(0, len(k), chunk):
            s_ = slice(i, i + chunk)
            Z = self.zeta[k[s_]] + self.zeta[j[s_]]
            R = self.rhat(Z)
            g0 = up(up(R @ self.G0.T, nv) / Z, 1).max(1)
            he = up(np.einsum("ni,ni->n", self.eta[k[s_]] + self.eta[j[s_]], R), nv)
            out[s_] = g0 + (1 + cf[s_]) * he
        return up(out, 2)

    def _scan(self, K, J, c, bounds):
        """The alpha-grid scan shared by :meth:`pair` and :meth:`pair_theta`."""
        assert self.shift != "none", "convex splits need the PSD shift"
        K, J = np.asarray(K), np.asarray(J)
        n = len(K)
        c = self.coupling(K, J) if c is None else c
        if self.gain == "pair":
            gb = self.pair_gain(K, J, c)                                       # beta = gb / a_e
        K, J = self.pos[K], self.pos[J]
        assert (K >= 0).all() and (J >= 0).all(), "pair elements must be in `elements`"
        cf = c / (1 - c)
        if self.gain == "element":
            ez = self.etaRz
            gb = 2 * (self.mu[K] + self.mu[J] + (ez[K, K] + ez[J, K] + ez[K, J] + ez[J, J]) * (1 + cf))
        pib = np.hypot(self.pi[K, J], self.pi[J, K]) / (1 - c)
        prof = (self.zeta[K] + self.zeta[J])[:, self.p.vsl] if bounds else None
        best_ok = np.zeros(n, bool)
        best = np.full((n, self.p.npq), np.inf) if bounds else None
        best_theta = np.full(n, np.inf)
        for gk, ak in enumerate(self.alphas):
            for gj, aj in enumerate(self.alphas):
                ae = 1 - ak - aj
                if ae < 0.01:
                    continue
                chk, chj = self.chi[gk], self.chi[gj]
                kappa = ((chk[J, K] + (chk[K, K] + chk[J, K]) * cf) / ak
                         + (chj[K, J] + (chj[J, J] + chj[K, J]) * cf) / aj)
                beta = gb / ae
                disc = 1 - 4 * beta * (kappa + pib)
                u = np.where(disc > 0, (1 - np.sqrt(np.maximum(disc, 0))) / (2 * beta), np.inf)
                u = u * (1 + 1e-6) + 1e-15
                theta = u - pib
                # the root must satisfy the scalar inequality as evaluated (strict super-solution)
                strict = theta >= kappa + beta * u ** 2
                t = self.tt[gk, K] + self.tt[gj, J] + u[:, None] * (self.zeta[K] + self.zeta[J])
                ok = ((disc > 0) & strict & self.light[gk, K] & self.light[gj, J] & (c < 1)
                      & np.all(t <= self.cap[None], 1))
                if bounds:
                    bound = (self.rho[gk, K] + self.rho[gj, J])[:, self.p.vsl] + theta[:, None] * prof
                    better = ok & (bound.max(1) < best.max(1))
                    best[better] = bound[better]
                else:
                    better = ok & (theta < best_theta)
                best_theta[better] = theta[better]
                best_ok |= ok
        return best_ok, best_theta, pib, best

    # ------------------------------------------------------------------ pair test, shaped profile (F.9)
    def _beta(self, D, E, cf, coef=None):
        """``beta_d`` with ``G_p Rhat(d) <= beta_d d`` (rows of ``D``), and ``F = G0 Rhat(d)``."""
        nv = self.p.nvar
        R = self.rhat(D, None, coef)
        F = up(R @ self.G0.T, nv)
        return up(up(F / D, 1).max(1) + (1 + cf) * up(np.einsum("ni,ni->n", E, R), nv), 2), F

    def shaped_profile(self, Z, E, cf, fracs=(0.5, 0.2, 0.1, 0.05, 0.02), rounds=4, coef=None):
        """A profile ``d >= z`` with small ``beta_d`` (F.9): ``d <- max(z, G0 Rhat(d) / (f beta_z))``.

        Any ``d >= z`` is valid, because every pair correction is bounded by a scalar times ``z``. The
        ratio ``beta_z`` is attained where ``z`` sits at its floor (far from both elements), where raising
        ``d`` costs little in ``Rhat(d)``. Returns ``beta_d`` and ``d`` (the best over the targets ``f``).
        """
        bz, F = self._beta(Z, E, cf, coef)
        best, bestd = bz.copy(), Z.copy()
        for fr in fracs:
            D, Fd = Z, F
            for _ in range(rounds):
                D = np.maximum(Z, Fd / (fr * bz[:, None]))
                b, Fd = self._beta(D, E, cf, coef)
            better = b < best
            best[better] = b[better]
            bestd[better] = D[better]
        return best, bestd

    def _scan_shaped(self, K, J, c, bounds, chunk=400):
        """C4 with the shaped profile and two families of splits (F.9).

        * convex: ``Rhat(x + y + u d) <= Rhat(x)/a_k + Rhat(y)/a_j + u^2 Rhat(d)/a_e`` (``a_k + a_j + a_e = 1``);
        * Cauchy-Schwarz: ``... <= Rhat(x)/a_k + Rhat(y)/a_j + 2 Q(x, y) + phi u^2 Rhat(d)`` for any
          ``a_k, a_j < 1``, ``phi = 1 + a_k/(1-a_k) + a_j/(1-a_j)``. Each equation's form is PSD, so
          ``2 Q(x, w) <= tau Rhat(x) + Rhat(w)/tau``; the k-j term ``2 Q(x, y)`` is kept exactly and pushed
          through ``G_p`` by its ratio to ``d``.

        The pair passes when ``theta >= kappa (+ lambda_xy) + beta u^2`` has a root and
        ``t~^k + t~^j + u d <= cap``. Then the remainder bound is ``rho^k + rho^j + theta d``. The profile's
        voltage slots of the best split are kept in :attr:`last_prof` (one row per pair).
        """
        K, J = np.asarray(K), np.asarray(J)
        n = len(K)
        c = self.coupling(K, J) if c is None else c
        k, j = self.pos[K], self.pos[J]
        assert (k >= 0).all() and (j >= 0).all(), "pair elements must be in `elements`"
        cf = c / (1 - c)
        pib = np.hypot(self.pi[k, j], self.pi[j, k]) / (1 - c)
        nv, vsl = self.p.nvar, self.p.vsl
        best_ok = np.zeros(n, bool)
        best_theta = np.full(n, np.inf)
        best = np.full((n, self.p.npq), np.inf) if bounds else None
        prof = np.full((n, self.p.npq), np.nan)
        anyl = self.light.any(0)
        assert self.shift != "none", "the global-box scan has no exact family: use boxes='element'"
        cand = np.flatnonzero(anyl[k] & anyl[j] & (c < 1))
        for c0 in range(0, len(cand), chunk):
            idx = cand[c0:c0 + chunk]
            kk, jj = k[idx], j[idx]
            Z = self.zeta[kk] + self.zeta[jj]
            E = self.eta[kk] + self.eta[jj]
            bd, D = self.shaped_profile(Z, E, cf[idx])
            for gk, ak in enumerate(self.alphas):
                for gj, aj in enumerate(self.alphas):
                    L = self.light[gk, kk] & self.light[gj, jj]
                    if not L.any():
                        continue
                    chk, chj = self.chi[gk], self.chi[gj]
                    kap = ((chk[jj, kk] + (chk[kk, kk] + chk[jj, kk]) * cf[idx]) / ak
                           + (chj[kk, jj] + (chj[jj, jj] + chj[kk, jj]) * cf[idx]) / aj)
                    X, Y = self.tt[gk, kk], self.tt[gj, jj]
                    fams = []
                    if self.split in ("convex", "both") and 1 - ak - aj >= 0.01:
                        fams.append((kap, bd / (1 - ak - aj)))
                    if self.split in ("cs", "both"):
                        r = np.flatnonzero(L)
                        Q = self._form(X[r], Y[r])
                        lxy = np.full(len(idx), np.inf)
                        lxy[r] = 2 * up(up(up(Q @ self.G0.T, nv) / D[r], 1).max(1)
                                        + (1 + cf[idx][r]) * up(np.einsum("ni,ni->n", E[r], Q), nv), 2)
                        fams.append((kap + lxy, (1 + ak / (1 - ak) + aj / (1 - aj)) * bd))
                    for q1, beta in fams:
                        disc = 1 - 4 * beta * (q1 + pib[idx])
                        u = np.where(disc > 0, (1 - np.sqrt(np.maximum(disc, 0))) / (2 * beta), np.inf)
                        u = u * (1 + 1e-6) + 1e-15
                        theta = u - pib[idx]
                        strict = theta >= q1 + beta * u ** 2
                        t = X + Y + np.where(np.isfinite(u), u, 0)[:, None] * D
                        ok = L & (disc > 0) & strict & np.all(t <= self.cap[None], 1)
                        for q in np.flatnonzero(ok):
                            i = idx[q]
                            if bounds:
                                bdv = (self.rho[gk, kk[q]] + self.rho[gj, jj[q]] + theta[q] * D[q])[vsl]
                                take = bdv.max() < best[i].max()
                                if take:
                                    best[i] = bdv
                            else:
                                take = theta[q] < best_theta[i]
                            if take:
                                best_theta[i] = theta[q]
                                prof[i] = D[q][vsl]
                            best_ok[i] = True
        self.last_prof = prof
        return best_ok, best_theta, pib, best

    # ------------------------------------------------------------------ pair test, per-element boxes (F.8)
    def _el_tables(self):
        """Own-box coefficients ``c[g, o]`` and ``chi_el[g, l, o] = eta_l . Rhat_{B[g,o]}(t~^o_g)``."""
        if hasattr(self, "chi_el"):
            return
        ng, ne = self.light_el.shape
        self.coef_el = {}
        R = np.zeros((ng, ne, self.p.nvar))
        for g in range(ng):
            for o in np.flatnonzero(self.light_el[g]):
                cf = self.term_coef(self.box_el[g, o])
                self.coef_el[g, o] = cf
                R[g, o] = self.rhat(self.tt_el[g, o], [self.el[o]], cf)[0]
        self.R_el = R                                    # Rhat_{B[g,o]}(t~^o_g), as the single used it
        self.chi_el = up(np.einsum("li,goi->glo", self.eta, R), 8)
        self.rho_el = self.tt_el - self.a[None]

    def _lam(self, gvec, Z, E, cf):
        """Scalars ``l`` with ``G_p g <= l z`` (Woodbury bound on ``G_p``; rows of ``gvec``, ``Z``, ``E``)."""
        nv = self.p.nvar
        g0 = up(up(gvec @ self.G0.T, nv) / Z, 1).max(1)
        return up(g0 + (1 + cf) * up(np.einsum("ni,ni->n", E, gvec), nv), 2)

    def _qxy(self, X, Y, coef):
        """``Q(x, y)`` per equation for rows of ``X``, ``Y`` with per-row coefficients ``coef``."""
        return self._form(X, Y, coef)

    def _gp(self, V, Zk, Zj, Ek, Ej, cf):
        """Componentwise bound on ``G_p V`` for ``V >= 0`` (rows): ``G0 V + zeta_k eta_k.V + zeta_j eta_j.V
        + z (eta_k + eta_j).V c/(1-c)`` (the Woodbury bound of C4), rounded up."""
        nv = self.p.nvar
        sk = up(np.einsum("ni,ni->n", Ek, V), nv)
        sj = up(np.einsum("ni,ni->n", Ej, V), nv)
        return up(up(V @ self.G0.T, nv) + Zk * sk[:, None] + Zj * sj[:, None]
                  + (Zk + Zj) * (cf * (sk + sj))[:, None], 4)

    @staticmethod
    def _vec_root(A, Bv, C, D, pib):
        """Smallest ``u`` with ``A + Bv u + C u^2 <= (u - pib) D`` in every component (rows), or ``inf``.

        Each component is a convex quadratic in ``u`` (``C >= 0``), so its solution set is an interval;
        the answer is the largest left end when it does not exceed the smallest right end (F.12).
        """
        b = Bv - D
        a0 = A + pib[:, None] * D
        disc = b * b - 4 * C * a0
        sq = np.sqrt(np.maximum(disc, 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            quad = C > 0
            lo = np.where(quad, (-b - sq) / (2 * C), np.where(b < 0, a0 / -b, np.where(a0 <= 0, -np.inf, np.inf)))
            hi = np.where(quad, (-b + sq) / (2 * C), np.where(b < 0, np.inf, np.where(a0 <= 0, np.inf, -np.inf)))
            # stable left root for small C: 2 a0 / (-b + sq)
            lo = np.where(quad & (b < 0), 2 * a0 / (-b + sq), lo)
            empty = quad & (disc < 0)
        lo = np.where(empty, np.inf, lo)
        hi = np.where(empty, -np.inf, hi)
        u = np.maximum(lo.max(1), 0)
        u = u * (1 + 1e-6) + 1e-15
        ok = u <= hi.min(1)
        # verify as evaluated: left side rounded up, right side rounded down
        lhs = up(A + Bv * u[:, None] + C * (u * u)[:, None], 3)
        rhs = (u - pib)[:, None] * D * (1 - 1e-12)
        ok &= np.all(lhs <= rhs, 1) & (u > pib)
        return np.where(ok, u, np.inf)

    def _scan_el(self, K, J, c, bounds, chunk=300):
        """C4 with per-element boxes (F.8), optionally with the shaped profile and both split families (F.9).

        For split ``(g, h)`` the pair box is ``B = B[g,k] + B[h,j] + w d``. Its majorant has coefficients
        ``c_B >= c[g,k], c[h,j]`` (the Hessian bounds grow with the box), so
        ``Rhat_B(t~^k) = Rhat_{B[g,k]}(t~^k) + D_k`` with ``D_k = Rhat_{c_B - c[g,k]}(t~^k) >= 0``. The
        single absorbs the first part exactly; ``G_p D_k <= lam(D_k) d`` joins ``kappa``. The profile is
        ``d = zeta_k + zeta_j`` (F1) or, with ``gain="shaped"``, a shaped ``d >= z`` (first shaped under the
        coefficients of ``B[g,k] + B[h,j] + w z``, then everything re-evaluated on the final box). The pair
        passes when the scalar quadratic of a convex or Cauchy-Schwarz split has a root ``u`` and
        ``t~^k + t~^j + u d <= B``; a second try uses ``w = 2u``.
        """
        self._el_tables()
        K, J = np.asarray(K), np.asarray(J)
        n = len(K)
        c = self.coupling(K, J) if c is None else c
        k, j = self.pos[K], self.pos[J]
        cf = c / (1 - c)
        pib = np.hypot(self.pi[k, j], self.pi[j, k]) / (1 - c)
        shaped = self.gain == "shaped"
        fams_ok = (("convex", "cs") if (shaped and self.split == "both") else (self.split,) if shaped
                   else ("convex",))
        assert self.shift != "none" or fams_ok == ("exact",), "convex / Cauchy-Schwarz splits need the PSD shift"
        best_ok = np.zeros(n, bool)
        best_theta = np.full(n, np.inf)
        best_m = np.full(n, np.inf)
        best = np.full((n, self.p.npq), np.inf) if bounds else None
        prof = np.full((n, self.p.npq), np.nan)
        Lt = self.light_el
        free = ~np.isfinite(self.cap)
        vsl = self.p.vsl
        variants = ("shaped", "neumann") if (shaped and fams_ok == ("exact",) and self.neumann) else ("shaped",)

        def box_coef(B):
            B[:, free] = np.inf
            return B, self.term_coefs(B)

        for gk, ak in enumerate(self.alphas):
            for gj, aj in enumerate(self.alphas):
                ae = 1 - ak - aj
                fams = [fm for fm in fams_ok if (fm == "cs" and max(ak, aj) < 1) or (fm == "convex" and ae >= 0.01)
                        or (fm == "exact" and ak == 1 and aj == 1)]
                if not fams:
                    continue
                phi = 1 + ak / (1 - ak) + aj / (1 - aj) if max(ak, aj) < 1 else np.inf
                cand = np.flatnonzero(Lt[gk, k] & Lt[gj, j] & (c < 1))
                for c0 in range(0, len(cand), chunk):
                    idx = cand[c0:c0 + chunk]
                    kk, jj = k[idx], j[idx]
                    Z = self.zeta[kk] + self.zeta[jj]
                    E = self.eta[kk] + self.eta[jj]
                    chk, chj = self.chi_el[gk], self.chi_el[gj]
                    kap0 = ((chk[jj, kk] + (chk[kk, kk] + chk[jj, kk]) * cf[idx]) / ak
                            + (chj[kk, jj] + (chj[jj, jj] + chj[kk, jj]) * cf[idx]) / aj)
                    tk, tj = self.tt_el[gk, kk], self.tt_el[gj, jj]
                    for variant in variants:                         # profile variants (F.12: Neumann)
                        w = 4 * pib[idx] + 1e-4
                        done = np.zeros(len(idx), bool)
                        for _ in range(2):                           # second try with a box fitted to u
                            r = np.flatnonzero(~done)
                            if not len(r):
                                break
                            Bk, Bj = self.box_el[gk, kk[r]], self.box_el[gj, jj[r]]
                            Er, cfr = E[r], cf[idx[r]]
                            B, cB = box_coef(Bk + Bj + w[r, None] * Z[r])
                            if shaped:
                                _, Dp = self.shaped_profile(Z[r], Er, cfr, coef=cB)
                                if variant == "neumann":
                                    # d = sum_n L^n d0 with L(d) = G_p 2 Q(t~^k + t~^j, d): the linear term's
                                    # per-component ratio drops below one where L contracts (any d >= z is valid)
                                    Zk_, Zj_ = self.zeta[kk[r]], self.zeta[jj[r]]
                                    Ek_, Ej_ = self.eta[kk[r]], self.eta[jj[r]]
                                    D0, Dn = Dp, Dp
                                    for _n in range(self.neumann):
                                        Dn = D0 + self._gp(2 * self._qxy(tk[r] + tj[r], Dn, cB), Zk_, Zj_, Ek_, Ej_,
                                                           cfr)
                                    Dp = np.where(np.isfinite(Dn).all(1, keepdims=True), Dn, D0)
                                B, cB = box_coef(Bk + Bj + w[r, None] * Dp)
                            else:
                                Dp = Z[r]
                            bd, _ = self._beta(Dp, Er, cfr, cB)
                            # Rhat_B(t~^k) <= Rhat_{B[g,k]}(t~^k) + D_k with D_k the (rounded-up) positive part of
                            # the difference per equation: valid for any coefficients, monotone or not
                            Dk = np.maximum(up(self.rhat(tk[r], K[idx[r]], cB) - self.R_el[gk, kk[r]], 1), 0)
                            Dj = np.maximum(up(self.rhat(tj[r], J[idx[r]], cB) - self.R_el[gj, jj[r]], 1), 0)
                            kap = kap0[r] + self._lam(Dk, Dp, Er, cfr) / ak + self._lam(Dj, Dp, Er, cfr) / aj
                            okr = np.zeros(len(r), bool)
                            umax = np.zeros(len(r))
                            for fm in fams:
                                gam = 0.0
                                if fm == "convex":
                                    q1, beta = kap, bd / ae
                                else:
                                    lxy = 2 * self._lam(self._qxy(tk[r], tj[r], cB), Dp, Er, cfr)
                                    q1, beta = kap + lxy, phi * bd
                                    if fm == "exact":            # Rhat(x+y+ud) expanded exactly: no PSD needed
                                        beta = bd
                                        gam = 2 * self._lam(self._qxy(tk[r] + tj[r], Dp, cB), Dp, Er, cfr)
                                # theta >= q1 + gam u + beta u^2 with u = pibar' + theta
                                one = 1 - gam
                                disc = one ** 2 - 4 * beta * (q1 + pib[idx[r]])
                                good = (disc > 0) & (one > 0)
                                u = np.where(good, (one - np.sqrt(np.maximum(disc, 0))) / (2 * beta), np.inf)
                                u = u * (1 + 1e-6) + 1e-15
                                theta = u - pib[idx[r]]
                                strict = theta >= q1 + gam * u + beta * u ** 2
                                sok = (disc > 0) & good & strict
                                if fm == "exact" and self.vector:
                                    # F.12: the same inequality checked component by component
                                    Zk, Zj = self.zeta[kk[r]], self.zeta[jj[r]]
                                    Ek, Ej = self.eta[kk[r]], self.eta[jj[r]]
                                    ch_kk, ch_jj = chk[:, kk[r]], chj[:, jj[r]]
                                    ir = np.arange(len(r))
                                    cfr_ = cfr[:, None]
                                    kv = (Zj * ch_kk[jj[r], ir][:, None] + Zk * ch_jj[kk[r], ir][:, None]
                                          + (Zk + Zj) * cfr_ * (ch_kk[kk[r], ir] + ch_kk[jj[r], ir]
                                                                + ch_jj[jj[r], ir] + ch_jj[kk[r], ir])[:, None])
                                    qx = self._qxy(tk[r], tj[r], cB)
                                    A = up(kv + self._gp(Dk + Dj + 2 * qx, Zk, Zj, Ek, Ej, cfr), 2)
                                    Bv = self._gp(2 * self._qxy(tk[r] + tj[r], Dp, cB), Zk, Zj, Ek, Ej, cfr)
                                    Cv = self._gp(self.rhat(Dp, None, cB), Zk, Zj, Ek, Ej, cfr)
                                    uv = self._vec_root(A, Bv, Cv, Dp, pib[idx[r]])
                                    use = np.isfinite(uv) & (~sok | (uv < u))
                                    u = np.where(use, uv, u)
                                    theta = u - pib[idx[r]]
                                    sok |= use
                                disc = np.where(sok, 1.0, -1.0)
                                t = tk[r] + tj[r] + np.where(np.isfinite(u), u, 0)[:, None] * Dp
                                ok = sok & np.all(t <= B, 1)
                                umax = np.maximum(umax, np.where(disc > 0, u, 0))
                                for q in np.flatnonzero(ok):
                                    i = idx[r[q]]
                                    if bounds:
                                        rr_ = self.rho_el[gk, kk[r[q]]] + self.rho_el[gj, jj[r[q]]]
                                        bdv = (rr_ + theta[q] * Dp[q])[vsl]
                                        take = bdv.max() < best[i].max()
                                        if take:
                                            best[i] = bdv
                                    else:
                                        mt = theta[q] * Dp[q][vsl].max()        # comparable across profiles
                                        take = mt < best_m[i]
                                        if take:
                                            best_m[i] = mt
                                    if take:
                                        best_theta[i] = theta[q]
                                        prof[i] = Dp[q][vsl]
                                    best_ok[i] = True
                                okr |= ok
                            done[r[okr | (umax == 0)]] = True
                            w[r] = np.where(umax > 0, 2 * umax, w[r])
        self.last_prof = prof
        return best_ok, best_theta, pib, best

    # ------------------------------------------------------------------ direct pair test (F.13)
    def _direct_tables(self, signed=None):
        """Per element the nonnegative factors ``F_o = |E X_o D^R_o|`` (nc x R) and ``W_o = |D^L_o W_o|``
        (R x nvar) of the Woodbury correction, enlarged by Lemma R1 when rigorous (as ``zeta``, ``eta``)."""
        signed = self.dense if signed is None else signed
        if hasattr(self, "F_el") and (not signed or hasattr(self, "Fs_el")):
            return
        p, el = self.p, self.el
        R = p.DR.shape[1]
        act = (np.arange(R)[None] < p.rank[el][:, None]).astype(float)          # used slots
        F = np.abs(np.stack([np.asarray(p.Esp @ (X @ D)) for X, D in zip(p.AU[el], p.DR[el])]))
        W = np.abs(np.einsum("ors,osj->orj", p.DL[el], p.VA[el]))
        if self.rig:
            ro = np.einsum("i,oir,ors->os", self.zhat0, np.abs(p.U[el]), np.abs(p.DR[el]))
            lo = np.einsum("ors,ois->or", np.abs(p.DL[el]), np.abs(p.Vt[el]))
            F = F + self.r0 * p.Erow[None, :, None] * ro[:, None, :]
            W = W + self.r0 * lo[:, :, None] * self.zhat0[None, None, :]
        self.F_el = up(F, 8) * act[:, None, :]
        self.W_el = up(W, 8) * act[:, :, None]
        if signed:                                      # signed factors for the dense bound (F.16, H.15)
            self.Fs_el = np.stack([np.asarray(p.Esp @ (X @ D)) for X, D in zip(p.AU[el], p.DR[el])]) * act[:, None, :]
            self.Ws_el = np.einsum("ors,osj->orj", p.DL[el], p.VA[el]) * act[:, :, None]
            self.M0 = np.asarray(p.Esp @ p.Jinv)
            self.aM0 = np.abs(self.M0)
            self.exc0 = up(np.maximum(self.G0 - self.aM0, 0.0), 2)            # Lemma R1 excess of G0 over |M0|
            # H.9: per element M0 q_o, |M0||q_o| and |M0| dq_o, and |M0| r0, so the pair's linear step needs no
            # dense product (M0 q_p = M0 q_k + M0 q_j; |M0||q_p| <= |M0||q_k| + |M0||q_j|; dq_p likewise)
            nv = p.nvar
            Q, DQ = p.q[el], p.dq[el]
            self.Mq_tab = Q @ self.M0.T
            self.Aq_tab = up(self.absM0(np.abs(Q)), nv + 2)
            self.Adq_tab = up(self.absM0(DQ), nv + 2)
            self.Ar0_tab = up(self.absM0(np.atleast_2d(p.r0))[0], nv + 2)

    def _ninv(self, K, J, signed=False):
        """Entrywise bound on ``|N^-1|`` for the normalized pair matrix ``N = D^L K_O D^R`` (8 x 8), and
        whether it holds (``rho < 1``).

        With ``R = I - N_c^-1 N`` for the exact ``N`` and the computed inverse ``N_c^-1``,
        ``||N^-1 - N_c^-1|| <= ||N_c^-1|| rho / (1 - rho)`` for ``rho >= ||R||``. ``rho`` takes the residual of
        the computed product and ``||N_c^-1|| ||N - N_c||``, where ``||N - N_c||`` is the rounding of the
        normalization bounded as in :meth:`coupling`. Unused slots (rank below 4) are identity and decoupled.
        """
        p = self.p
        n, R = len(K), p.R
        Os = (K,) if J is None else (K, J)                   # H.15: one element (its own K_oo) or a pair
        m = len(Os) * R
        M = p.Koo[np.asarray(K)] if J is None else p.pair_K(K, J)
        DLb = np.zeros((n, m, m))
        DRb = np.zeros((n, m, m))
        for b, O in enumerate(Os):
            DLb[:, b * R:(b + 1) * R, b * R:(b + 1) * R] = p.DL[O]
            DRb[:, b * R:(b + 1) * R, b * R:(b + 1) * R] = p.DR[O]
        pad = np.concatenate([np.arange(R)[None] >= p.rank[O][:, None] for O in Os], 1)
        N = DLb @ M @ DRb
        N = np.where(pad[:, :, None] | pad[:, None, :], 0.0, N)
        ii = np.arange(m)
        N[:, ii, ii] = np.where(pad, 1.0, N[:, ii, ii])
        Ni = np.linalg.inv(N)

        def nF(A):                                                        # Frobenius >= 2-norm
            return np.linalg.norm(A, axis=(1, 2))

        res = up(nF(np.eye(m)[None] - Ni @ N), 16) + gamma(16) * nF(np.abs(Ni)) * nF(np.abs(N))
        nNi = up(nF(Ni), 64)
        dN = gamma(32) * nF(np.abs(DLb) @ np.abs(M) @ np.abs(DRb))
        if self.rig:
            k = self.pos[K]
            Lk, Rk = self.Lo[k], self.Ro[k]
            if J is None:                                    # one diagonal block: the r0 error of K_oo
                dN = dN + self.r0 * Lk * Rk
            else:
                j = self.pos[J]
                Lj, Rj = self.Lo[j], self.Ro[j]
                dN = dN + self.r0 * (np.maximum(Lk * Rj, Lj * Rk) + np.maximum(Lk * Rk, Lj * Rj))
        rho = up(res + nNi * dN, 4)
        good = rho < 1
        e = np.where(good, up(nNi * rho / np.maximum(1 - rho, 1e-300), 4), np.inf)
        Nb = up(np.abs(Ni) + e[:, None, None], 2)
        if signed:
            return Nb, good, Ni
        return Nb, good

    def _gdense(self, k, j, Ks, Js):
        """F.16: the dense pair operator :class:`_PairOp`, which bounds ``|E J_p^-1| V`` keeping the cancellation
        between ``E Z0`` and the Woodbury correction. With the computed signed factors ``M0 = E Z0``,
        ``F^s = E X D^R``, ``N_c^-1``, ``W^s = D^L W`` and the rigorous tables ``G0 >= |E Z0|``, ``F >= |E X D^R|``,
        ``|N^-1| <= Nb``, ``W >= |D^L W|``, and ``P = M0 + F^s N_c^-1 W^s`` in exact arithmetic:

        ``|E J_p^-1| <= |P| + (G0 - |M0|) + (F - |F^s|) Nb W + |F^s| (Nb - |N_c^-1|) W + |F^s| |N_c^-1| (W - |W^s|)``,

        from ``XYZ - xyz = (X - x) Y Z + x (Y - y) Z + x y (Z - z)``. Only ``A = |fl(P)|`` is formed (n x nc x nvar);
        ``|P| <= A + gamma_24 (|M0| + |F^s||N_c^-1||W^s|)`` covers its rounding, and every other term is applied
        to the vector through its factors. The operator also takes the smaller of this and the factored
        ``G0 V + F Nb W V`` per coordinate (both bound the same nonnegative product). Returns ``(op, good)``."""
        Nb, good, Ni = self._ninv(Ks, Js, signed=True)
        ks = (k,) if j is None else (k, j)                   # H.15: one element's operator (j None) or a pair's
        F = np.concatenate([self.F_el[x] for x in ks], 2)
        W = np.concatenate([self.W_el[x] for x in ks], 1)
        Fs = np.concatenate([self.Fs_el[x] for x in ks], 2)
        Ws = np.concatenate([self.Ws_el[x] for x in ks], 1)
        if self.block is None:
            A = np.matmul(Fs, np.matmul(Ni, Ws))
            A += self.M0[None]
            np.abs(A, out=A)
            return _PairOp(self, A, F, W, Fs, Ws, Ni, Nb), good
        # H.5: the cancellation is kept on the rows most exposed to the pair (largest |F^s|) and the columns it
        # is most sensitive to (largest |W^s|); elsewhere |P| <= |M0| + |F^s||N_c^-1||W^s| entrywise
        nc, nv = self.M0.shape
        mr, mc = min(self.block[0], nc), min(self.block[1], nv)
        R = np.argpartition(-np.abs(Fs).sum(2), mr - 1, axis=1)[:, :mr]
        C = np.argpartition(-np.abs(Ws).sum(1), mc - 1, axis=1)[:, :mc]
        Ab = self.M0[R[:, :, None], C[:, None, :]]
        FR, WC = np.take_along_axis(Fs, R[:, :, None], 1), np.take_along_axis(Ws, C[:, None, :], 2)
        Ab += np.matmul(FR, np.matmul(Ni, WC))
        np.abs(Ab, out=Ab)
        return _PairOp(self, None, F, W, Fs, Ws, Ni, Nb, blk=(R, C, Ab, self.aM0[R[:, :, None], C[:, None, :]])), good

    def _dense_chunk(self):
        """Pairs per batch of the dense pair operator: whole operators (F.16), or blocks (H.5)."""
        nv = self.p.nvar
        if self.block is None:
            return max(1, int(1.5e6 / (self.nc * nv)))
        mr, mc = self.block
        per = 2 * mr * mc + 16 * (self.nc + nv)
        return max(1, min(256, int(4e7 / per)))

    def _up32(self, X):
        """``X`` (nonnegative) as float32, rounded up."""
        x = X.astype(np.float32)
        return np.where(x.astype(np.float64) < X, np.nextafter(x, np.float32(np.inf)), x)

    def absM0(self, V, f32=None):
        """An upper bound on ``|M0| V`` per row of ``V >= 0`` (H.9). Above ``nc x nvar = 2e5`` the product runs in
        float32 on the rounded-up inputs: ``fl32(A V) <= (1 + gamma32_(nvar+2)) A V`` for nonnegative ``A >= |M0|``,
        ``V`` (any order of summation), so ``(1 + gamma32_(nvar+2)) fl32(.)`` bounds the exact product; with
        ``u32 = 2^-24``, ``gamma32_2447 ~ 1.5e-4``. Below, the float64 product (rounded up by the callers). ``f32``
        forces one or the other."""
        nc, nv = self.aM0.shape
        if not (nc * nv > 2e5 if f32 is None else f32):
            return V @ self.aM0.T
        if not hasattr(self, "_aM0_32T"):
            self._aM0_32T = np.ascontiguousarray(self._up32(self.aM0).T)
        r = (self._up32(np.maximum(V, 0.0)) @ self._aM0_32T).astype(np.float64)
        u32 = 2.0 ** -24
        g = (nv + 2) * u32 / (1 - (nv + 2) * u32)
        return r * (1 + 2 * g) * (1 + 2 * UNIT)

    def _e0(self, V, base):
        """``exc0 V`` without the dense product (H.5): ``G0 = up(|M0| + r0 zhat Erow^T)`` gives, entrywise,
        ``exc0 <= gamma_32 |M0| + (1 + gamma_64) r0 Erow zhat^T`` (each of the five roundings in forming ``G0`` and
        ``exc0`` adds at most a few units; measured ratio to ``gamma_16, 1 + gamma_32``: below 1), so
        ``exc0 V <= gamma_32 |M0| V + (1 + gamma_64) r0 Erow (zhat . V)``;
        ``base`` is the computed ``V |M0|^T``. Zero when not rigorous (then ``G0 = |M0|``)."""
        if not self.rig:
            return np.zeros_like(base)
        nv = self.p.nvar
        z = up(V @ self.zhat0, nv)
        return up(gamma(32) * up(base, nv) + (1 + gamma(64)) * self.r0 * z[:, None] * self.p.Erow[None], 4)

    def _gp8(self, V, F, Nb, W):
        """``|E J_p^-1| V <= G0 V + F (|N^-1| (W V))`` for ``V >= 0`` (rows; ``F``, ``W`` the pair's factors)."""
        nv = self.p.nvar
        w = up(np.einsum("nrj,nj->nr", W, V), nv)
        w = up(np.einsum("nrs,ns->nr", Nb, w), 8)
        return up(up(V @ self.G0.T, nv) + up(np.einsum("ner,nr->ne", F, w), 8), 2)

    def pair_direct(self, K, J, c=None, chunk=None, iters=500, full=False):
        """Proposition F7: the super-solution Lemma applied to the pair itself, without the pair inverse.

        ``a = |E(delta_k + delta_j)| + E(err_k + err_j) + hypot(zeta_k, zeta_j) pibar' >= |y^L_p|`` (C.7), and
        ``G = G0 + F_p |N^-1| W_p >= |E J_p^-1|`` entrywise (Woodbury in the normalized coordinates, with the
        8 x 8 inverse instead of the norm bound behind ``zeta eta^T``). Per pair the box ``B`` grows from
        ``kappa a + floor`` as for single elements (F.8); the pair passes when the minimal fixed point of
        ``t = a + G Rhat_B(t)`` (both branches removed) has a strict super-solution ``t <= B``. Then the AC
        solution exists, is unique in the box, and ``|y - y^L_p| <= G Rhat_B(t)``.

        Returns ``ok`` and that bound at the PQ voltages (``inf`` where not ok). With ``full``, also the
        super-solution ``t`` (``|y| <= t``), the box ``B`` and the bound on every edge coordinate (n x nc each),
        and the centre and radius of ``y^L_p`` (``|y^L_p - yhat| <= iota``), for checks beyond voltages
        (:class:`p6bound.nonlinear.qlim.QCheck`).
        """
        self._direct_tables()
        p = self.p
        K, J = np.asarray(K), np.asarray(J)
        n = len(K)
        c = self.coupling(K, J) if c is None else c
        ok = np.zeros(n, bool)
        bound = np.full((n, p.npq), np.inf)
        if full:
            T_, B_, R_ = (np.full((n, self.nc), np.inf) for _ in range(3))
            YH, IO = np.zeros((n, self.nc)), np.full((n, self.nc), np.inf)
        free = ~np.isfinite(self.cap)
        chunk = chunk or (self._dense_chunk() if self.dense else max(1, int(4e7 / (self.nc * 8 * 8))))
        with np.errstate(over="ignore", invalid="ignore"):
            for c0 in range(0, n, chunk):
                s_ = np.arange(c0, min(n, c0 + chunk))
                s_ = s_[c[s_] < 1]
                if not len(s_):
                    continue
                Ks, Js = K[s_], J[s_]
                k, j = self.pos[Ks], self.pos[Js]
                if self.dense:
                    op, good = self._gdense(k, j, Ks, Js)
                    F = W = None
                    Nb = op                                          # carried in place of the factors
                else:
                    Nb, good = self._ninv(Ks, Js)
                    F = np.concatenate([self.F_el[k], self.F_el[j]], 2)
                    W = np.concatenate([self.W_el[k], self.W_el[j]], 1)
                pib = np.hypot(self.pi[k, j], self.pi[j, k]) / (1 - c[s_])
                yhat = p.Eapply(self.delta[k] + self.delta[j])
                iota = up(p.Eapply(self.derr[k] + self.derr[j], True)
                          + np.hypot(self.zeta[k], self.zeta[j]) * pib[:, None]
                          + 1e-15 * np.abs(yhat), 8)
                a = up(np.abs(yhat) + iota, 2)
                if self.dense:                    # F.16: the pair's own linear step, |y^L_p| = |E J_p^-1 q_p|
                    qp = p.q[Ks] + p.q[Js]
                    dqp = p.dq[Ks] + p.dq[Js] + UNIT * (np.abs(p.q[Ks]) + np.abs(p.q[Js])) + p.r0[None]
                    yl, io = op.linear(qp, dqp, kj=(k, j))
                    ad = up(np.abs(yl) + io, 2)
                    use = ad < a
                    a = np.where(use, ad, a)
                    yhat, iota = np.where(use, yl, yhat), np.where(use, io, iota)
                if full:
                    YH[s_], IO[s_] = yhat, iota
                for O in (Ks, Js):                                   # removed branches carry no remainder
                    self._zero_removed(a, O)
                ex = np.stack([Ks, Js], 1)
                B = np.minimum(self.cap[None], self.box_kappa * a + self.box_floor)
                if self.pair_start == "singles" and hasattr(self, "tt_el"):
                    # H.16: the box from the two elements' own single fixed points (alpha closest to 1) where both
                    # proved, at least the box from the linear part; the strict check decides as before
                    g1 = int(np.argmax(self.alphas))
                    both = self.light_el[g1, k] & self.light_el[g1, j]
                    Ts = self.tt_el[g1, k] + self.tt_el[g1, j]
                    B[both] = np.minimum(self.cap[None], np.maximum(B[both], self.box_kappa * Ts[both]
                                                                    + self.box_floor))
                B[:, free] = np.inf
                todo = good & np.isfinite(a).all(1)
                t = a.copy()                                        # Picard iterates: sub-solutions, warm start
                if self.pair_start == "singles" and hasattr(self, "tt_el"):
                    # H.16: warm start; the Picard iteration and the strict check are unchanged, only the start
                    t[both] = np.minimum(np.maximum(a[both], Ts[both]), B[both])
                for _ in range(self.pair_rounds):
                    idx = np.flatnonzero(todo)
                    if not len(idx):
                        break
                    coef = self.term_coefs(B[idx])
                    hit, t[idx], rem, tf = self._direct_fixed(a[idx], t[idx], ex[idx], coef, B[idx],
                                                              None if F is None else F[idx], Nb[idx],
                                                              None if W is None else W[idx], iters, tol=self.pair_tol,
                                                              perron=self.pair_perron)
                    if hit.any():
                        h = idx[hit]
                        bound[s_[h]] = up(rem[hit][:, p.vsl], 2)
                        if full:
                            T_[s_[h]], B_[s_[h]], R_[s_[h]] = tf[hit], B[h], up(rem[hit], 2)
                        ok[s_[h]] = True
                        todo[h] = False
                    for q, i in enumerate(idx):
                        if hit[q]:
                            continue
                        if np.all(B[i] >= self.cap):
                            todo[i] = False
                            continue
                        grow = self.box_kappa * t[i] + self.box_floor if np.all(t[i] < 1e3) else 2 * B[i]
                        B[i] = np.minimum(self.cap, np.maximum(grow, 1.25 * B[i]))
                        B[i, free] = np.inf
                        t[i] = np.minimum(t[i], B[i])
        if full:
            return ok, bound, T_, B_, R_, YH, IO
        return ok, bound

    # ------------------------------------------------------------------ family test (H.6)
    def _pair_a(self, K, J, c):
        """Per pair the linear term ``a >= |y^L_p|`` of :meth:`pair_direct` (factored form), the pair's ``|N^-1|``
        bound and whether it holds."""
        p = self.p
        k, j = self.pos[K], self.pos[J]
        Nb, good = self._ninv(K, J)
        pib = np.hypot(self.pi[k, j], self.pi[j, k]) / (1 - c)
        yhat = p.Eapply(self.delta[k] + self.delta[j])
        iota = up(p.Eapply(self.derr[k] + self.derr[j], True) + np.hypot(self.zeta[k], self.zeta[j]) * pib[:, None]
                  + 1e-15 * np.abs(yhat), 8)
        a = up(np.abs(yhat) + iota, 2)
        for O in (K, J):                                     # removed branches carry no remainder
            self._zero_removed(a, O)
        return a, Nb, good & (c < 1) & np.isfinite(a).all(1)

    def _family_batch(self, fams, a_m, Nb_m, iters):
        """One shared box per family ``(k, members)``: ``t`` with ``max_j a_kj + G0 Rhat_B(t) + max_j F_kj |N_kj^-1|
        W_kj Rhat_B(t) < t`` (Rhat without branch k) is a strict super-solution of every pair of the family
        (``Rhat`` without branches k and j is smaller, and ``G_kj <= G0 + F_kj |N_kj^-1| W_kj``), so each pair passes
        the lemma of :meth:`pair_direct` on that box. Returns ``ok`` and the shared bound per family."""
        p, nv = self.p, self.p.nvar
        nf = len(fams)
        kf = np.array([k for k, _ in fams])
        mem = np.concatenate([m for _, m in fams])                    # rows of the pair arrays, grouped by family
        seg = np.r_[0, np.cumsum([len(m) for _, m in fams])[:-1]]
        fam_of = np.repeat(np.arange(nf), [len(m) for _, m in fams])
        am = a_m[mem]
        op = None
        if self.dense:                                   # H.5 block operator per member, products shared per family
            Km, Jm = np.repeat(kf, [len(m) for _, m in fams]), self._J_[mem]
            op, _ = self._gdense(self.pos[Km], self.pos[Jm], Km, Jm)
            qp = p.q[Km] + p.q[Jm]
            dqp = p.dq[Km] + p.dq[Jm] + UNIT * (np.abs(p.q[Km]) + np.abs(p.q[Jm])) + p.r0[None]
            yl, io = op.linear(qp, dqp, kj=(self.pos[Km], self.pos[Jm]))
            ad = up(np.abs(yl) + io, 2)
            for O in (Km, Jm):
                self._zero_removed(ad, O)
            am = np.minimum(am, np.where(np.isfinite(ad), ad, np.inf))
        a = np.maximum.reduceat(am, seg, axis=0)
        kk = self.pos[kf]
        jm = self.pos[self._J_[mem]]
        Fk, Wk = self.F_el[kk], self.W_el[kk]                         # (nf, nc, 4), (nf, 4, nv)
        Fj, Wj, Nbm = self.F_el[jm], self.W_el[jm], Nb_m[mem]
        # Rhat without branch k, and without j too once the family is a single pair
        ex = np.stack([kf, np.array([self._J_[m[0]] if len(m) == 1 else k for k, m in fams])], 1)
        free = ~np.isfinite(self.cap)

        def GR_rows(v, rows, coef):
            R = self.rhat(v, ex[rows], coef)
            sel = np.flatnonzero(np.isin(fam_of, rows))
            loc = np.searchsorted(rows, fam_of[sel])                  # row of each member within ``rows``
            starts = np.r_[0, np.flatnonzero(np.diff(loc)) + 1]
            if op is not None:
                base = self.absM0(R)
                out = op.mv(R[loc], sel, base=base[loc], e0=self._e0(R, base)[loc])
                return np.maximum.reduceat(out, starts, axis=0)
            base = up(R @ self.G0.T, nv)
            Rm = R[loc]
            w = np.concatenate([up(np.einsum("nrj,nj->nr", Wk[fam_of[sel]], Rm), nv),
                                up(np.einsum("nrj,nj->nr", Wj[sel], Rm), nv)], 1)
            u = up(np.einsum("nrs,ns->nr", Nbm[sel], w), 8)
            corr = up(np.einsum("ner,nr->ne", Fk[fam_of[sel]], u[:, :4])
                      + np.einsum("ner,nr->ne", Fj[sel], u[:, 4:]), 8)
            mx = np.maximum.reduceat(corr, starts, axis=0)
            return up(base + mx, 2)

        ok = np.zeros(nf, bool)
        bound = np.full((nf, p.npq), np.inf)
        B = np.minimum(self.cap[None], self.box_kappa * a + self.box_floor)
        B[:, free] = np.inf
        todo = np.isfinite(a).all(1)
        t = a.copy()
        for _ in range(self.pair_rounds):
            idx = np.flatnonzero(todo)
            if not len(idx):
                break
            coef = self.term_coefs(B[idx])

            def GR(v, r, idx=idx, coef=coef):
                return GR_rows(v, idx[r], coef[r])
            hit, t[idx], rem, _ = self._direct_fixed_iter(a[idx], t[idx], None, None, B[idx], None, None, None, iters,
                                                         GR=GR)
            h = idx[hit]
            bound[h] = up(rem[hit][:, p.vsl], 2)
            ok[h] = True
            todo[h] = False
            for q, i in enumerate(idx):
                if hit[q]:
                    continue
                if np.all(B[i] >= self.cap):
                    todo[i] = False
                    continue
                grow = self.box_kappa * t[i] + self.box_floor if np.all(t[i] < 1e3) else 2 * B[i]
                B[i] = np.minimum(self.cap, np.maximum(grow, 1.25 * B[i]))
                B[i, free] = np.inf
                t[i] = np.minimum(t[i], B[i])
        return ok, bound

    def pair_family(self, K, J, fmax=64, batch=256, iters=500, stats=None, order="size"):
        """H.6: the pairs grouped by their first element ``K`` into families of at most ``fmax`` (ordered by the size
        of ``a``, so a family holds pairs of similar size), each tested with one shared box
        (:meth:`_family_batch`); a family that fails is halved, down to single pairs. ``batch``: members per call
        (families are batched so the shared products are matrix-matrix). Returns ``ok`` and the voltage remainder
        bound per pair (its family's)."""
        self._direct_tables()
        K, J = np.asarray(K), np.asarray(J)
        n = len(K)
        c = self.coupling(K, J)
        a_m, Nb_m, good = self._pair_a(K, J, c)
        self._J_ = J
        ok = np.zeros(n, bool)
        bound = np.full((n, self.p.npq), np.inf)
        size = a_m.max(1)
        where = np.argmax(a_m[:, self.p.vsl], 1)                # bus of the largest predicted voltage change
        queue = []
        for k in np.unique(K):
            m = np.flatnonzero((K == k) & good)
            m = m[np.lexsort((size[m], where[m]))] if order == "where" else m[np.argsort(size[m])]
            queue += [(int(k), m[i:i + fmax]) for i in range(0, len(m), fmax)]
        tests = 0
        while queue:
            nxt = []
            groups, cur, cnt = [], [], 0                     # batches of at most ``batch`` members
            for fm in queue:
                if cur and cnt + len(fm[1]) > batch:
                    groups.append(cur)
                    cur, cnt = [], 0
                cur.append(fm)
                cnt += len(fm[1])
            groups.append(cur)
            for fams in groups:
                okf, bf = self._family_batch(fams, a_m, Nb_m, iters)
                tests += len(fams)
                for (k, m), o, bd in zip(fams, okf, bf):
                    if stats is not None:
                        stats.setdefault("passed_by_size", {}).setdefault(len(m), [0, 0])[0 if o else 1] += 1
                    if o:
                        ok[m] = True
                        bound[m] = bd
                    elif len(m) > 1:
                        h = len(m) // 2
                        nxt += [(k, m[:h]), (k, m[h:])]
            queue = nxt
        if stats is not None:
            stats["family_tests"] = tests
        return ok, bound

    def _direct_fixed(self, a, t, ex, coef, B, F, Nb, W, iters, tol=3e-2, perron=2):
        """Picard iteration of ``t = a + G Rhat_B(t)`` from the sub-solution ``t`` (rows leave once converged or
        outside ``B``), then a strict super-solution inside ``B`` along a Perron-type vector (as in
        :meth:`_fixed`). Only the final strict inequality matters for the Lemma, so ``tol`` is loose.

        Returns ``hit``, the last iterates, ``G Rhat_B(t)`` at the super-solution and the super-solution
        (rows of ``hit``).
        """
        def GR(v, r):
            if F is None:                                             # dense operator (F.16), passed as Nb
                return Nb.mv(self.rhat(v, ex[r], coef[r]), r)
            return self._gp8(self.rhat(v, ex[r], coef[r]), F[r], Nb[r], W[r])

        if self.direct_solver != "iter":
            hit, tr, rem, tsup = self._ray(a, GR, B)
            if self.direct_solver == "ray" or hit.all():
                return hit, tr, rem, tsup
            m = np.flatnonzero(~hit)                                  # hybrid: iterate where the ray missed
            sub = (None if F is None else F[m], Nb[m], None if W is None else W[m])
            h2, t2, r2, s2 = self._direct_fixed_iter(a[m], t[m], ex[m], coef[m], B[m], *sub, iters, tol, perron)
            hit[m], tr[m], rem[m], tsup[m] = h2, t2, r2, s2
            return hit, tr, rem, tsup
        return self._direct_fixed_iter(a, t, ex, coef, B, F, Nb, W, iters, tol, perron, GR)

    def _direct_fixed_iter(self, a, t, ex, coef, B, F, Nb, W, iters, tol=3e-2, perron=2, GR=None):
        """The Picard iteration of :meth:`_direct_fixed`. ``tol`` (relative step at which the iteration stops) and the
        inflation direction (the last Picard step, then ``perron`` power steps for the rows that still fail) only
        steer the search for a candidate box: the strict check decides (H.9)."""
        n = len(a)
        if GR is None:
            def GR(v, r):
                if F is None:
                    return Nb.mv(self.rhat(v, ex[r], coef[r]), r)
                return self._gp8(self.rhat(v, ex[r], coef[r]), F[r], Nb[r], W[r])

        act = np.ones(n, bool)
        inc = np.zeros_like(t)                                        # last Picard increment (perron=0)
        for _ in range(iters):
            r = np.flatnonzero(act)
            if not len(r):
                break
            new = a[r] + GR(t[r], r)
            new = np.where(np.isfinite(new), np.minimum(new, 1e3), 1e3)
            inc[r] = np.abs(new - t[r])
            conv = np.all(np.abs(new - t[r]) <= 1e-14 + tol * new, 1)
            out = np.any(new > B[r], 1)
            t[r] = new
            if self.trace is not None:                                # diagnostics (paper3_ac_screening/scripts/v1_trace.py)
                self.trace.append(dict(kind="picard", t=t.copy(), B=B.copy(), a=a.copy()))
            act[r[conv | out]] = False
        cand = np.flatnonzero(np.all(t <= B, 1))
        hit = np.zeros(n, bool)
        rem = np.zeros_like(t)
        tsup = np.zeros_like(t)
        if not len(cand):
            return hit, t, rem, tsup
        tc = t[cand]

        def check(rows, w):
            for fac in (0.02, 0.1, 0.5):
                r = rows[~hit[cand[rows]]]
                if not len(r):
                    break
                tf = tc[r] + np.maximum(1e-12, fac * (tc[r] - a[cand[r]]).max(1, keepdims=True)) * w[r]
                g = GR(tf, cand[r])
                sf = np.all(up(a[cand[r]] + g, 1) < tf, 1) & np.all(tf <= B[cand[r]], 1)
                if self.trace is not None:
                    self.trace.append(dict(kind="check", fac=fac, rows=cand[r].copy(), tf=tf.copy(),
                                           lhs=up(a[cand[r]] + g, 1), ok=sf.copy(), w=w[r].copy()))
                hit[cand[r[sf]]] = True
                rem[cand[r[sf]]] = g[sf]
                tsup[cand[r[sf]]] = tf[sf]

        allr = np.arange(len(cand))
        # first the direction of the last Picard step (Picard is a power iteration, so it is close to the Perron
        # vector, and free); then, for the rows still failing, ``perron`` power steps
        ic = inc[cand]
        mx = ic.max(1, keepdims=True)
        check(allr, np.where(mx > 0, ic / np.maximum(mx, 1e-300), 1.0) + 1e-3)
        r = allr[~hit[cand]]
        if perron and len(r):
            w = np.ones_like(tc)
            for _ in range(perron):
                Mw = GR(tc[r] + w[r], cand[r]) - GR(tc[r] - w[r], cand[r])     # 4 Q(t, w): Rhat is quadratic
                w[r] = Mw / np.maximum(Mw.max(1, keepdims=True), 1e-300) + 1e-3
            check(r, w)
        return hit, t, rem, tsup

    def _ray(self, a, GR, B, frac=0.05):
        """Closed-form box (H.2): a strict super-solution ``t = a + sigma u`` of ``t = a + GR(t)`` without iterating.

        The Lemma needs ``GR(a + sigma u) < sigma u`` (and ``t <= B``). With the box coefficients fixed, ``Rhat_B``
        is a quadratic form and the pair operator is linear on each of its two branches, so along the direction
        ``u`` the left side is (a minimum of) quadratics in ``sigma``. The direction is the second Picard
        increment, ``u = GR(a + GR(a))`` (floored to stay positive), close to the shape of the fixed point's
        remainder. Three values ``g(0), g(1), g(2)`` of ``g(sigma) = GR(a + sigma u)`` fit the quadratic
        ``A sigma^2 + b sigma + g0`` per row, and ``A sigma^2 + (b - u) sigma + g0 < 0`` is one scalar quadratic per
        row whose solution set is an interval. The box adds ``sigma <= (B - a) / u``. ``sigma`` is taken a fraction
        ``frac`` into the intersection and the strict inequality is then checked with ``GR`` itself, as the
        iteration does, so the result is rigorous whatever the fit: the fit only proposes the box.
        Five evaluations of ``GR`` per pair.

        Returns ``hit``, a growth hint for the box (``a + lo u``, or 1e3 where no ``sigma`` works), ``GR(t)`` and
        ``t`` (rows of ``hit``).
        """
        n = len(a)
        r = np.arange(n)
        g0 = GR(a, r)
        u = GR(a + g0, r)
        u = u + 1e-3 * np.maximum(u.max(1, keepdims=True), 1e-300)
        g1 = GR(a + u, r)
        g2 = GR(a + 2.0 * u, r)
        A = 0.5 * (g0 - 2.0 * g1 + g2)
        b = 0.5 * (-3.0 * g0 + 4.0 * g1 - g2) - u
        A = np.maximum(A, 0.0)                         # convex in sigma for a nonnegative quadratic form
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            disc = b * b - 4.0 * A * g0
            sq = np.sqrt(np.maximum(disc, 0.0))
            # roots of A s^2 + b s + g0 (b < 0 needed); stable forms
            lo = np.where(b < 0, 2.0 * g0 / (-b + sq), np.inf)
            hi = np.where(A > 0, (-b + sq) / (2.0 * A), np.where(b < 0, np.inf, -np.inf))
            hi = np.minimum(hi, np.where(np.isfinite(B), (B - a) / u, np.inf))
        feas = np.all((disc > 0) & (b < 0), 1) & np.all(np.isfinite(u), 1)
        slo, shi = lo.max(1), hi.min(1)
        feas &= slo < shi
        sig = np.where(feas, slo + frac * np.minimum(shi - slo, np.maximum(slo, 1e-12)), 0.0)
        hint = np.where(feas[:, None], a + slo[:, None] * u, 1e3)
        hit = np.zeros(n, bool)
        rem = np.zeros_like(a)
        tsup = np.zeros_like(a)
        c = np.flatnonzero(feas)
        if len(c):
            tf = a[c] + sig[c, None] * u[c]
            gv = GR(tf, c)
            sf = np.all(up(a[c] + gv, 1) < tf, 1) & np.all(tf <= B[c], 1)
            hit[c[sf]] = True
            rem[c[sf]] = gv[sf]
            tsup[c[sf]] = tf[sf]
        return hit, hint, rem, tsup

    def certify(self, K, J, c=None):
        """``ok`` and the PQ voltage remainder bound of the scan (:meth:`pair`) and, for the pairs it misses,
        of :meth:`pair_direct` (with ``direct=True``). Both bound the same quantity ``|y - y^L_p|``."""
        K, J = np.asarray(K), np.asarray(J)
        c = self.coupling(K, J) if c is None else c
        ok, _, bound = self.pair(K, J, c)
        bound = np.where(ok[:, None], bound, np.inf)
        if self.direct and (~ok).any():
            m = np.flatnonzero(~ok)
            okd, bd = self.pair_direct(K[m], J[m], c[m])
            ok[m[okd]] = True
            bound[m[okd]] = bd[okd]
        return ok, bound

    def pair_theta_f1(self, K, J, c=None):
        """:meth:`pair_theta` with the F1 gain and the profile ``zeta_k + zeta_j`` (separable keys)."""
        g = self.gain
        self.gain = "pair"
        try:
            return self.pair_theta(K, J, c)
        finally:
            self.gain = g

    def pair_theta(self, K, J, c=None):
        """``ok``, the smallest valid ``theta`` over the alpha grid and ``pibar``, without bus vectors.

        For a pair that passes with split ``(g_k, g_j)``, the remainder at bus ``m`` is at most
        ``rho[g_k, k, m] + rho[g_j, j, m] + theta (zeta_k,m + zeta_j,m)``. With ``rho`` replaced by
        its maximum over the self-screening grid points (:attr:`rho_light`) the bound holds for every
        passing split, so the smallest ``theta`` can be used. Cost: O(pairs) scalars (plus one
        ``G0`` product per pair with ``gain="pair"``).
        """
        scan = self._scan_el if self.boxes == "element" else self._scan_shaped if self.gain == "shaped" else self._scan
        ok, theta, pib, _ = scan(K, J, c, bounds=False)
        return ok, theta, pib

    @property
    def rho_light(self):
        """Per element, the largest single remainder radius over the grid points where it is self-screening."""
        if self.boxes == "element":
            self._el_tables()
        light, rho = (self.light_el, self.rho_el) if self.boxes == "element" else (self.light, self.rho)
        r = np.where(light[:, :, None], rho, -np.inf).max(0)
        return np.where(np.isfinite(r), r, np.inf)

    def pair(self, K, J, c=None):
        """A priori test for pairs. Returns ``ok``, ``theta`` and the bus remainder bound.

        ``K``, ``J`` are branch indices (both in ``elements``). The convex split
        ``Rhat(x + y + z) <= Rhat(x)/alpha_k + Rhat(y)/alpha_j + Rhat(z)/alpha_e`` is chosen per
        pair from the grid. The interaction group is ``(pibar + theta)(zeta_k + zeta_j)``;
        every correction is bounded by a scalar times ``zeta_k + zeta_j``, so each split gives
        the scalar quadratic ``theta >= kappa + beta (pibar + theta)^2``, with
        ``beta = gain / alpha_e`` (:meth:`pair_gain` for ``gain="pair"``). The smallest valid
        bound is kept.
        """
        scan = self._scan_el if self.boxes == "element" else self._scan_shaped if self.gain == "shaped" else self._scan
        ok, theta, _, best = scan(K, J, c, bounds=True)
        return ok, theta, up(best, 4)


class _PairOp:
    """The dense pair operator of F.16 (:meth:`APriori._gdense`) for a batch of pairs; ``op[idx]`` is the
    operator on a subset of the batch (no copy of the dense part).

    With the computed factors ``F^s, N_c^-1, W^s``, their rigorous bounds ``F, Nb, W`` and ``P = M0 + F^s N_c^-1 W^s``:
    ``|E J_p^-1| V <= A V + gamma_24 rnd + err`` with ``rnd = |M0| V + |F^s||N_c^-1||W^s| V`` and
    ``err = exc0 V + (F - |F^s|) Nb W V + |F^s| (Nb - |N_c^-1|) W V + |F^s||N_c^-1| (W - |W^s|) V``, and
    ``|E J_p^-1| V <= (|M0| + exc0) V + F Nb W V``; ``A V`` is ``|P| V`` (whole, F.16) or, with a block (H.5),
    ``|P|`` on
    the block and ``|M0| + |F^s||N_c^-1||W^s|`` elsewhere. The absolute values and the differences are formed once."""

    def __init__(self, ap, A, F, W, Fs, Ws, Ni, Nb, rows=None, blk=None, tabs=None):
        self.ap, self.A, self.F, self.W, self.Fs, self.Ws, self.Ni, self.Nb = ap, A, F, W, Fs, Ws, Ni, Nb
        self.blk = blk                                   # H.5: (rows R, columns C, |P| and |M0| on R x C)
        self.rows = np.arange(len(F)) if rows is None else np.asarray(rows)
        if tabs is None:
            aF, aN, aW = np.abs(Fs), np.abs(Ni), np.abs(Ws)
            tabs = dict(aF=aF, aN=aN, aW=aW, dF=np.maximum(F - aF, 0.0), dN=np.maximum(Nb - aN, 0.0),
                        dW=np.maximum(W - aW, 0.0))
        self.tabs = tabs

    def __getitem__(self, idx):
        return _PairOp(self.ap, self.A, self.F, self.W, self.Fs, self.Ws, self.Ni, self.Nb, self.rows[idx], self.blk,
                       self.tabs)

    def __len__(self):
        return len(self.rows)

    @staticmethod
    def _lr(X, Y, Z, V):
        """``X (Y (Z V))`` per row for the low-rank factors (n x nc x 8, n x 8 x 8, n x 8 x nvar)."""
        return np.einsum("ner,nr->ne", X, np.einsum("nrs,ns->nr", Y, np.einsum("nsj,nj->ns", Z, V)))

    def _g(self, r):
        """Rows ``g`` and a gather of the per-pair factors on them; the gathers are kept until the rows change (the
        Picard loop asks for the same active rows on many consecutive steps)."""
        g = self.rows if r is None else self.rows[r]
        if len(g) == len(self.F) and np.array_equal(g, np.arange(len(self.F))):
            return g, lambda X: X
        key = g.tobytes()
        if getattr(self, "_ckey", None) != key:
            self._ckey, self._cval = key, {}
        cache = self._cval

        def tk(X):
            k = id(X)
            if k not in cache:
                cache[k] = X[g]
            return cache[k]
        return g, tk

    def _inner(self, V, tk):
        """The factor products shared by every bound: ``x1 = |N_c^-1||W^s| V``, ``y = Nb W V`` and
        ``x2 = (Nb - |N_c^-1|) W V + |N_c^-1| (W - |W^s|) V``."""
        t = self.tabs
        ein = np.einsum
        xa = ein("nsj,nj->ns", tk(t["aW"]), V)
        xw = ein("nsj,nj->ns", tk(self.W), V)
        xd = ein("nsj,nj->ns", tk(t["dW"]), V)
        aN = tk(t["aN"])
        return (ein("nrs,ns->nr", aN, xa), ein("nrs,ns->nr", tk(self.Nb), xw),
                ein("nrs,ns->nr", tk(t["dN"]), xw) + ein("nrs,ns->nr", aN, xd))

    def _rnd_err(self, V, r=None, base=None):
        """``(rnd, err)`` for rows ``r`` (used by :meth:`linear`); ``base >= |M0| V`` when already known."""
        ap, nv = self.ap, self.ap.p.nvar
        g, tk = self._g(r)
        x1, y, x2 = self._inner(V, tk)
        aF = tk(self.tabs["aF"])
        base = ap.absM0(V) if base is None else base
        rnd = base + np.einsum("ner,nr->ne", aF, x1)
        err = ap._e0(V, base) + np.einsum("ner,nr->ne", aF, x2) + np.einsum("ner,nr->ne", tk(self.tabs["dF"]), y)
        return up(rnd, nv + 32), up(err, nv + 32)

    def mv(self, V, r=None, base=None, e0=None):
        """Upper bound on ``|E J_p^-1| V`` for ``V >= 0`` (rows ``r``); ``base = V |M0|^T`` and ``e0 = V exc0^T`` when
        already formed (a family shares them, H.6). Every term is a nonnegative sum of products of depth below
        ``nvar + 32`` (the block rows subtract a rounded-down part from a rounded-up one)."""
        ap, nv = self.ap, self.ap.p.nvar
        g, tk = self._g(r)
        base = ap.absM0(V) if base is None else base
        e0 = ap._e0(V, base) if e0 is None else e0
        x1, y, x2 = self._inner(V, tk)
        aF, dF = tk(self.tabs["aF"]), tk(self.tabs["dF"])
        c = gamma(24)
        ein = np.einsum
        old = up(base + e0 + ein("ner,nr->ne", tk(self.F), y), nv + 32)
        if self.blk is None:                             # F.16: A = |fl(P)| whole
            AV = np.empty_like(base)
            for q, i in enumerate(g):
                AV[q] = self.A[i] @ V[q]
            tot = AV + c * base + e0 + ein("ner,nr->ne", aF, c * x1 + x2) + ein("ner,nr->ne", dF, y)
            return np.minimum(up(tot, nv + 32), old)
        # H.5: off the block A V = rnd, so the total is (1 + c) rnd + err
        tot = (1 + c) * base + e0 + ein("ner,nr->ne", aF, (1 + c) * x1 + x2) + ein("ner,nr->ne", dF, y)
        R, C, Ab, aMC = self.blk
        lo = 1 - gamma(C.shape[1] + 2)
        Rg, Cg = R[g], C[g]                               # rows R, columns C of each pair (vectorized over pairs)
        Vc = np.take_along_axis(V, Cg, 1)
        Vm = V.copy()
        np.put_along_axis(Vm, Cg, 0.0, 1)                 # V without the block's columns
        xm = ein("nrs,ns->nr", tk(self.tabs["aN"]), ein("nsj,nj->ns", tk(self.tabs["aW"]), Vm))
        aFR = np.take_along_axis(aF, Rg[:, :, None], 1)
        dFR = np.take_along_axis(dF, Rg[:, :, None], 1)
        bR = np.take_along_axis(base, Rg, 1)
        AVR = (np.maximum(up(bR, nv) - lo * ein("nrc,nc->nr", aMC[g], Vc), 0.0) + ein("ner,nr->ne", aFR, xm)
               + ein("nrc,nc->nr", Ab[g], Vc))
        totR = (AVR + c * (bR + ein("ner,nr->ne", aFR, x1)) + np.take_along_axis(e0, Rg, 1)
                + ein("ner,nr->ne", aFR, x2) + ein("ner,nr->ne", dFR, y))
        np.put_along_axis(tot, Rg, totR, 1)
        return np.minimum(up(tot, nv + 32), old)

    def linear(self, q, dq, kj=None):
        """The pair's linear step ``y^L_p = E J_p^-1 q`` with ``|q_true - q| <= dq``: centre and radius.

        The centre is ``fl(M0 q + F^s (N_c^-1 (W^s q)))``, within ``gamma_(nvar+24) (|M0| + |F^s||N_c^-1||W^s|)|q|``
        of ``P q``; then ``|E J_p^-1 q_true - P q| <= err(|q|) + |E J_p^-1| dq``. With ``kj`` (element positions of
        the pairs, ``q = q_k + q_j``, ``dq = dq_k + dq_j + u (|q_k| + |q_j|) + r0``) the dense products come from the
        per-element tables of :meth:`APriori._direct_tables`: ``M0 q = M0 q_k + M0 q_j`` (one more rounding, inside
        the ``gamma_(nvar+24)``), ``|M0||q| <= |M0||q_k| + |M0||q_j|`` and ``|M0| dq`` alike."""
        ap, nv = self.ap, self.ap.p.nvar
        g = self.rows
        lr = self._lr(self.Fs[g], self.Ni[g], self.Ws[g], q)
        if kj is None:
            yl = q @ ap.M0.T + lr
            rnd, err = self._rnd_err(np.abs(q))
            return yl, up(gamma(nv + 24) * rnd + err + self.mv(dq), 4)
        k, j = kj
        yl = ap.Mq_tab[k] + ap.Mq_tab[j] + lr
        aq = ap.Aq_tab[k] + ap.Aq_tab[j]
        rnd, err = self._rnd_err(np.abs(q), base=aq)
        bdq = up(ap.Adq_tab[k] + ap.Adq_tab[j] + UNIT * aq + ap.Ar0_tab[None], 8)
        return yl, up(gamma(nv + 24) * rnd + err + self.mv(dq, base=bdq), 4)
