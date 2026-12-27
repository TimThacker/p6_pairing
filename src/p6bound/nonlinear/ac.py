"""AC model: rectangular Newton-Raphson, exact Lipschitz constant of the Jacobian,
and per-pair affine-covariant Newton-Kantorovich guarantees (paper Sec. VII, eq. (14)).

Copied from ``paper1_linear_bounding_sets/study/acmodel.py``; only the case loader import changed.

* :class:`ACCase` -- solved AC base of a case at loading ``lam``; mismatch ``F``, Jacobian
  ``J``, Newton, MVA flows and the classical max-norm Kantorovich test.
* :func:`hessian_fast`, :class:`FastOmega`, :func:`cert_fast` -- the affine-covariant
  guarantee used for every pair of the IEEE 118-bus study. Because the mismatch map is
  quadratic in rectangular coordinates, its second derivative is constant and the
  Lipschitz constant ``omega`` is computed exactly from the Hessian slices.
"""
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from pandapower.pypower.makeYbus import makeYbus


class ACCase:
    def __init__(self, lam=1.0, name="case118", op=None, qlim=False):
        """``qlim``: re-solve the base with generator reactive limits (:mod:`p6bound.nonlinear.qlim`). Buses held at a
        limit become PQ at that injection, so every model built on the case (``Polar``, ``CIM``) is the
        switched model; ``qlo``, ``qhi`` and ``held`` (bus -> ``"hi"``/``"lo"``) record the limits."""
        from ..common.cases import apply_op, load_net
        if name == "case118":
            net = pn.case118()
            net.load["p_mw"] *= lam
            net.load["q_mvar"] *= lam
            net.gen["p_mw"] *= lam
            apply_op(net, op)
            pp.runpp(net)
        else:
            net = load_net(name, lam, op)
        ppc = net._ppc
        self.base = ppc["baseMVA"]
        self.bus = ppc["bus"].copy()
        self.branch = ppc["branch"].copy()
        self.gen = ppc["gen"].real.copy()
        bus = self.bus.real
        self.nb = bus.shape[0]
        self.nl = self.branch.shape[0]
        self.ref = int(np.where(bus[:, 1] == 3)[0][0])
        self.pv = np.where(bus[:, 1] == 2)[0]
        self.pq = np.where(bus[:, 1] == 1)[0]
        self.V0 = bus[:, 7] * np.exp(1j * np.deg2rad(bus[:, 8]))
        Y, _, _ = makeYbus(self.base, self.bus, self.branch)
        # specified injections from the solved base case
        S = self.V0 * np.conj(Y @ self.V0)
        self.Pspec = S.real
        self.Qspec = S.imag
        self.Vset = np.abs(self.V0)
        self.vars = np.array([i for i in range(self.nb) if i != self.ref])
        self.f = self.branch[:, 0].real.astype(int)
        self.t = self.branch[:, 1].real.astype(int)
        self.qlim = bool(qlim)
        if qlim:
            from .qlim import bus_qlim, newton_qlim
            self.qlo, self.qhi = bus_qlim(self)
            self.pv_all = self.pv.copy()
            x, conv, pv, qspec, _ = newton_qlim(self, Y, self.x_of(self.V0), self.qlo, self.qhi, tol=1e-11)
            assert conv, "the base has no solution with reactive limits"
            V = self.V_of(x)
            sw = np.setdiff1d(self.pv, pv)
            Q = (V * np.conj(Y @ V)).imag
            self.held = {int(b): ("hi" if abs(Q[b] - self.qhi[b]) <= abs(Q[b] - self.qlo[b]) else "lo") for b in sw}
            self.pv = np.asarray(pv, int)
            self.pq = np.array(sorted(set(range(self.nb)) - set(self.pv.tolist()) - {self.ref}), int)
            self.Qspec = qspec
            self.V0 = V
            S = V * np.conj(Y @ V)
            self.Pspec = S.real                                    # the slack's injection moves with the losses
            self.Qspec = np.where(np.isin(np.arange(self.nb), self.pq), qspec, S.imag)

    # ---------- network for an outage set ----------
    def ybus(self, out=()):
        br = self.branch.copy()
        for k in out:
            br[k, 10] = 0
        Y, Yf, Yt = makeYbus(self.base, self.bus, br)
        return sp.csr_matrix(Y), sp.csr_matrix(Yf), sp.csr_matrix(Yt)

    # ---------- rectangular formulation ----------
    def x_of(self, V):
        return np.concatenate([V.real[self.vars], V.imag[self.vars]])

    def V_of(self, x):
        V = self.V0.copy()
        nv = len(self.vars)
        V[self.vars] = x[:nv] + 1j * x[nv:]
        return V

    def F(self, Y, x):
        V = self.V_of(x)
        S = V * np.conj(Y @ V)
        return np.concatenate([S.real[self.vars] - self.Pspec[self.vars],
                               S.imag[self.pq] - self.Qspec[self.pq],
                               np.abs(V[self.pv]) ** 2 - self.Vset[self.pv] ** 2])

    def J(self, Y, x):
        V = self.V_of(x)
        I = Y @ V
        dVe = sp.diags(np.conj(I)) + sp.diags(V) @ np.conj(Y)
        dVf = 1j * sp.diags(np.conj(I)) - 1j * sp.diags(V) @ np.conj(Y)
        dVe = sp.csr_matrix(dVe)[:, self.vars]
        dVf = sp.csr_matrix(dVf)[:, self.vars]
        dSe = dVe.tocsr(); dSf = dVf.tocsr()
        nv = len(self.vars)
        rowsP = sp.hstack([dSe[self.vars].real, dSf[self.vars].real])
        rowsQ = sp.hstack([dSe[self.pq].imag, dSf[self.pq].imag])
        pos = {b: i for i, b in enumerate(self.vars)}
        r, c, d = [], [], []
        for n, b in enumerate(self.pv):
            r += [n, n]; c += [pos[b], nv + pos[b]]; d += [2 * V[b].real, 2 * V[b].imag]
        rowsV = sp.csr_matrix((d, (r, c)), shape=(len(self.pv), 2 * nv))
        return sp.vstack([rowsP, rowsQ, rowsV]).tocsc()

    def lipschitz(self, Y):
        """Exact max-norm Lipschitz constant of J for the quadratic map F."""
        Y = sp.csr_matrix(Y)
        G = Y.real.tocsr(); B = Y.imag.tocsr()
        isvar = np.ones(self.nb, bool); isvar[self.ref] = False
        best = 4.0  # |V|^2 rows
        absGB = (abs(G) + abs(B)).tocsr()
        for i in self.vars:
            row = absGB.getrow(i)
            off = sum(v for k, v in zip(row.indices, row.data) if k != i and isvar[k])
            best = max(best, 4 * abs(G[i, i]) + 4 * off)
            if i in self.pq_set:
                best = max(best, 4 * abs(B[i, i]) + 4 * off)
        return best

    @property
    def pq_set(self):
        if not hasattr(self, "_pqs"):
            self._pqs = set(self.pq.tolist())
        return self._pqs

    def newton(self, Y, x, tol=1e-9, maxit=30):
        for it in range(maxit):
            Fx = self.F(Y, x)
            if np.max(np.abs(Fx)) < tol:
                return x, True, it
            try:
                dx = spl.spsolve(self.J(Y, x), -Fx)
            except Exception:
                return x, False, it
            if not np.all(np.isfinite(dx)):
                return x, False, it
            x = x + dx
            if np.max(np.abs(x)) > 5:
                return x, False, it
        return x, np.max(np.abs(self.F(Y, x))) < tol, maxit

    # ---------- monitored quantities ----------
    def mva(self, Yf, Yt, V):
        Sf = V[self.f] * np.conj(Yf @ V)
        St = V[self.t] * np.conj(Yt @ V)
        return np.maximum(np.abs(Sf), np.abs(St))  # p.u.

    def certified_radius(self, Y, x0):
        """Newton-Kantorovich at x0. Returns (h, t_star, beta, eta, ell)."""
        Jd = self.J(Y, x0).toarray()
        try:
            Jinv = np.linalg.inv(Jd)
        except np.linalg.LinAlgError:
            return np.inf, np.inf, np.inf, np.inf, np.nan
        beta = np.max(np.sum(np.abs(Jinv), axis=1))
        eta = np.max(np.abs(Jinv @ self.F(Y, x0)))
        ell = self.lipschitz(Y)
        h = beta * ell * eta
        if h > 0.5:
            return h, np.inf, beta, eta, ell
        tstar = (1 - np.sqrt(1 - 2 * h)) / (beta * ell)
        return h, tstar, beta, eta, ell

    def mva_interval(self, Yf, Yt, V, t, scale=np.sqrt(2)):
        """Guaranteed max-end |S| interval (p.u.) when every e,f is within t."""
        dV = np.full(self.nb, scale * t); dV[self.ref] = 0.0
        out = []
        for Yx, ends in ((Yf, self.f), (Yt, self.t)):
            I = Yx @ V
            dI = abs(sp.csr_matrix(Yx)) @ dV
            Vend = V[ends]
            S = np.abs(Vend * np.conj(I))
            dS = dV[ends] * np.abs(I) + np.abs(Vend) * dI + dV[ends] * dI
            out.append((S - dS, S + dS))
        lo = np.maximum(out[0][0], out[1][0])
        hi = np.maximum(out[0][1], out[1][1])
        return lo, hi


def hessian_stack(c, Y):
    """Sparse (n_eq x nv^2) matrix whose row i is the flattened Hessian of F_i.
    J(x) - J(y) has row i equal to H_i (x - y)."""
    nv = 2 * len(c.vars)
    x0 = c.x_of(c.V0)
    J0 = c.J(Y, np.zeros(nv) + 0).toarray()  # value at x = 0 (slack terms only)
    rows, cols, vals = [], [], []
    for b in range(nv):
        e = np.zeros(nv); e[b] = 1.0
        Db = (c.J(Y, e).toarray() - J0)          # column b of every Hessian
        i, a = np.nonzero(np.abs(Db) > 1e-14)
        rows += i.tolist(); cols += (a * nv + b).tolist(); vals += Db[i, a].tolist()
    return sp.csr_matrix((vals, (rows, cols)), shape=(J0.shape[0], nv * nv))


def affine_cert(c, Y, x0, Hs):
    """Affine-covariant Newton-Kantorovich (Deuflhard): omega bounds
    ||J(x0)^-1 (J(x)-J(y))|| / ||x-y|| in the max-norm. Returns h, t*, eta, omega."""
    Jd = c.J(Y, x0).toarray()
    Jinv = np.linalg.inv(Jd)
    nv = Jd.shape[0]
    M = (Hs.T @ Jinv.T).T                         # (nv x nv^2): row r = sum_i Jinv[r,i] H_i
    M = np.abs(np.asarray(M)).reshape(nv, nv, nv).sum(axis=(1, 2))
    omega = M.max()
    eta = np.max(np.abs(Jinv @ c.F(Y, x0)))
    h = omega * eta
    if h > 0.5:
        return h, np.inf, eta, omega
    return h, (1 - np.sqrt(1 - 2 * h)) / omega, eta, omega


def affine_cert2(c, Y, x0, Hs):
    """Affine-covariant Newton-Kantorovich in the Euclidean norm.
    omega = || T ||_2 where T maps delta to J(x0)^{-1} J_lin(delta) (Frobenius
    norm, which bounds the spectral norm). Returns h, t*, eta, omega."""
    Jd = c.J(Y, x0).toarray()
    Jinv = np.linalg.inv(Jd)
    nv = Jd.shape[0]
    M = np.asarray((Hs.T @ Jinv.T).T).reshape(nv * nv, nv)   # rows (r,a), cols b
    G = M.T @ M
    omega = np.sqrt(np.linalg.eigvalsh(G)[-1])
    eta = np.linalg.norm(Jinv @ c.F(Y, x0))
    h = omega * eta
    if h > 0.5:
        return h, np.inf, eta, omega
    return h, (1 - np.sqrt(1 - 2 * h)) / omega, eta, omega


class FastOmega:
    """Same omega as affine_cert2, computed as lambda_max(sum_a N_a^T P N_a)
    with P = J^-T J^-1 and N_a[i, b] = H_i[a, b] (sparse)."""
    def __init__(self, Hs, nv):
        self.nv = nv
        Hs = Hs.tocoo()
        i, flat, v = Hs.row, Hs.col, Hs.data
        a, b = flat // nv, flat % nv
        self.groups = []
        order = np.argsort(a)
        a, b, i, v = a[order], b[order], i[order], v[order]
        cuts = np.flatnonzero(np.diff(a)) + 1
        for ii, bb, vv in zip(np.split(i, cuts), np.split(b, cuts), np.split(v, cuts)):
            self.groups.append((ii, bb, vv))

    def omega(self, Jinv):
        P = Jinv.T @ Jinv
        G = np.zeros((self.nv, self.nv))
        for ii, bb, vv in self.groups:
            sub = P[np.ix_(ii, ii)] * np.outer(vv, vv)
            np.add.at(G, (bb[:, None], bb[None, :]), sub)
        return np.sqrt(max(np.linalg.eigvalsh(G)[-1], 0.0))


def cert_fast(c, Y, x0, fo):
    Jinv = np.linalg.inv(c.J(Y, x0).toarray())
    om = fo.omega(Jinv)
    step = -Jinv @ c.F(Y, x0)
    eta = np.linalg.norm(step)
    h = om * eta
    t = (1 - np.sqrt(1 - 2 * h)) / om if h <= 0.5 else np.inf
    return h, t, eta, om, step


def hessian_fast(c, Y):
    """Closed-form Hessian stack (same layout as hessian_stack)."""
    nvb = len(c.vars); nv = 2 * nvb
    pos = -np.ones(c.nb, int); pos[c.vars] = np.arange(nvb)
    Yc = sp.coo_matrix(Y)
    I, K, y = Yc.row, Yc.col, Yc.data
    G, B = y.real, y.imag
    rows, cols, vals = [], [], []
    def add(r, a, b, v):
        rows.append(r); cols.append(a * nv + b); vals.append(v)
    qrow = -np.ones(c.nb, int); qrow[c.pq] = nvb + np.arange(len(c.pq))
    for i, k, g, bb in zip(I, K, G, B):
        if pos[i] < 0 or pos[k] < 0:
            continue
        ei, fi, ek, fk = pos[i], nvb + pos[i], pos[k], nvb + pos[k]
        rp = pos[i]
        if i == k:
            add(rp, ei, ei, 2 * g); add(rp, fi, fi, 2 * g)
            if qrow[i] >= 0:
                add(qrow[i], ei, ei, -2 * bb); add(qrow[i], fi, fi, -2 * bb)
            continue
        for (a, b, v) in ((ei, ek, g), (fi, fk, g), (fi, ek, bb), (ei, fk, -bb)):
            add(rp, a, b, v); add(rp, b, a, v)
        if qrow[i] >= 0:
            for (a, b, v) in ((ei, ek, -bb), (fi, fk, -bb), (fi, ek, g), (ei, fk, -g)):
                add(qrow[i], a, b, v); add(qrow[i], b, a, v)
    base_v = nvb + len(c.pq)
    for n, b_ in enumerate(c.pv):
        add(base_v + n, pos[b_], pos[b_], 2.0); add(base_v + n, nvb + pos[b_], nvb + pos[b_], 2.0)
    H = sp.csr_matrix((vals, (rows, cols)), shape=(nv, nv * nv))
    H.sum_duplicates()
    return H
