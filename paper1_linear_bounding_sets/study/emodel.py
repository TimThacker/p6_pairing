"""Symmetric (energy-Hessian) linear AC model for P6 pairs.

Lossless network part with the base losses allocated as constant injections:
    W(x) = -1/2 (e'Be + f'Bf) - sum_i P_i theta_i(x) - sum_{i in PQ} Q_i ln|x_i|
with B = Im(Ybus) and (P_i, Q_i) chosen so that the solved AC base x_b is a
critical point.  PV buses carry the constraint |x_i| = V_i (Lagrange multiplier
mu_i).  One Newton step on grad W_{-O} from x_b gives, in free coordinates z,
    A_{-O} dz = U_O Sig_O z_O ,   A_{-O} = A - U_O Sig_O U_O' ,
with A = P' Hess(L) P symmetric, U_o, Sig_o the branch's network-Hessian stamp
(series: PSD rank 2; charging: NSD rank <= 4), and z_o = U_full,o' x_b.
Woodbury:  dz = A^{-1} U_O M_O^{-1} z_O,  M_O = Sig_O^{-1} - U_O' A^{-1} U_O.
"""
import numpy as np
from acmodel import ACCase


def hess_theta(e, f):
    r4 = (e * e + f * f) ** 2
    return np.array([[2 * e * f, f * f - e * e], [f * f - e * e, -2 * e * f]]) / r4


def hess_lnr(e, f):
    r4 = (e * e + f * f) ** 2
    return np.array([[f * f - e * e, -2 * e * f], [-2 * e * f, e * e - f * f]]) / r4


class EModel:
    def __init__(self, lam=1.0, name="case118", charging=True, c=None):
        c = ACCase(lam, name=name) if c is None else c
        self.c = c
        nb = c.nb
        Y, _, _ = c.ybus(())
        Y = Y.toarray()
        self.B = B = Y.imag
        V = c.V0
        self.V = V
        e, f = V.real, V.imag
        Sll = V * np.conj(1j * B @ V)          # lossless-network withdrawal at x_b
        P, Q = Sll.real, Sll.imag
        # full coordinates: [e (nb), f (nb)]
        H = np.zeros((2 * nb, 2 * nb))
        H[:nb, :nb] = -B
        H[nb:, nb:] = -B
        pq, pv = c.pq, c.pv
        for i in range(nb):
            if i == c.ref:
                continue
            idx = [i, nb + i]
            D = -P[i] * hess_theta(e[i], f[i])
            if i in c.pq_set:
                D = D - Q[i] * hess_lnr(e[i], f[i])
            else:  # PV: multiplier of 1/2(|x|^2 - V^2)
                D = D + (-Q[i] / abs(V[i]) ** 2) * np.eye(2)
            H[np.ix_(idx, idx)] += D
        self.H = H
        # free-coordinate basis
        cols = []
        self.zpos = {}
        for i in range(nb):
            if i == c.ref:
                continue
            if i in c.pq_set:
                for d in (i, nb + i):
                    v = np.zeros(2 * nb); v[d] = 1.0; cols.append(v)
            else:
                v = np.zeros(2 * nb); v[i] = -f[i] / abs(V[i]); v[nb + i] = e[i] / abs(V[i]); cols.append(v)
        self.P = np.array(cols).T                     # 2nb x nz
        self.A = self.P.T @ H @ self.P
        self.Ainv = np.linalg.inv(self.A)
        self.xfull = np.concatenate([e, f])
        # branch stamps
        self.nl = c.nl
        self.U, self.Sig, self.z = [], [], []
        for o in range(c.nl):
            Yo, _, _ = c.ybus((o,))
            Bo = B - Yo.toarray().imag               # branch contribution to Im(Y)
            a, b = int(c.f[o]), int(c.t[o])
            T = np.array([a, b])
            K2 = -Bo[np.ix_(T, T)]                   # network Hessian of w_o on (e) and (f)
            if not charging:
                # series part only: rank-one in the differential direction
                y = 1 / (c.branch[o, 2] + 1j * c.branch[o, 3])
                tau = c.branch[o, 8].real or 1.0
                bser = -y.imag
                ah = np.array([1 / tau, -1.0])
                K2 = bser * np.outer(ah, ah)
            lam_, vec = np.linalg.eigh(K2)
            keep = np.abs(lam_) > 1e-10 * np.abs(lam_).max()
            Us, Sg, zs = [], [], []
            for l, m in zip(lam_[keep], vec[:, keep].T):
                for blk in (0, nb):
                    u = np.zeros(2 * nb); u[blk + T] = m
                    Us.append(u); Sg.append(l)
            Uf = np.array(Us).T
            self.U.append(self.P.T @ Uf)
            self.Sig.append(np.array(Sg))
            self.z.append(Uf.T @ self.xfull)
        # monitored: PQ voltage magnitudes
        L = np.zeros((len(pq), 2 * nb))
        for n, i in enumerate(pq):
            L[n, i] = e[i] / abs(V[i]); L[n, nb + i] = f[i] / abs(V[i])
        self.Lv = L @ self.P                          # npq x nz
        self.Psi = self.Lv @ self.Ainv                # npq x nz

    # ---- exact pair algebra ----
    def M(self, O):
        U = np.hstack([self.U[o] for o in O])
        S = np.concatenate([self.Sig[o] for o in O])
        return np.diag(1 / S) - U.T @ self.Ainv @ U, U

    def dz(self, O):
        M, U = self.M(O)
        z = np.concatenate([self.z[o] for o in O])
        return self.Ainv @ U @ np.linalg.solve(M, z)

    def dz_direct(self, O):
        A = self.A.copy(); rhs = np.zeros(len(A))
        for o in O:
            A -= self.U[o] @ np.diag(self.Sig[o]) @ self.U[o].T
            rhs += self.U[o] @ (self.Sig[o] * self.z[o])
        return np.linalg.solve(A, rhs)

    def dV(self, O):
        return self.Lv @ self.dz(O)
