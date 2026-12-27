"""Low-rank outage models (paper Definition 2, Theorems 4 and 5).

A low-rank outage model has a symmetric positive definite system matrix ``H`` and, for
every contingency element ``o``, a *branch term* ``U_o Sigma_o U_o^T`` (``Sigma_o`` diagonal,
nonsingular) and a vector ``z_o``. After the outage set ``O`` the state change solves

    (H - U_O Sigma_O U_O^T) dz = U_O Sigma_O z_O .

The DC model is one: ``H`` is the grounded Laplacian, ``U_o = a_o``, ``Sigma_o = b_o`` and
``z_o = a_o^T theta``. The energy model (:mod:`p6bound.linear.energy`) is another.

This module is a small, dense, readable implementation meant for the notebooks and
tests. :mod:`p6bound.linear.energy` holds the vectorized version used on large systems.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["LowRankModel", "inertia", "dc_as_lowrank"]


def inertia(M, tol=1e-10):
    """Inertia ``(n_plus, n_minus, n_zero)`` of a symmetric matrix."""
    w = np.linalg.eigvalsh((M + M.T) / 2)
    scale = max(1.0, np.abs(w).max())
    return (int((w > tol * scale).sum()), int((w < -tol * scale).sum()),
            int((np.abs(w) <= tol * scale).sum()))


@dataclass
class LowRankModel:
    """Dense low-rank outage model.

    Parameters
    ----------
    H : (n, n) array
        Symmetric positive definite system matrix.
    U : list of (n, r_o) arrays
        Factors of the branch terms.
    Sig : list of (r_o,) arrays
        Diagonals of ``Sigma_o`` (all nonzero). Positive for semidefinite branch terms.
    z : list of (r_o,) arrays
        The vectors ``z_o``; the released injection is ``U_o Sigma_o z_o``.
    """

    H: np.ndarray
    U: list
    Sig: list
    z: list
    Hinv: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.H = 0.5 * (self.H + self.H.T)
        self.Hinv = np.linalg.inv(self.H)
        self.n = self.H.shape[0]

    # ------------------------------------------------------------------ basics
    def branch_term(self, o):
        return self.U[o] @ np.diag(self.Sig[o]) @ self.U[o].T

    def H_minus(self, O):
        Hm = self.H.copy()
        for o in O:
            Hm -= self.branch_term(o)
        return Hm

    def rhs(self, O):
        return sum(self.U[o] @ (self.Sig[o] * self.z[o]) for o in O)

    def stack(self, O):
        U = np.hstack([self.U[o] for o in O])
        S = np.concatenate([self.Sig[o] for o in O])
        z = np.concatenate([self.z[o] for o in O])
        return U, S, z

    # ------------------------------------------------------------------ Theorem 4
    def K(self, O):
        """``K_O = Sigma_O^-1 - U_O^T H^-1 U_O`` (order r_k + r_j)."""
        U, S, _ = self.stack(O)
        return np.diag(1 / S) - U.T @ self.Hinv @ U

    def haynsworth(self, O):
        """Both sides of ``In(K_O) = In(Sigma_O) + In(H_-O) - (n,0,0)``.

        Returns ``(In(K_O), In(Sigma_O) + In(H_-O) - (n, 0, 0))``.
        """
        _, S, _ = self.stack(O)
        iK = inertia(self.K(O))
        iS = inertia(np.diag(S))
        iH = inertia(self.H_minus(O))
        rhs = (iS[0] + iH[0] - self.n, iS[1] + iH[1], iS[2] + iH[2])
        return iK, rhs

    def collapses(self, O):
        """Collapse test: True unless ``K_O`` has the inertia of ``Sigma_O`` (then ``H_-O > 0``)."""
        _, S, _ = self.stack(O)
        return inertia(self.K(O)) != inertia(np.diag(S))

    def dz(self, O):
        """Pair formula ``dz = H^-1 U_O K_O^-1 z_O`` (Woodbury)."""
        U, _, z = self.stack(O)
        return self.Hinv @ U @ np.linalg.solve(self.K(O), z)

    def dz_direct(self, O):
        """Direct solve of ``H_-O dz = U_O Sigma_O z_O`` (validation)."""
        return np.linalg.solve(self.H_minus(O), self.rhs(O))

    # ------------------------------------------------------------------ normalization
    def normal(self, o):
        """``D_o = |K_oo|^-1/2`` and ``Omega_o = sign(K_oo)`` (spectral functions)."""
        w, v = np.linalg.eigh(self.K([o]))
        D = v @ np.diag(1 / np.sqrt(np.abs(w))) @ v.T
        Om = v @ np.diag(np.sign(w)) @ v.T
        return D, Om

    def stress(self, o):
        """Outage stress ``s_o = D_o z_o``."""
        D, _ = self.normal(o)
        return D @ self.z[o]

    def exposure(self, o, ell):
        """Exposure ``gamma_o = D_o U_o^T H^-1 ell`` of the monitored functional ``ell``."""
        D, _ = self.normal(o)
        return D @ self.U[o].T @ self.Hinv @ ell

    def G(self, k, j):
        """Normalized coupling block ``G_kj = -D_k U_k^T H^-1 U_j D_j``."""
        Dk, _ = self.normal(k)
        Dj, _ = self.normal(j)
        return -Dk @ self.U[k].T @ self.Hinv @ self.U[j] @ Dj

    def coupling(self, k, j):
        """``c_kj = ||G_kj||_2``."""
        return float(np.linalg.norm(self.G(k, j), 2))

    def C(self, k, j):
        """``C = D_O K_O D_O = [[Omega_k, G], [G^T, Omega_j]]``."""
        _, Omk = self.normal(k)
        _, Omj = self.normal(j)
        G = self.G(k, j)
        return np.block([[Omk, G], [G.T, Omj]])

    # ------------------------------------------------------------------ Theorem 5
    def pair_value(self, k, j, ell):
        """``ell^T dz^{kj}`` computed as ``gamma^T C^-1 s``."""
        g = np.concatenate([self.exposure(k, ell), self.exposure(j, ell)])
        s = np.concatenate([self.stress(k), self.stress(j)])
        return float(g @ np.linalg.solve(self.C(k, j), s))

    def single_value(self, o, ell):
        """``ell^T dz^o = gamma_o^T Omega_o s_o``."""
        _, Om = self.normal(o)
        return float(self.exposure(o, ell) @ Om @ self.stress(o))

    def interaction_check(self, k, j, ell):
        """Interaction term and the Theorem 5 bounds for one pair and functional."""
        c = self.coupling(k, j)
        g = np.concatenate([self.exposure(k, ell), self.exposure(j, ell)])
        s = np.concatenate([self.stress(k), self.stress(j)])
        pair = float(ell @ self.dz([k, j]))
        inter = pair - self.single_value(k, ell) - self.single_value(j, ell)
        gs = np.linalg.norm(g) * np.linalg.norm(s)
        out = dict(c=c, pair=pair, interaction=inter, gs=gs)
        if c < 1:
            out.update(bound_inter=c / (1 - c) * gs, bound_pair=gs / (1 - c))
        else:
            out.update(bound_inter=np.inf, bound_pair=np.inf)
        return out


def dc_as_lowrank(c):
    """Express a DC case (dict with ``A, b, f, ref``) as a :class:`LowRankModel`.

    ``H`` is the grounded Laplacian, ``U_o = a_o`` (slack column removed), ``Sigma_o = b_o``,
    ``z_o = a_o^T theta``. Monitoring branch ``m`` uses ``ell = b_m a_m``.
    """
    keep = [i for i in range(c["nb"]) if i != c["ref"]]
    Ar = c["A"][:, keep]
    b = c["b"]
    H = Ar.T @ (b[:, None] * Ar)
    th = np.linalg.solve(H, Ar.T @ c["f"])
    U = [Ar[o][:, None] for o in range(c["nl"])]
    Sig = [np.array([b[o]]) for o in range(c["nl"])]
    z = [np.array([Ar[o] @ th]) for o in range(c["nl"])]
    model = LowRankModel(H, U, Sig, z)
    model.ell = lambda m: b[m] * Ar[m]
    return model
