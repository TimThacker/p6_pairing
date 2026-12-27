"""Floating-point rounding in the AC enclosures, bounded instead of absorbed in a margin (plan C.8).

Every enclosure of Part C uses a computed approximate inverse ``Z`` in place of the exact
inverse of the exact model matrix ``A``. This module turns that into proven bounds.

Model of arithmetic
-------------------
IEEE double, ``fl(a op b) = (a op b)(1 + d)``, ``|d| <= u = 2^-53``. A sum of ``k`` products,
evaluated in any order, has error at most ``gamma_k`` times the sum of the absolute terms,
``gamma_k = k u / (1 - k u)`` (Higham, *Accuracy and Stability*, Sec. 3.1). Adding an exact
zero is exact, so ``k`` counts the nonzero terms only. Bounds computed in floating point from
nonnegative terms are inflated by ``up``.

Lemma R1 (approximate inverse)
------------------------------
If ``F = I - Z A`` has ``||F||_inf <= eps < 1``, then ``A`` is nonsingular and, entrywise,
``|A^-1 - Z| <= eps / (1 - eps) * 1 zhat^T`` with ``zhat_j = max_i |Z_ij|``. Proof:
``A^-1 = (I - F)^-1 Z = Z + sum_{k>=1} F^k Z`` and ``|(F^k Z)_ij| <= ||F||^k zhat_j``.

Lemma R2 (defect through a Woodbury update)
-------------------------------------------
Let ``A' = A - U S V^T`` and ``Z' = Z + X P W`` with computed ``X = fl(Z U) = Z U + dX`` and
``W = fl(V^T Z) = V^T Z + dW`` and any small matrix ``P``. Then, exactly,

    I - Z'A' = (I + X P V^T)(F - dX S V^T) + X R V^T - X P dW A',

where ``R = S - P (I - V^T X S)`` for any ``P``. When ``P`` approximates ``M^-1`` with
``M = S^-1 - V^T X`` this is ``(I - P M) S``, small; for ``P = N S``, ``N ~ (I - S V^T X)^-1``,
it is ``(I - N C) S``. The proof is direct expansion with ``Z A = I - F``, ``W A = V^T (I - F)
+ dW A`` and ``W U = V^T X - V^T dX + dW U``.
The computed ``fl(Z')`` and a representation error ``A'_true - A'`` add
``(Z' - fl(Z')) A'`` and ``fl(Z') (A'_true - A')``. Every term is a product of a few
nonnegative matrices, so ``|I - Z'A'_true| w`` is bounded by matrix-vector products; the
defect of an update never needs the ``n^3`` residual. Updates nest (pair, then a refresh).

What the bounds predict
-----------------------
The float residual of an LU-based inverse is about ``u || |Z| |L| |U| ||``, i.e. ``u cond(A)``
(Skeel) up to growth. The *proved* defect is dominated instead by the rounding of ``A``'s own
entries: ``eps0 ~ gamma_{d+16} cond_abs(A)``, with ``cond_abs = || |A^-1| A_abs ||`` taken
against the matrix of absolute terms (``|V||Y||V|`` for a power-flow Jacobian), which do not
cancel. Measured: 1.06-1.30 times that on four systems. Lemma R2 multiplies it by
``1 + || |X P V^T| ||``, and ``X P V^T = A^-1 U_O D^R C^-1 D^L V_O^T`` grows like the
exposure over ``1 - c``. The enclosure then moves by about
``2 eps/(1 - eps) zhat . Rbar(t)`` per edge, a relative change of order ``eps``. See plan C.8.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

__all__ = ["UNIT", "gamma", "up", "inverse_radius", "DenseDefect", "WoodburyDefect", "model_stamps"]

UNIT = 2.0 ** -53


def gamma(k):
    """``gamma_k = k u / (1 - k u)``."""
    k = float(k)
    return k * UNIT / (1 - k * UNIT)


def up(x, k=64):
    """Inflate a nonnegative quantity computed in floating point from at most ``k`` terms."""
    return np.asarray(x) * (1 + 2 * gamma(k + 2))


def inverse_radius(eps):
    """Lemma R1 factor ``eps / (1 - eps)`` (``inf`` if ``eps >= 1``)."""
    eps = np.asarray(eps, float)
    return np.where(eps < 1, eps / np.maximum(1 - eps, 1e-300), np.inf)


class DenseDefect:
    """Bound ``w -> |I - Z A_true| w`` from the full residual (one ``n^3`` product).

    ``Ac`` is the computed matrix and ``dA`` (dense, sparse or ``None``) an entrywise bound on
    ``|Ac - A_true|``. ``|fl(I - Z Ac) - (I - Z Ac)| <= gamma_{k+1} (I + |Z| |Ac|)``, ``k`` the
    largest number of nonzeros in a column of ``Ac`` (``n`` for a dense matrix).
    """

    def __init__(self, Z, Ac, dA=None):
        n = Z.shape[0]
        self.n = n
        self.Zabs = np.abs(Z)
        Ad = Ac.toarray() if sp.issparse(Ac) else Ac
        self.Fabs = np.abs(np.eye(n) - Z @ Ad)
        self.Aabs = sp.csr_matrix(np.abs(Ad)) if not sp.issparse(Ac) else abs(Ac).tocsr()
        self.dA = None if dA is None else (dA.tocsr() if sp.issparse(dA) else sp.csr_matrix(dA))
        # each entry of Z A sums only the nonzero terms of a column of A (products with an exact
        # zero are exact zeros, and adding them is exact), so gamma_{k+1} with k = max column nnz
        k = int(np.diff(self.Aabs.tocsc().indptr).max())
        self.g = gamma(k + 1)

    def A_apply(self, w):
        """Bound on ``|A_true| w``."""
        out = self.Aabs @ w
        if self.dA is not None:
            out = out + self.dA @ w
        return up(out, self.n)

    def apply(self, w):
        out = self.Fabs @ w + self.g * (w + self.Zabs @ (self.Aabs @ w))
        if self.dA is not None:
            out = out + self.Zabs @ (self.dA @ w)
        return up(out, 3 * self.n)

    def eps(self):
        return float(self.apply(np.ones(self.n)).max())


class WoodburyDefect:
    """Lemma R2: bound ``w -> |I - Z' A'_true| w`` for ``Z' = Z + X P W``, ``A' = A - U S V^T``.

    Parameters
    ----------
    parent : DenseDefect or WoodburyDefect for ``(Z, A)``.
    Znew : the stored ``fl(Z')``.
    U, S, V : the update (``U``, ``V`` dense ``n x r``, mostly zero; ``S`` square, any).
    X, P, W : the computed factors actually used to form ``Znew`` (``P`` any ``r x r``).
    kX, kW, kV : nonzero terms per entry of ``X = fl(Z U)``, ``W = fl(V^T Z)`` (0 if copied
        exactly, e.g. a column selection), and per column of ``V``.
    rep : ``None`` or a sparse ``n x n`` bound on ``|A'_true - (A_true - U S V^T)|``.

    The middle term is ``X R V^T`` with ``R = S - P (I - V^T X S)``, for any ``P``.
    """

    def __init__(self, parent, Znew, U, S, V, X, P, W, kX, kW, kV, rep=None):
        self.parent = parent
        self.n = Znew.shape[0]
        r = P.shape[0]
        self.Zabs = np.abs(Znew)
        self.aU, self.aS, self.aVt = np.abs(U), np.abs(S), np.abs(V).T
        self.aX, self.aP, self.aW = np.abs(X), np.abs(P), np.abs(W)
        self.gX, self.gW = gamma(kX), gamma(kW)
        self.gasm = gamma(r * r + 3 * r + 2)              # any evaluation order of Z + X P W
        I = np.eye(r)
        Cc = I - (V.T @ X) @ S
        dC = gamma(kV + r + 1) * (I + (self.aVt @ self.aX) @ self.aS)
        Rc = S - P @ Cc
        self.Rbar = up(np.abs(Rc) + gamma(r + 1) * (self.aS + self.aP @ np.abs(Cc)) + self.aP @ dC, r)
        self.rep = None if rep is None else sp.csr_matrix(rep)

    def _usv(self, w):
        return self.aU @ (self.aS @ (self.aVt @ w))

    def A_apply(self, w):
        out = self.parent.A_apply(w) + self._usv(w)
        if self.rep is not None:
            out = out + self.rep @ w
        return up(out, 8)

    def apply(self, w):
        Zp = self.parent.Zabs
        Aw = self.parent.A_apply(w) + self._usv(w)                       # |A'| w, A' = A_true - U S V^T
        t1 = self.parent.apply(w)
        if self.gX:
            t1 = t1 + self.gX * (Zp @ self._usv(w))                      # |dX| |S| |V^T| w
        t1 = t1 + self.aX @ (self.aP @ (self.aVt @ t1))                 # (I + |X P V^T|)
        t2 = self.aX @ (self.Rbar @ (self.aVt @ w))
        t3 = 0.0
        if self.gW:
            t3 = self.aX @ (self.aP @ (self.gW * (self.aVt @ (Zp @ Aw))))   # |X P| |dW| |A'| w
        t4 = self.gasm * (Zp @ Aw + self.aX @ (self.aP @ (self.aW @ Aw)))  # assembly of fl(Z')
        out = t1 + t2 + t3 + t4
        if self.rep is not None:
            out = out + self.Zabs @ (self.rep @ w)
        return up(out, 3 * self.n)

    def eps(self):
        return float(self.apply(np.ones(self.n)).max())


def model_stamps(Y, Yf, Yt, f, t):
    """Model data of plan C.8: branch stamps, leftover bus shunts, and ``|Y - Y_model|``.

    ``Y_model = sum_b T_b st_b T_b^T + diag(ysh)`` exactly, with the doubles ``st`` read from
    pandapower's ``Yf``, ``Yt``. Returns ``st`` (nl x 2 x 2), ``ysh``, ``dY`` (sparse bound
    on ``|Y - Y_model|``, rounding of the comparison included) and the bus degrees.
    """
    nb = Y.shape[0]
    nl = len(f)
    o = np.arange(nl)
    Yf, Yt, Y = sp.csr_matrix(Yf), sp.csr_matrix(Yt), sp.csr_matrix(Y)
    st = np.zeros((nl, 2, 2), complex)
    st[:, 0, 0] = np.asarray(Yf[o, f]).ravel()
    st[:, 0, 1] = np.asarray(Yf[o, t]).ravel()
    st[:, 1, 0] = np.asarray(Yt[o, f]).ravel()
    st[:, 1, 1] = np.asarray(Yt[o, t]).ravel()
    rows = np.r_[f, f, t, t]
    cols = np.r_[f, t, f, t]
    vals = np.r_[st[:, 0, 0], st[:, 0, 1], st[:, 1, 0], st[:, 1, 1]]
    acc = sp.csr_matrix((vals, (rows, cols)), shape=(nb, nb))
    acc_abs = sp.csr_matrix((np.abs(vals), (rows, cols)), shape=(nb, nb))
    ysh = Y.diagonal() - acc.diagonal()
    deg = np.bincount(rows, minlength=nb)
    gap = abs(Y - acc - sp.diags(ysh)).tocsr()
    g = gamma(int(deg.max()) + 3)
    dY = (gap + g * (abs(Y) + acc_abs + sp.diags(np.abs(ysh)))).tocsr()
    return st, ysh, dY, deg
