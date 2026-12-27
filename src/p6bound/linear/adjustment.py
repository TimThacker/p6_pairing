"""Adjustment between contingencies and the Helly witness bound (paper Sec. VI, Theorem 6).

After the first contingency ``k`` the operator may adjust controls ``u`` inside a
polyhedron ``U_k`` (ramp and unit limits, power balance). The first contingency *passes*
when one ``u`` satisfies every post-``(k, j)`` row ``sigma f^{k,u,j}_m <= R_m``.

Theorem 6 says that with ``d = dim aff U_k``:

(i) an infeasible problem has an infeasible sub-system of at most ``d + 1`` rows
    (Helly's theorem);
(ii) a feasible problem has at most ``d`` rows that fix its optimal value
    (KKT + Caratheodory).

The full IEEE 118 study is ``paper1_linear_bounding_sets/study/redispatch.py`` (results in
``paper1_linear_bounding_sets/results/redispatch_*.json``). This module has the small, generic LP helpers used in the
notebook to show the theorem on toy problems.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

__all__ = ["feasible", "deletion_filter", "kkt_witness", "interval_example"]


def feasible(A_ub, b_ub, bounds, A_eq=None, b_eq=None):
    """True if ``{u : A_ub u <= b_ub, A_eq u = b_eq, bounds}`` is nonempty."""
    if len(A_ub) == 0:
        A_ub = None
        b_ub = None
    r = linprog(np.zeros(len(bounds)), A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                bounds=bounds, method="highs")
    return r.status == 0


def deletion_filter(A_ub, b_ub, bounds, A_eq=None, b_eq=None):
    """Irreducible infeasible subsystem (IIS) of the rows, by Chinneck's deletion filter.

    Drop each row in turn; if the rest is still infeasible the row is not needed.
    Returns the indices of the rows that remain. By Helly's theorem there are at most
    ``d + 1`` of them, ``d`` the dimension of the affine hull of the control set.
    """
    A_ub = np.asarray(A_ub, float)
    b_ub = np.asarray(b_ub, float)
    keep = list(range(len(b_ub)))
    if feasible(A_ub, b_ub, bounds, A_eq, b_eq):
        return None
    for i in list(keep):
        trial = [r for r in keep if r != i]
        if not feasible(A_ub[trial], b_ub[trial], bounds, A_eq, b_eq):
            keep = trial
    return keep


def kkt_witness(cost, A_ub, b_ub, bounds, A_eq=None, b_eq=None, tol=1e-9):
    """Solve the LP and return ``(x, value, rows with nonzero multipliers)``.

    The rows with nonzero multipliers are a witness for the optimal value: the LP with only
    those rows (and the control set) has the same optimum. Theorem 6(ii) bounds a minimal
    such set by ``d``.
    """
    r = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if r.status != 0:
        return None, None, None
    lam = r.ineqlin.marginals
    return r.x, r.fun, np.flatnonzero(np.abs(lam) > tol)


def interval_example():
    """Paper Sec. VI: ``U_k = [-1, 1]`` and two second contingencies requiring
    ``u >= 1/2`` and ``u <= -1/2``. Each passes alone; together they fail.

    Returns ``(A_ub, b_ub, bounds)`` in the form ``A u <= b``.
    """
    A = np.array([[-1.0], [1.0]])
    b = np.array([-0.5, -0.5])
    return A, b, [(-1.0, 1.0)]
