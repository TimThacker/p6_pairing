"""Exact minimum hitting set of tie sets (paper Sec. II, "minimum bounding set").

When every violated criterion has a unique worst pair, the minimum bounding set S* is
just the set of those pairs. When several pairs tie for the worst value of a criterion,
S* must contain *at least one* pair of every tie set; the smallest such set is a minimum
hitting set, solved exactly here as a 0/1 integer program with ``scipy.optimize.milp``.
"""
from __future__ import annotations

import numpy as np

__all__ = ["min_hitting_set", "min_hitting_set_pairs"]


def min_hitting_set_pairs(tie_sets):
    """Return one minimum hitting set (a set of pairs) of the given tie sets."""
    import scipy.sparse as sp
    from scipy.optimize import Bounds, LinearConstraint, milp

    pairs = sorted({tuple(p) for T in tie_sets for p in T})
    if not pairs:
        return set()
    idx = {p: i for i, p in enumerate(pairs)}
    rows = sorted({tuple(sorted(idx[tuple(p)] for p in set(map(tuple, T)))) for T in tie_sets})
    r_i = [r for r, T in enumerate(rows) for _ in T]
    c_i = [c for T in rows for c in T]
    A = sp.csr_array((np.ones(len(c_i)), (r_i, c_i)), shape=(len(rows), len(pairs)))
    res = milp(c=np.ones(len(pairs)), integrality=np.ones(len(pairs)),
               bounds=Bounds(0, 1), constraints=LinearConstraint(A, lb=1))
    return {pairs[i] for i in np.flatnonzero(res.x > 0.5)}


def min_hitting_set(tie_sets):
    """Size of the minimum hitting set (``|S*|``), as reported in the paper's tables."""
    return len(min_hitting_set_pairs(tie_sets))
