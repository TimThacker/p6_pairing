import json, time, sys, pickle
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from study import setup, brute_force, Searcher, work_bound

CASES = sys.argv[1].split(",") if len(sys.argv) > 1 else []
LAMS = [0.6, 0.7, 0.8, 0.9, 1.0]
EPS_SWEEP = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
EPS0 = 0.02
LAM0 = 0.8
BF_LAMS = {"case2869pegase": [0.8]}


def min_hitting_set(tie_sets):
    """Exact minimum number of pairs meeting every tie set (envelope minimum)."""
    import scipy.sparse as _sp
    pairs = sorted({p for T in tie_sets for p in T})
    if not pairs:
        return 0
    idx = {p: i for i, p in enumerate(pairs)}
    rows = sorted({tuple(sorted(idx[p] for p in set(T))) for T in tie_sets})
    # a tie set of size one forces its pair; this shrinks the program a lot
    r_i = [r for r, T in enumerate(rows) for _ in T]
    c_i = [c for T in rows for c in T]
    A = _sp.csr_array((np.ones(len(c_i)), (r_i, c_i)), shape=(len(rows), len(pairs)))
    res = milp(c=np.ones(len(pairs)), integrality=np.ones(len(pairs)),
               bounds=Bounds(0, 1), constraints=LinearConstraint(A, lb=1))
    return int(round(res.fun))


