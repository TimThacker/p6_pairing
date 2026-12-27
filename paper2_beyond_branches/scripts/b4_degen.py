import warnings

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.linear.adjust import Adjuster
from p6bound.linear.search import setup

c = setup("case_illinois200")
ad = Adjuster(c=c, lam=1.0, shed=True)
orig_solve = ad._solve
log = []
def spy(A, bub):
    out = orig_solve(A, bub)
    log.append((A, bub, out))
    return out
ad._solve = spy
bad = 0
for k in c["E"]:
    log.clear()
    r = ad.first(int(k), "search")
    if r["status"] != "pass_rd" or r["witness_rows"] <= r["b1_bound"]:
        continue
    A, bub, (u, ok, duals, free) = log[-1]
    G, L = ad.G, ad.L
    x = np.r_[np.maximum(u[:G], 0), np.maximum(-u[:G], 0), u[G:]]
    ub = np.r_[np.maximum(ad.hi, 0), np.maximum(-ad.lo, 0), ad.pdl]
    at_bound = np.sum((x <= 1e-9) | (x >= ub - 1e-9))
    Aub = np.hstack([A[:, :G], -A[:, :G], A[:, G:]])
    act_rows = np.sum(np.abs(Aub @ x - bub) <= 1e-8)
    n = len(x)
    print(f"k={k}: witness {r['witness_rows']} > |F|-1={r['b1_bound']}; n={n}, active bounds {at_bound}, active rows {act_rows}, "
          f"eq 1 -> active total {at_bound+act_rows+1} vs n {n}: degenerate={at_bound+act_rows+1>n}")
    bad += 1
print("violations", bad)
