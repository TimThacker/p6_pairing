import warnings

import numpy as np

warnings.filterwarnings("ignore")
from collections import Counter

from p6bound.linear.adjust import Adjuster
from p6bound.linear.search import setup

c = setup("case118")
D, Q, b = c["D"], c["Q"], c["b"]; worst = 0
for k in c["E"][::7]:
    Qk = np.diag(Q) - Q[:, k] ** 2 / Q[k, k]
    for j in c["E"][::5]:
        if j == k or 1 - D[k, j] * D[j, k] < 1e-9: continue
        d = (D[:, j] + D[:, k] * D[k, j]) / (1 - D[k, j] * D[j, k]); d[[k, j]] = 0
        bound = np.sqrt(np.maximum(b * Qk, 0)) / np.sqrt(b[j] * Qk[j])
        ok = bound > 1e-9
        worst = max(worst, np.max(np.abs(d[ok]) / bound[ok]))
        assert np.all(np.abs(d[~ok]) < 1e-9)
print("max |d^(k)_mj| / bound over non-bridge rows:", worst)
for lam, shed in ((1.0, False), (1.0, True)):
    rs = Adjuster(c=c, lam=lam, shed=shed).run("search")
    eq = Counter((r["witness_rows"], r["b1_bound"]) for r in rs if r["status"] == "pass_rd")
    print(lam, shed, "feasible (witness rows, |F|-1):", sorted(eq.items()))
    print("   share with equality:", sum(v for (w, bb), v in eq.items() if w == bb) / sum(eq.values()))
    un = [r["redispatch"] + r["shed"] / 100 for r in rs if r["status"] == "pass_rd"]
    print("   ||u||_1 (pu) quantiles:", np.round(np.quantile(un, [0, .5, .9, 1]), 3))
