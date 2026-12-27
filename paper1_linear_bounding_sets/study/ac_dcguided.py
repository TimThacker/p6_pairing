"""How deep in the DC ordering is the AC worst pair?  For each AC-violated MVA
criterion, rank (by DC |flow|) of the AC-worst pair, and the AC worst cases
captured when only the DC top-q pairs of each branch are solved in AC."""
import json
import numpy as np
from study import setup
from run_all_lib import min_hitting_set
d = setup("case118")
n1 = json.load(open("ac_n1.json")); R = np.array(n1["R"])
out = {}
for lam in (0.8, 1.0):
    z = np.load(f"ac_loads_{lam}.npz")
    S, K, J = z["S"].astype(float), z["K"], z["J"]
    conv = ~np.isnan(S).any(axis=1)
    L = np.where(conv[:, None], S / R[None, :], -np.inf)
    worst = L.max(axis=0)
    viol = np.where(worst > 1)[0]
    ties = [[(int(K[i]), int(J[i])) for i in np.where(L[:, m] >= worst[m] - 1e-9)[0]] for m in viol]
    # DC flows of the same pairs
    D, f = d["D"], lam * d["f"]
    den = 1 - D[K, J] * D[J, K]
    ranks, caps = [], {q: 0 for q in (1, 2, 3, 5, 10, 20, 50)}
    solves = {q: set() for q in caps}
    for m in viol:
        v = np.abs(f[m] + ((D[m, K] + D[m, J] * D[J, K]) * f[K] + (D[m, J] + D[m, K] * D[K, J]) * f[J]) / den)
        v[(K == m) | (J == m)] = -1
        order = np.argsort(-v, kind="stable")
        rk = np.empty(len(v), int); rk[order] = np.arange(1, len(v) + 1)
        best = np.where(L[:, m] >= worst[m] - 1e-9)[0]
        r = int(rk[best].min()); ranks.append(r)
        for q in caps:
            caps[q] += int(r <= q); solves[q] |= set(order[:q].tolist())
    ranks = np.array(ranks)
    out[str(lam)] = dict(violated=len(viol), S_AC=min_hitting_set(ties),
                         rank_median=float(np.median(ranks)), rank_max=int(ranks.max()),
                         rank_p90=float(np.percentile(ranks, 90)),
                         captured={str(q): caps[q] for q in caps},
                         ac_solves={str(q): len(solves[q]) for q in solves},
                         nonconv=int((~conv).sum()))
    print(lam, out[str(lam)])
json.dump(out, open("ac_dcguided.json", "w"))
