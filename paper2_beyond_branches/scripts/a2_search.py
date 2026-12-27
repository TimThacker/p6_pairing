import json
import sys
import time
import warnings

warnings.filterwarnings("ignore")
from p6bound.linear.elements import MixedSearcher, dc_generator_data, mixed_brute_force
from p6bound.linear.hitting import min_hitting_set
from p6bound.linear.search import setup

name = sys.argv[1] if len(sys.argv) > 1 else "case118"
c = dc_generator_data(setup(name))
res = {}
for lam in (0.8, 1.0):
    t = time.time(); bf, nbf = mixed_brute_force(c, lam); tb = time.time() - t
    R = c["R"]
    viol = {k: v for k, v in bf.items() if v[0] > R[k[0]] + 1e-12}
    for eps in (0.02, 0.05):
        ms = MixedSearcher(c, eps, lam)
        t = time.time(); ne = 0; mism = 0; found = {}
        for (m, s) in bf:
            best, arg, n, ties = ms.search(m, s, collect_ties=True)
            ne += n
            if (m, s) in viol:
                ok = abs(best - viol[(m, s)][0]) <= 1e-9 * max(1, abs(best)) and set(ties) == set(viol[(m, s)][1])
                mism += not ok
                found[(m, s)] = ties
            else:
                mism += best > R[m] + 1e-12
        ts = time.time() - t
        fam = {}
        for v in viol.values():
            for p in v[1]:
                fam[p[0]] = fam.get(p[0], 0) + 1
        S = min_hitting_set([v[1] for v in viol.values()])
        print(f"{name} lam={lam} eps={eps}: violated {len(viol)}, |S*| {S}, worst-pair families {fam}, "
              f"brute evals {nbf}, search evals {ne}, reduction {nbf/ne:.0f}, mismatches {mism}, t_bf {tb:.1f}s t_search {ts:.1f}s")
        res[f"{lam}_{eps}"] = dict(violated=len(viol), S=int(S), families=fam, bf_evals=int(nbf), evals=int(ne), mism=int(mism))
json.dump(res, open(f"paper2_beyond_branches/results/mixed_{name}.json", "w"))
