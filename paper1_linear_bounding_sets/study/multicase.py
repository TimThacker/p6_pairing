"""Minimum bounding set over a finite envelope of study cases (Definition 1 with
|Theta| > 1): three loading levels and one alternative dispatch."""
import sys, json
import numpy as np
from study import setup, brute_force, Searcher
from run_all_lib import min_hitting_set

name = sys.argv[1]
c = setup(name)
R, H = c["R"], c["H"]
gb, pg, pmax = c["gbus"], c["pg"], c["pmax"]
cases = {}
for lam in (0.6, 0.8, 1.0):
    cases[f"load {lam}"] = lam * c["f"]
# alternative dispatch at lambda = 0.8: 20% of output re-allocated in proportion to capacity
lam = 0.8
pg_alt = lam * (0.8 * pg + 0.2 * pg.sum() * pmax / pmax.sum())
dP = np.zeros(c["nb"]); np.add.at(dP, gb, pg_alt - lam * pg)
cases["alt. dispatch 0.8"] = lam * c["f"] + H @ dP
out = dict(name=name, cases={})
allties, per_case = [], {}
for tag, f in cases.items():
    cc = dict(c); cc["f"] = f
    cc["S"] = np.zeros(c["nl"]); E = c["E"]
    cc["S"][E] = f[E] / np.sqrt(c["b"][E] * (1 - c["dPhi"][E]))
    bf, nviol, _ = brute_force(cc, 1.0)
    vk = [k for k, v in bf.items() if v[0] > R[k[0]] + 1e-12]
    ties = [frozenset(bf[k][3]) for k in vk]
    # the search on this case must agree
    S = Searcher(cc, 0.02, 1.0); res, _ = S.run()
    bad = sum(1 for k in vk if k not in res or abs(res[k][0] - bf[k][0]) > 1e-8)
    smin = min_hitting_set([list(t) for t in ties])
    per_case[tag] = ties
    allties += ties
    out["cases"][tag] = dict(violated=len(vk), S_min=smin, mismatches=bad,
                             n1_max_loading=float(np.max(np.abs(f[:, None] + np.nan_to_num(c["D"][:, E]) * f[E][None, :]) / R[:, None])))
    print(tag, out["cases"][tag], flush=True)
out["sum_S"] = sum(v["S_min"] for v in out["cases"].values())
out["S_envelope"] = min_hitting_set([list(t) for t in allties])
out["union_pairs"] = len(set().union(*[set().union(*t) if t else set() for t in per_case.values()]))
# pairs shared by at least two cases' tie sets
print(out["sum_S"], out["S_envelope"])
json.dump(out, open(f"multicase_{name}.json", "w"))
