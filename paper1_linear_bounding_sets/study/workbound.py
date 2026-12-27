import json, sys
import numpy as np
from study import setup, Searcher, work_bound, count_bound
name = sys.argv[1]; eps = float(sys.argv[2]); lam = 0.8
c = setup(name); S = Searcher(c, eps, lam); res, _ = S.run()
per = []
for (m, s), v in res.items():
    B, mu, r = work_bound(c, lam, eps, m, s)
    per.append([m, s, v[2], v[3], -1 if B is None else B, mu, r, count_bound(c, lam, eps, m, s)])
json.dump(per, open(f"work_{name}_{eps}.json", "w"))
P = np.array(per, float); ok = P[:, 4] >= 0
npairs = int((~c["island"]).sum())
print(name, eps, 'crit', len(P), 'closed-form bounded', ok.sum(), 'viol', int(np.sum(P[ok, 2] > P[ok, 4])),
      'median closed', np.median(P[ok, 4]), 'count viol', int(np.sum(P[:, 2] > P[:, 7])),
      'sum act', P[:, 2].sum(), 'sum count', P[:, 7].sum(), 'median count', np.median(P[:, 7]), 'pairs', npairs)
