import json, sys
import numpy as np
from study import setup, Searcher
out = {}
for name in sys.argv[1].split(","):
    c = setup(name); lam = 0.8
    S = Searcher(c, 0.02, lam); res, _ = S.run()
    f = lam * c["f"]; R = c["R"]
    ranks = []
    for (m, s), (L, arg, *_ ) in res.items():
        if L <= R[m] + 1e-12: continue
        E = c["E"][c["E"] != m]
        imp = s * c["D"][m, E] * f[E]
        order = E[np.argsort(-imp)]
        pos = {int(e): i + 1 for i, e in enumerate(order)}
        k, j = arg
        ranks.append(max(pos[k], pos[j]))
    r = np.array(ranks)
    out[name] = dict(n=len(r), gt10=int((r > 10).sum()), gt50=int((r > 50).sum()), maxr=int(r.max()), median=float(np.median(r)))
    print(name, out[name], flush=True)
json.dump(out, open("ranks.json", "w"))
