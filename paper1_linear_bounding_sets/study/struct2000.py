import json, numpy as np
from study import setup
c = setup("/home/user/dl/case_ACTIVSg2000.m", native=0)
D, dPhi, nl, E = c["D"], c["dPhi"], c["nl"], c["E"]
errs = []
for k in E[:: max(1, len(E) // 200)]:
    others = np.array([j for j in range(nl) if j != k and not c["bridge"][j]])
    errs.append(abs(np.sum(D[k, others] * D[others, k] * (1 - dPhi[others])) - dPhi[k]))
ok = ~c["island"]; K, J = c["K"], c["J"]
out = dict(buses=int(c["nb"]), branches=int(nl), E=int(len(E)), pairs=int(len(K)), island_pairs=int(c["island"].sum()),
           budget_max_err=float(max(errs)))
for eps in (0.02, 0.1):
    strong = ok & (c["kap"] > eps**2)
    qd = 1 - dPhi[E]; best = None
    for dl in np.geomspace(1e-4, 0.999, 200):
        ne = int(np.sum(qd < dl)); bnd = (c["nb"] - 1) / (eps**2 * dl) + ne * (ne - 1) / 2
        if best is None or bnd < best[0]: best = (bnd, float(dl), ne)
    out[str(eps)] = dict(strong_unordered=int(strong.sum()),
        ordered_delta=int(np.sum(strong & (1 - dPhi[J] >= 0.1)) + np.sum(strong & (1 - dPhi[K] >= 0.1))),
        bound=(c["nb"] - 1) / (eps**2 * 0.1), strong_bound_corrected=best[0], delta_opt=best[1], E_delta=best[2])
print(out); json.dump(out, open("struct_ACTIVSg2000.json", "w"))
