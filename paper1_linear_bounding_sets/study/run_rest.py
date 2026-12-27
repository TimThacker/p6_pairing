import json, sys
import numpy as np
from study import setup, Searcher, work_bound
EPS_SWEEP = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
name = "case2869pegase"
c = setup(name); nl = c["nl"]; D, dPhi = c["D"], c["dPhi"]
info = dict(buses=int(c["nb"]), branches=int(nl), E=int(len(c["E"])), pairs=int(len(c["K"])),
            island_pairs=int(c["island"].sum()), bridges=int(c["bridge"].sum()))
errs = []
nb_idx = np.where(~c["bridge"])[0]
for k in nb_idx[:: max(1, len(nb_idx) // 200)]:
    others = np.array([j for j in range(nl) if j != k and not c["bridge"][j]])
    errs.append(abs(np.sum(D[k, others] * D[others, k] * (1 - dPhi[others])) - dPhi[k]))
info["budget_max_err"] = float(max(errs))
ok = ~c["island"]; K, J = c["K"], c["J"]; counts = {}
for eps in EPS_SWEEP:
    strong = ok & (c["kap"] > eps**2)
    counts[str(eps)] = dict(strong_unordered=int(strong.sum()),
        ordered_delta=int(np.sum(strong & (1 - dPhi[J] >= 0.1)) + np.sum(strong & (1 - dPhi[K] >= 0.1))),
        bound=(c["nb"] - 1) / (eps**2 * 0.1))
info["strong_counts"] = counts
runs = []
for lam in [0.9, 1.0]:
    S = Searcher(c, 0.02, lam); res, nimm = S.run(); R = c["R"]
    viol = [k for k, v in res.items() if v[0] > R[k[0]] + 1e-12]
    row = dict(lam=lam, eps=0.02, immune_elements=nimm, criteria=2*nl, searched=len(res), violated=len(viol),
               evals_weak=int(sum(v[2] for v in res.values())), evals_strong=int(sum(v[3] for v in res.values())),
               n_strong=S.n_strong, S_search=len({res[k][1] for k in viol}))
    runs.append(row); print(row, flush=True)
info["runs_extra"] = runs
S = Searcher(c, 0.02, 0.8); res, _ = S.run(); per = []
for (m, s), v in res.items():
    B, mu, r = work_bound(c, 0.8, 0.02, m, s)
    per.append([m, s, v[2], v[3], -1 if B is None else B, mu, r])
info["per_criterion"] = per
rng = np.random.default_rng(1)
idx = rng.choice(np.where(ok)[0], size=20000, replace=False); f = c["f"]; samp = []
for t in idx:
    k, j = int(K[t]), int(J[t]); m = int(rng.integers(nl))
    if m in (k, j) or c["xi"][m] == 0: continue
    dkj, djk = D[k, j], D[j, k]
    full = ((D[m, k] + D[m, j]*djk)*f[k] + (D[m, j] + D[m, k]*dkj)*f[j]) / (1 - dkj*djk)
    den = c["xi"][m] * (abs(c["S"][k]) + abs(c["S"][j]))
    if den > 0: samp.append([abs(c["cos"][t]), abs(full - D[m, k]*f[k] - D[m, j]*f[j]) / den])
info["resid_sample"] = samp
json.dump(info, open("results_case2869pegase_rest.json", "w")); print("done")
