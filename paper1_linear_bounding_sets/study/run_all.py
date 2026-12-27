import json, time, sys, pickle
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from study import setup, brute_force, Searcher, work_bound

CASES = sys.argv[1].split(",")
LAMS = [0.6, 0.7, 0.8, 0.9, 1.0]
EPS_SWEEP = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
EPS0 = 0.02
LAM0 = 0.8
BF_LAMS = {"case2869pegase": [0.8]}


def min_hitting_set(tie_sets):
    """Exact minimum number of pairs meeting every tie set (envelope minimum)."""
    pairs = sorted({p for T in tie_sets for p in T})
    if not pairs:
        return 0
    idx = {p: i for i, p in enumerate(pairs)}
    Arows = np.zeros((len(tie_sets), len(pairs)))
    for r, T in enumerate(tie_sets):
        for p in T:
            Arows[r, idx[p]] = 1
    # drop duplicate rows
    Arows = np.unique(Arows, axis=0)
    res = milp(c=np.ones(len(pairs)), integrality=np.ones(len(pairs)),
               bounds=Bounds(0, 1), constraints=LinearConstraint(Arows, lb=1))
    return int(round(res.fun))


out = {}
for name in CASES:
    t0 = time.time()
    c = setup(name)
    nl, E = c["nl"], c["E"]
    info = dict(buses=int(c["nb"]), branches=int(nl), E=int(len(E)),
                pairs=int(len(c["K"])), island_pairs=int(c["island"].sum()),
                bridges=int(c["bridge"].sum()))
    # coupling budget identity: sum_{j != k} kappa_kj (1 - Phi_jj) = Phi_kk
    D, dPhi = c["D"], c["dPhi"]
    errs = []
    nb_idx = np.where(~c["bridge"])[0]
    for k in nb_idx[:: max(1, len(nb_idx) // 200)]:
        others = np.array([j for j in range(nl) if j != k and not c["bridge"][j]])
        lhs = np.sum(D[k, others] * D[others, k] * (1 - dPhi[others]))
        errs.append(abs(lhs - dPhi[k]))
    info["budget_max_err"] = float(max(errs))
    # strong-pair counts versus the linear bound (ordered pairs, delta = 0.1)
    delta = 0.1
    Kall, Jall = c["K"], c["J"]
    ok = ~c["island"]
    counts = {}
    for eps in EPS_SWEEP:
        strong = ok & (c["kap"] > eps**2)
        ordered = int(np.sum(strong & (1 - dPhi[Jall] >= delta)) +
                      np.sum(strong & (1 - dPhi[Kall] >= delta)))
        counts[str(eps)] = dict(strong_unordered=int(strong.sum()),
                                ordered_delta=ordered,
                                bound=(c["nb"] - 1) / (eps**2 * delta))
        # corrected strong-set bound (unordered pairs): budget part plus pairs of
        # low-cycle elements, minimized over delta
        qd = 1 - dPhi[E]
        best = None
        for dl in np.geomspace(1e-4, 0.999, 200):
            ne = int(np.sum(qd < dl))
            bnd = (c["nb"] - 1) / (eps**2 * dl) + ne * (ne - 1) / 2
            if best is None or bnd < best[0]:
                best = (bnd, float(dl), ne)
        counts[str(eps)].update(strong_bound_corrected=best[0], delta_opt=best[1], E_delta=best[2])
    info["strong_counts"] = counts
    runs = []
    bf_cache = {}
    for lam in LAMS:
        do_bf = lam in BF_LAMS.get(name, LAMS)
        if do_bf:
            tb = time.time()
            bf, nviol, npairs = brute_force(c, lam)
            tb = time.time() - tb
            bf_cache[lam] = bf
        eps_list = (EPS_SWEEP if lam == LAM0 else [EPS0])
        if c['nl'] > 1000:
            eps_list = [e for e in eps_list if e <= (0.1 if c['nl'] < 3000 else 0.05)]
        for eps in eps_list:
            ts = time.time()
            S = Searcher(c, eps, lam)
            res, nimm = S.run()
            ts = time.time() - ts
            R = c["R"]
            viol = sorted(k for k, v in res.items() if v[0] > R[k[0]] + 1e-12)
            row = dict(lam=lam, eps=eps, immune_elements=nimm,
                       criteria=2 * nl, searched=len(res),
                       violated=len(viol),
                       evals_weak=int(sum(v[2] for v in res.values())),
                       evals_strong=int(sum(v[3] for v in res.values())),
                       n_strong=S.n_strong, t_search=ts,
                       S_search=len({res[k][1] for k in viol}))
            if do_bf:
                bad = 0
                for key, (val, k, j, ties) in bf.items():
                    m = key[0]
                    if val > R[m] + 1e-12:
                        if key not in res or abs(res[key][0] - val) > 1e-8:
                            bad += 1
                    elif key in res and res[key][0] > R[m] + 1e-12:
                        bad += 1
                vk = [k for k, v in bf.items() if v[0] > R[k[0]] + 1e-12]
                tie_sets = [bf[k][3] for k in vk]
                row.update(bf_violated=len(vk), mismatches=bad,
                           viol_pairs=nviol, nonisland_pairs=npairs,
                           bf_flow_evals=npairs * nl, t_brute=tb,
                           S_lexmin=len({min(bf[k][3]) for k in vk}),
                           S_min=min_hitting_set(tie_sets),
                           max_ties=max((len(t) for t in tie_sets), default=0))
            runs.append(row)
            print(name, row, flush=True)
    # per-criterion work vs a priori bound at LAM0, EPS0
    S = Searcher(c, EPS0, LAM0)
    res, _ = S.run()
    per = []
    for (m, s), v in res.items():
        B, mu, r = work_bound(c, LAM0, EPS0, m, s)
        per.append([m, s, v[2], v[3], -1 if B is None else B, mu, r])
    info["per_criterion"] = per
    # residual tightness sample (case-wide random triples)
    rng = np.random.default_rng(1)
    idx = rng.choice(np.where(ok)[0], size=min(20000, ok.sum()), replace=False)
    f = c["f"]
    samp = []
    for t in idx:
        k, j = int(Kall[t]), int(Jall[t])
        m = int(rng.integers(nl))
        if m in (k, j) or c["xi"][m] == 0:
            continue
        dkj, djk = D[k, j], D[j, k]
        full = ((D[m, k] + D[m, j]*djk)*f[k] + (D[m, j] + D[m, k]*dkj)*f[j]) / (1 - dkj*djk)
        resid = full - D[m, k]*f[k] - D[m, j]*f[j]
        den = c["xi"][m] * (abs(c["S"][k]) + abs(c["S"][j]))
        if den > 0:
            samp.append([abs(c["cos"][t]), abs(resid) / den])
    info["resid_sample"] = samp
    info["runs"] = runs
    info["t_total"] = time.time() - t0
    out[name] = info
    with open(f"results_{name}.json", "w") as fh:
        json.dump(info, fh)
print("done")
