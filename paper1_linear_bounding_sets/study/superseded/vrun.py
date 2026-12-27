import sys, json, time
import numpy as np
from vmodel import VModel
from vsearch import VSetup, VSearcher, brute
from study import setup
from run_all_lib import min_hitting_set
name = sys.argv[1]; lams = [float(x) for x in sys.argv[2].split(",")]
epss = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.02]
tag = name.split("/")[-1].replace(".m", "")
d = setup(name, native=0 if name.endswith(".m") else None)
res = dict(name=tag, runs=[])
for lam in lams:
    t0 = time.time(); m = VModel(name, lam, E=d["E"]); vs = VSetup(m, island=d['island']); tpre = time.time() - t0
    # numerical check of the interaction bound on a sample of buses
    rng = np.random.default_rng(0); worst = 0.0; worst_w = 0.0
    single = m.single
    for i in rng.choice(len(m.pq), size=min(30, len(m.pq)), replace=False):
        dv = vs.pair_dV(i)
        inter = np.abs(dv - single[i, vs.K] - single[i, vs.J])
        bnd = vs.gbar[i] * vs.Kp
        worst = max(worst, float(np.max(inter - bnd)))
    tb = time.time(); bf, nviol = brute(vs); tb = time.time() - tb
    # criteria already violated in the base case are not attributable to P6 and are excluded
    nbase = sum(1 for v in bf.values() if v[1] < 0)
    bf = {k: v for k, v in bf.items() if v[1] >= 0}
    vk = [k for k, v in bf.items() if v[0] > v[1] + 1e-12]
    smin = min_hitting_set([bf[k][2] for k in vk]) if vk else 0
    for eps in epss:
        S = VSearcher(vs, eps); ts = time.time(); out = {}; nw = ns = 0
        for (i, s), (val, T, ties) in bf.items():
            L, arg, a, b = S.search(i, s, T); nw += a; ns += b; out[(i, s)] = (L, arg)
        ts = time.time() - ts
        bad = 0
        for key, (val, T, ties) in bf.items():
            L = out[key][0]
            if val > T + 1e-12:
                if abs(L - val) > 1e-9: bad += 1
            elif L > T + 1e-12: bad += 1
        row = dict(lam=lam, eps=eps, pq=len(m.pq), E=len(m.E), pairs=len(vs.K), collapse=int(vs.collapse.sum()), island=int(vs.island.sum()), base_viol=int(np.sum(m.V0 < 0.95) + np.sum(m.V0 > 1.05)),
                   criteria=len(bf), base_violated_criteria=nbase, violated=len(vk), viol_pairs=nviol, S_min=smin,
                   S_search=len({out[k][1] for k in vk}), evals=nw + ns, evals_weak=nw, evals_strong=ns,
                   n_strong=S.n_strong, bound_work=S.bound_work, bf_evals=len(vs.K) * len(m.pq),
                   t_search=ts, t_brute=tb, t_pre=tpre, mismatches=bad, bound_violation=worst)
        print(tag, row, flush=True); res["runs"].append(row)
    json.dump(res, open(f"vres_{tag}.json", "w"))
