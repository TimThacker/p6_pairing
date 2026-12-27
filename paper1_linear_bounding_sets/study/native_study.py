"""Search versus brute force with the native RATE_A of a case (no synthetic ratings)."""
import sys, json, time
import numpy as np
from study import setup, brute_force, Searcher
from run_all_lib import min_hitting_set
from kt_filter import run as kt_run

name, tag = sys.argv[1], sys.argv[2]
lams = [float(x) for x in sys.argv[3].split(",")]
c = setup(name, native=0)
R = c["R"]
n1load = c["n1max"] / R
out = dict(name=tag, buses=int(c["nb"]), branches=int(c["nl"]), E=int(len(c["E"])),
           pairs=int(len(c["K"])), island=int(c["island"].sum()),
           n1_viol_branches_lam1=int(np.sum(n1load > 1)), runs=[])
for lam in lams:
    tb = time.time(); bf, nviol, npairs = brute_force(c, lam); tb = time.time() - tb
    vk = [k for k, v in bf.items() if v[0] > R[k[0]] + 1e-12]
    n1v = int(np.sum(lam * c["n1max"] > R))
    for eps in (0.02,):
        ts = time.time(); S = Searcher(c, eps, lam); res, nimm = S.run(); ts = time.time() - ts
        bad = 0
        for key, (val, k, j, ties) in bf.items():
            m = key[0]
            if val > R[m] + 1e-12:
                if key not in res or abs(res[key][0] - val) > 1e-8: bad += 1
            elif key in res and res[key][0] > R[m] + 1e-12: bad += 1
        # per-criterion N-1 margin of the searched criteria
        row = dict(lam=lam, eps=eps, n1_viol_branches=n1v, criteria=2 * c["nl"], immune=nimm,
                   searched=len(res), violated=len(vk), viol_pairs=nviol,
                   S_min=min_hitting_set([bf[k][3] for k in vk]),
                   evals=int(sum(v[2] + v[3] for v in res.values())),
                   bf_evals=npairs * c["nl"], t_search=ts, t_brute=tb, mismatches=bad)
        print(tag, row, flush=True)
        out["runs"].append(row)
    k = kt_run(name, lam, c=c)
    k.pop("viol"); k.pop("worst")
    out["runs"][-1]["kt"] = k
    print(tag, "kt", k, flush=True)
    json.dump(out, open(f"native_{tag}.json", "w"))
json.dump(out, open(f"native_{tag}.json", "w"))
