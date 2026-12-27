import json
import sys
import time
import warnings

warnings.filterwarnings("ignore")
from collections import Counter

from p6bound.linear.adjust import Adjuster
from p6bound.linear.search import setup

name = sys.argv[1] if len(sys.argv) > 1 else "case118"
c = setup(name)
out = {}
for lam in (0.8, 0.9, 1.0):
    for shed in (False, True):
        ad = Adjuster(c=c, lam=lam, shed=shed)
        t = time.time(); rp = ad.run("pair"); tp = time.time() - t
        t = time.time(); re_ = ad.run("enum"); te = time.time() - t
        ev_p = sum(r["evals"] for r in rp) + ad.phase0_evals; ev_e = sum(r["evals"] for r in re_)
        same = sum(a["status"] == b["status"] and a.get("witness_j") == b.get("witness_j") and a.get("witness_rows") == b.get("witness_rows") for a, b in zip(rp, re_))
        dv = max((abs(a["redispatch"] - b["redispatch"]) for a, b in zip(rp, re_) if a["status"] == b["status"] == "pass_rd"), default=0)
        st = Counter(r["status"] for r in rp)
        b1 = [(r["witness_rows"], r["b1_bound"]) for r in rp if r["status"] == "pass_rd"]
        tight = sum(w == bb for w, bb in b1) / max(len(b1), 1)
        b1i = [(r["ph1_rows"], r["free_ph1"]) for r in rp if r["status"] == "fail"]
        print(f"{name} lam={lam} shed={shed}: {dict(st)}; agree with enum {same}/{len(rp)} (max dRD {dv:.1e}); "
              f"evals pair-mode {ev_p} (phase0 {ad.phase0_evals}) vs enum {ev_e} -> {ev_e/ev_p:.0f}x; time {tp:.1f}s vs {te:.1f}s; "
              f"B1 feasible holds {all(w<=bb for w,bb in b1)}, tight {tight:.0%}, max witness {max([w for w,_ in b1], default=0)}; "
              f"B1 infeasible (<=|F|+1) holds {all(p<=f+1 for p,f in b1i)}")
        out[f"{lam}_{shed}"] = dict(status=dict(st), agree=same, evals_pair=int(ev_p), phase0=int(ad.phase0_evals), evals_enum=int(ev_e),
                                     t_pair=tp, t_enum=te, b1_tight=tight, max_witness=max([w for w,_ in b1], default=0), d=ad.NU-1)
json.dump(out, open(f"paper2_beyond_branches/results/adj_{name}.json", "w"), indent=1)
