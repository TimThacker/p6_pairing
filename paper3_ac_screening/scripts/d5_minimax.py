"""Part D, D.4c: multistart minimax search on undecided first contingencies.

Usage: python d5_minimax.py <case> <lam> ks=... [n_random=16] [run=<d1 json>[,...]] [out=...]

For each k: :meth:`ACAdjust.multistart` from the evidence control of the undecided record,
u = 0, the centre of U_k and n_random Latin-hypercube points. A control with every criterion
below ``ACAdjust.TARGET`` is proved secure by Theorem D1. Otherwise the record keeps one local
minimax value per start. Their spread shows whether the starts reach one minimum.

Writes paper3_ac_screening/results/d5_<case>_<lam>.json (saved after each first contingency).
"""
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)
from p6bound.nonlinear.acadjust import ACAdjust  # noqa: E402

name, lam = sys.argv[1], float(sys.argv[2])
kw = dict(a.split("=", 1) for a in sys.argv[3:])
here = os.path.dirname(os.path.abspath(__file__))
data = os.path.join(here, "..", "..", "paper3_ac_screening", "results")
runs = kw.get("run", ",".join(os.path.join(data, f"d1_{name}_{lam}{x}.json") for x in ("", "_tight", "_fallback")))
recs = {}
for p in runs.split(","):
    if os.path.exists(p):
        recs.update({r["k"]: r for r in json.load(open(p))["records"]})
out = kw.get("out", os.path.join(data, f"d5_{name}_{lam}.json"))
a = ACAdjust(name, lam, ramp=0.1)
a.BUDGET = 1e9
a.verbose = kw.get("verbose", "0") == "1"
ks = [int(x) for x in kw["ks"].split(",")]
done = {r["k"]: r for r in json.load(open(out))["records"]} if os.path.exists(out) else {}
for k in ks:
    if k in done:
        continue
    ev = recs[k].get("evidence")
    t0 = time.time()
    a._t0 = t0
    res = a.multistart(k, starts=[("evidence", ev["u"])] if ev else [], n_random=int(kw.get("n_random", 16)))
    phis = [r["phi"] for r in res["runs"]]
    res.update(time=time.time() - t0, upper_before=ev["upper"] if ev else None, spread=max(phis) - min(phis))
    done[k] = res
    print(f"k={k}: best local minimax {res['best']:+.6f} (before {res['upper_before']}), {len(phis)} starts, "
          f"spread {res['spread']:.2e}, certified {res.get('cert', {}).get('ok')}, {res['time']:.0f}s")
    json.dump(dict(name=name, lam=lam, records=[done[x] for x in sorted(done)]), open(out, "w"))
