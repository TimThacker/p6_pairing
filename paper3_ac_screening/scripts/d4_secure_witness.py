"""Part D, D.4b: minimal witnesses of the secure first contingencies (deletion filter).

Usage: python d4_secure_witness.py <case> <lam> [run=<d1 json>[,<d1 json>...]] [ks=...] [out=...]

For every ``pass_rd`` record the scenarios the SLP collected (``witness``) are reduced by
:meth:`ACAdjust.secure_witness`: an irreducible subset such that Algorithm D1 run on it alone,
from u = 0, returns a control that secures every scenario, proved secure by Theorem D1. Partners
are tried in increasing order of their worst criterion at the recorded control, so those that
bind least are dropped first. Later run files replace records of earlier ones.

Writes paper3_ac_screening/results/d4_<case>_<lam>.json (saved after each first contingency).
"""
import json
import os
import sys
import time
import warnings

import numpy as np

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
out = kw.get("out", os.path.join(data, f"d4_{name}_{lam}.json"))
a = ACAdjust(name, lam, ramp=0.1)
ks = [int(x) for x in kw["ks"].split(",")] if "ks" in kw else sorted(k for k, r in recs.items()
                                                                    if r["status"] == "pass_rd")
done = {r["k"]: r for r in json.load(open(out))["records"]} if os.path.exists(out) else {}
t0 = time.time()
for n, k in enumerate(ks):
    if k in done:
        continue
    r = recs[k]
    W = [int(j) for j in r["witness"]]
    # order: least binding at the recorded control first
    J = a.partners(k)
    scen = [(k,)] + [(k, int(j)) for j in W]
    Ys = {s: a.net.Y_of(s) for s in scen}
    _, ok, H, _ = a.evaluate(scen, Ys, np.array(r["u"]))
    W.sort(key=lambda j: float(np.max(H[(k, j)])) if ok[(k, j)] else np.inf)
    t1 = time.time()
    res = a.secure_witness(k, W)
    res.update(time=time.time() - t1, rd_recorded=r["redispatch"])
    done[k] = res
    cert = res.get("cert", {})
    print(f"{time.strftime('%H:%M:%S')} [{n + 1}/{len(ks)}] k={k}: {res['n_in']} -> {len(res['witness'])} "
          f"(sufficient {res['sufficient']}, {res['trials']} trials, {res['time']:.0f}s), "
          f"redispatch {res.get('redispatch', float('nan')):.1f} MW (recorded {r['redispatch']:.1f}), "
          f"certified {cert.get('ok')} margin {cert.get('max_margin', float('nan')):+.2e}")
    json.dump(dict(name=name, lam=lam, records=[done[x] for x in sorted(done)]), open(out, "w"))
print(f"total {time.time() - t0:.0f}s")
