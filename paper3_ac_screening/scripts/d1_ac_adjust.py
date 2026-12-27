"""Part D on one study case: every first contingency decided by Theorem D1 (secure) or D2-D3 (insecure).

Usage: python d1_ac_adjust.py <case> <lam> [ramp=0.1] [ks=0,1,2] [out=...] [verbose=1] [budget=900]
       [lp_limit=600] [minimax=1] [ms_budget=1800] [ms_random=8] [conic=1] [psd_rel=1e-9] [psd_max=0]

verbose=1 prints a timestamped line from every phase (SLP iteration, relaxation round,
witness trial, proof). budget is the wall time per first contingency; past it the
contingency is recorded as undecided with the phase it was in. minimax=1 then runs the multistart
minimax search (step 4 of Algorithm D2, D.4c) with its own budget ms_budget; a control it finds
is proved secure by Theorem D1 like any other.

Writes paper3_ac_screening/results/d1_<case>_<lam>.json (one record per first contingency, saved after each).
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
ramp = float(kw.get("ramp", 0.1))
here = os.path.dirname(os.path.abspath(__file__))
out = kw.get("out", os.path.join(here, "..", "..", "paper3_ac_screening", "results", f"d1_{name}_{lam}.json"))
a = ACAdjust(name, lam, ramp=ramp)
a.verbose = kw.get("verbose", "1") == "1"
a.BUDGET = float(kw.get("budget", a.BUDGET))
a.LP_LIMIT = float(kw.get("lp_limit", a.LP_LIMIT))
a.MINIMAX = kw.get("minimax", "1") == "1"
a.MS_BUDGET = float(kw.get("ms_budget", a.MS_BUDGET))
a.MS_RANDOM = int(kw.get("ms_random", a.MS_RANDOM))
a.CONIC = kw.get("conic", "1") == "1"
a.PSD_DUAL_REL = float(kw.get("psd_rel", a.PSD_DUAL_REL))
a.PSD_DUAL_MAX = int(kw.get("psd_max", a.PSD_DUAL_MAX))
ks = [int(x) for x in kw["ks"].split(",")] if "ks" in kw else [int(k) for k in a.E]
done = {}
if os.path.exists(out):
    done = {r["k"]: r for r in json.load(open(out))["records"]}
print(f"{name} lam={lam} ramp={ramp}: |E|={len(a.E)}, controls {a.G}, monitored buses {a.nmon}, "
      f"{len(done)} already done")
t0 = time.time()


def default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


for n, k in enumerate(ks):
    if k in done:
        continue
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{n + 1}/{len(ks)}] k={k} start", flush=True)
    r = a.first(k)
    done[k] = r
    cert = r.get("cert", {})
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{n + 1}/{len(ks)}] k={k} {r['status']:9s} {r['time']:6.1f}s "
          f"redispatch={r.get('redispatch', '')} witness={r.get('witness', r.get('W', ''))} "
          f"margin={cert.get('max_margin', '')} rad={cert.get('max_rad', '')}")
    json.dump(dict(name=name, lam=lam, ramp=ramp, vmin=a.vmin, vmax=a.vmax, G=a.G, E=len(a.E),
                   records=[done[x] for x in sorted(done)]), open(out, "w"), default=default)
st = [r["status"] for r in done.values()]
print({s: st.count(s) for s in sorted(set(st))}, f"total {time.time() - t0:.0f}s")
