"""Independent checks of a Part D run (d1_ac_adjust.py output).

Usage: python d2_verify.py <case> <lam> [n_pp=all] [run=<d1 json>] [out=<json>] [dc=1]

1. Secure first contingencies: pandapower's own Newton solves the post-k state and every
   post-(k, j) state at the proven-secure adjustment (a different solver and formulation), and the
   criteria are evaluated from its results.
2. Insecure first contingencies: report the witness size against the Helly bound d + 1 of the
   relaxation (Theorem D4) and the safe bound.
2a. Undecided first contingencies: pandapower re-solves the binding scenario at the best control
   found (the ``evidence`` record), which should reproduce the reported worst criterion.
3. The DC adjustment of Part B with the same ratings (MVA ratings used as MW) on the same first
   contingencies: how often the linear model's outcome differs from the proven AC outcome.

Writes paper3_ac_screening/results/d2_<case>_<lam>.json.
"""
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)
import pandapower as pp  # noqa: E402
import pandapower.networks as pn  # noqa: E402

from p6bound.linear.adjust import Adjuster  # noqa: E402
from p6bound.linear.search import setup  # noqa: E402
from p6bound.nonlinear.acadjust import ACAdjust  # noqa: E402

name, lam = sys.argv[1], float(sys.argv[2])
kw = dict(a.split("=", 1) for a in sys.argv[3:])
here = os.path.dirname(os.path.abspath(__file__))
data = os.path.join(here, "..", "..", "paper3_ac_screening", "results")
run = json.load(open(kw.get("run", os.path.join(data, f"d1_{name}_{lam}.json"))))
recs = run["records"]
a = ACAdjust(name, lam, ramp=run["ramp"])
c = a.c


def make_net():
    if name == "case118":
        net = pn.case118()
        net.load["p_mw"] *= lam
        net.load["q_mvar"] *= lam
        net.gen["p_mw"] *= lam
    else:
        from p6bound.common.cases import load_net
        net = load_net(name, lam)
    pp.runpp(net, numba=False)
    return net


net = make_net()
lk = net._pd2ppc_lookups
bus_lk = lk["bus"]
br_map = {}
for elm in ("line", "trafo"):
    if elm in lk["branch"]:
        s0, s1 = lk["branch"][elm]
        for n, idx in enumerate(net[elm].index):
            br_map[s0 + n] = (elm, idx)
gen_at = {}
for gi, b in zip(net.gen.index, net.gen.bus):
    gen_at.setdefault(int(bus_lk[b]), []).append(gi)
p0 = net.gen.p_mw.copy()
# every solve starts from the base-case solution, so a diverged scenario cannot spoil the next
vm0, va0 = net.res_bus.vm_pu.values.copy(), net.res_bus.va_degree.values.copy()


def pp_scenario(O, u):
    net.gen["p_mw"] = p0
    for n, b in enumerate(a.gb):
        if u[n]:
            g = gen_at[int(b)][0]
            net.gen.at[g, "p_mw"] = p0[g] + u[n] * c.base
    for elm in ("line", "trafo"):
        net[elm]["in_service"] = True
    for o in O:
        elm, idx = br_map[o]
        net[elm].at[idx, "in_service"] = False
    try:
        pp.runpp(net, numba=False, init_vm_pu=vm0, init_va_degree=va0, tolerance_mva=1e-9)
    except Exception:
        return None
    S = np.zeros(c.nl)
    for o, (elm, idx) in br_map.items():
        if o in O:
            continue
        if elm == "line":
            r = net.res_line.loc[idx]
            S[o] = max(np.hypot(r.p_from_mw, r.q_from_mvar), np.hypot(r.p_to_mw, r.q_to_mvar))
        else:
            r = net.res_trafo.loc[idx]
            S[o] = max(np.hypot(r.p_hv_mw, r.q_hv_mvar), np.hypot(r.p_lv_mw, r.q_lv_mvar))
    vm = np.zeros(c.nb)
    vm[bus_lk[net.bus.index]] = net.res_bus.vm_pu.values
    th = S / c.base / a.R - 1
    return max(float(th.max()), float(np.max(vm[a.mon] - a.vmax)), float(np.max(a.vmin - vm[a.mon])))


out = dict(name=name, lam=lam, secure=[], insecure=[], undecided=[], dc=[])
n_pp = kw.get("n_pp", "all")
rng = np.random.default_rng(0)
for r in recs:
    k = r["k"]
    if r["status"] in ("pass0", "pass_rd"):
        u = np.array(r.get("u", np.zeros(a.G)))
        J = a.partners(k)
        if n_pp != "all" and len(J) > int(n_pp):
            J = np.sort(rng.choice(J, int(n_pp), replace=False))
        vals = [pp_scenario((k,), u)] + [pp_scenario((k, int(j)), u) for j in J]
        nconv = sum(v is not None for v in vals)
        worst = max(v for v in vals if v is not None)
        out["secure"].append(dict(k=k, status=r["status"], checked=len(vals), converged=nconv, worst=worst,
                                  cert_margin=r["cert"]["max_margin"]))
        print(f"k={k} {r['status']}: pandapower {nconv}/{len(vals)} converged, worst criterion {worst:.4f} "
              f"(certified bound {r['cert']['max_margin']:.4f})")
    elif r["status"] == "fail":
        out["insecure"].append(dict(k=k, witness=len(r["witness"]), helly=a.G + 1, bound=r["bound"]))
    elif r.get("evidence"):
        ev = r["evidence"]
        v = pp_scenario(tuple(ev["scen"]), np.array(ev["u"]))
        out["undecided"].append(dict(k=k, upper=ev["upper"], lower=ev["lower"], pandapower=v, scen=ev["scen"]))
        print(f"k={k} undecided: best control found has worst criterion {ev['upper']:+.4f} in {ev['scen']}, "
              f"pandapower {v if v is None else round(v, 4)}; relaxation bound {ev['lower']:+.2e}")
# DC Part B with the AC ratings
cd = setup(name)
cd["R"] = a.R.copy()
dc = Adjuster(name, lam=lam, ramp=run["ramp"], c=cd)
for r in (recs if kw.get("dc", "1") == "1" else []):
    d = dc.first(int(r["k"]))
    out["dc"].append(dict(k=r["k"], ac=r["status"], dc=d["status"]))
pairs = {}
for x in out["dc"]:
    pairs[(x["ac"], x["dc"])] = pairs.get((x["ac"], x["dc"]), 0) + 1
print("AC (rows) vs DC (cols):", {f"{k[0]}/{k[1]}": v for k, v in sorted(pairs.items())})
if out["secure"]:
    print("secure: pandapower worst criterion over all checked scenarios",
          max(s["worst"] for s in out["secure"]), "; all converged:",
          all(s["converged"] == s["checked"] for s in out["secure"]))
if out["insecure"]:
    print("insecure: witness sizes", sorted(x["witness"] for x in out["insecure"]), "Helly bound", a.G + 1)
json.dump(out, open(kw.get("out", os.path.join(data, f"d2_{name}_{lam}.json")), "w"))
