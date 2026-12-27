"""Breaker-to-breaker sections (H.3): is a multi-element zone outage screened soundly as one element?

    uv run python paper3_ac_screening/scripts/h2_sections.py case39 [lam=1.0] [n_sec=12] [n_pairs=600] [n_check=150]
        [seed=0] [model=1]

``n_sec`` sampled non-bridge lines become three-element sections (line, series capacitor, line; interior
buses with no injection; :func:`p6bound.common.sections.expand`). Then:

1. *Equivalence.* The Kron reduction of the sectioned network's bus admittance matrix against the original's,
   and the two base solutions on the original buses.
2. *Section-level screening.* The screening test (scan and dense direct test, frozen parameters) runs on the
   original network, where each section is one branch. For up to ``n_check`` screened-out pairs with at least
   one section, the truth is a pandapower solve of the *sectioned* network with every element of both zones
   out of service (interior buses isolated). Every PQ voltage must lie within the bound, and the solve is also
   compared with a Newton solve of the original network with the two equivalent branches out.
3. *Model-element view* (``model=1``). The same screening on the sectioned network with each model element
   an element, as a study of model-element pairs would run it: how many pairs it has, how many are not
   utility N-1-1 events (two elements of one zone: an N-1 event, which the graph test calls islanding), and
   how many model pairs stand for each section pair.

Writes ``paper3_ac_screening/results/h2_sections_<case>.json``.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from pandapower.pypower.makeYbus import makeYbus

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
import pandapower.networks as pnw  # noqa: E402
from g6_soundness_lib import connected_without, graph  # noqa: E402

from p6bound.common.cases import load_net  # noqa: E402
from p6bound.common.sections import expand, kron, solve_outage  # noqa: E402
from p6bound.nonlinear.ac import ACCase  # noqa: E402
from p6bound.nonlinear.acsearch import ACVoltageSearch  # noqa: E402
from p6bound.nonlinear.apriori import APriori  # noqa: E402
from p6bound.nonlinear.polar import Polar  # noqa: E402

case = sys.argv[1]
kw = dict(a.split("=") for a in sys.argv[2:])
lam = float(kw.get("lam", 1.0))
n_sec, n_pairs, n_check = int(kw.get("n_sec", 12)), int(kw.get("n_pairs", 600)), int(kw.get("n_check", 150))
seed = int(kw.get("seed", 0))
model = kw.get("model", "1") == "1"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper3_ac_screening" / "results" / f"h2_sections_{case}{'' if lam == 1.0 else f'_{lam}'}.json"
T0 = time.time()
CERT = dict(ACVoltageSearch.APRIORI[1], form="vdiff", dense=True)
rng = np.random.default_rng(seed)


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


raw = getattr(pnw, case)()
net = load_net(raw, lam)                                     # solved, scaled
c = ACCase(lam, name=raw)
G = graph(c)
nonbridge = [o for o in range(c.nl) if connected_without(G, c, [o])]
# ppc branch -> pandapower element of the original network
lk = net._pd2ppc_lookups["branch"]
elem = {}
for tb in ("line", "trafo"):
    if tb in lk:
        a, b = lk[tb]
        for pos, idx in enumerate(net[tb].index.values):
            elem[a + pos] = (tb, int(idx))
cand = [o for o in nonbridge if elem.get(o, ("x",))[0] == "line" and c.branch[o, 3].real > 0
        and c.branch[o, 4].real > 0]
lines = sorted(int(elem[o][1]) for o in rng.choice(cand, min(n_sec, len(cand)), replace=False))
net2, secs = expand(net, lines)
by_orig = {s["orig"]: s for s in secs}
log(case, "lam", lam, "branches", c.nl, "sections", len(secs), "model branches", len(net2._ppc["branch"]))

# 1. equivalence ------------------------------------------------------------------------------------------
Y1 = makeYbus(net._ppc["baseMVA"], net._ppc["bus"], net._ppc["branch"])[0].toarray()
Y2 = makeYbus(net2._ppc["baseMVA"], net2._ppc["bus"], net2._ppc["branch"])[0].toarray()
inner = [i for s in secs for i in s["interior"]]
Yr, keep = kron(Y2, inner)
bus1 = net._pd2ppc_lookups["bus"][net.bus.index.values]
bus2 = net2._pd2ppc_lookups["bus"][net.bus.index.values]           # the original buses in net2's ppc order
pos2 = {b: q for q, b in enumerate(keep)}
perm = np.array([pos2[b] for b in bus2])
ydiff = float(np.abs(Yr[np.ix_(perm, perm)] - Y1[np.ix_(bus1, bus1)]).max())
vdiff = float(np.abs(net2.res_bus.vm_pu.values[:len(net.bus)] - net.res_bus.vm_pu.values).max())
log("Kron(sectioned Y) - original Y:", ydiff, " base |Vm| difference:", vdiff)

# 2. section-level screening on the original network ---------------------------------------------------------
p = Polar(c=c, rigorous=True)
el = np.array(nonbridge)
KK, JJ = [], []
for a_, k in enumerate(el):
    for j in el[a_ + 1:]:
        if (k in by_orig or j in by_orig) and connected_without(G, c, [k, j]):
            KK.append(k)
            JJ.append(j)
K, J = np.array(KK), np.array(JJ)
if len(K) > n_pairs:
    s_ = np.sort(rng.choice(len(K), n_pairs, replace=False))
    K, J = K[s_], J[s_]
t0 = time.time()
ap = APriori(p, **CERT, elements=el)
ok, bound = ap.certify(K, J)
t_screen = time.time() - t0
log("section pairs", len(K), "screened out", round(float(ok.mean()), 3), f"({t_screen:.1f} s)")


def out_spec(o):
    if o in by_orig:
        return by_orig[o]
    tb, idx = elem[o]
    return dict(elements={tb: [idx]})


cert = np.flatnonzero(ok)
sel = cert[np.sort(rng.choice(len(cert), min(n_check, len(cert)), replace=False))] if len(cert) else cert
_, dL, _, _, _ = p.enclose(K[sel], J[sel])
pn = Polar(c=c, rigorous=False)
x0 = pn.xb()
pq_pp = np.argsort(bus1)[p.pq]                       # pandapower bus position of each ppc PQ bus
viol, worst, eq_err, failed = [], 0.0, 0.0, []
for q, i in enumerate(sel):
    k, j = int(K[i]), int(J[i])
    sol = solve_outage(net2, [out_spec(k), out_spec(j)])
    if sol is None:
        failed.append([k, j])
        continue
    vm2 = sol[0][pq_pp]
    x, _, conv = pn.newton_step(x0, c.ybus((k, j))[0], tol=1e-11)
    if conv:
        eq_err = max(eq_err, float(np.abs(pn.full(x)[1][p.pq] - vm2).max()))
    dv = np.abs(vm2 - p.vm[p.pq] - dL[q, p.nth:])
    worst = max(worst, float((dv / np.maximum(bound[i], 1e-9)).max()))     # 1e-9: the solves agree to ~1e-10
    if np.any(dv > bound[i] + 1e-9):
        viol.append(dict(pair=[k, j], excess=float((dv - bound[i]).max())))
log("checked", len(sel), "violations", len(viol), "worst ratio", round(worst, 3),
    "sectioned vs equivalent solve, max |dVm|", eq_err, "solve failures", len(failed))
res = dict(case=case, lam=lam, n_sec=len(secs), sections=[s["line"] for s in secs], ybus_kron_diff=ydiff,
           base_vm_diff=vdiff, section_pairs=len(K), screened=float(ok.mean()), t_screen=t_screen,
           checked=len(sel), violations=viol, worst_ratio=worst, sectioned_vs_equivalent=eq_err,
           solve_failed=failed)

# 3. the model-element view ----------------------------------------------------------------------------------
if model:
    c2 = ACCase(1.0, name=net2)
    G2 = graph(c2)
    zone = -np.ones(c2.nl, int)                              # model branch -> section id
    for z, s in enumerate(secs):
        zone[s["branches"]] = z
    nb2 = [o for o in range(c2.nl) if connected_without(G2, c2, [o])]
    allp = [(a_, b_) for i_, a_ in enumerate(range(c2.nl)) for b_ in range(a_ + 1, c2.nl)]
    same = sum(1 for a_, b_ in allp if zone[a_] >= 0 and zone[a_] == zone[b_])
    n_model = len(allp)
    n_util = c.nl * (c.nl - 1) // 2
    # screening of the model pairs standing for the sampled section pairs: each section is 3 model elements
    ref = {}                                                  # orig ppc branch -> model branches
    lk2 = net2._pd2ppc_lookups["branch"]
    for o in range(c.nl):
        if o in by_orig:
            ref[o] = by_orig[o]["branches"]
        else:
            tb, idx = elem[o]
            a2, _ = lk2[tb]
            ref[o] = [a2 + int(np.flatnonzero(net2[tb].index.values == idx)[0])]
    sub = rng.choice(len(K), min(60, len(K)), replace=False)
    MK, MJ, owner = [], [], []
    for i in sub:
        for mk in ref[int(K[i])]:
            for mj in ref[int(J[i])]:
                if connected_without(G2, c2, [mk, mj]):
                    MK.append(min(mk, mj))
                    MJ.append(max(mk, mj))
                    owner.append(i)
    MK, MJ, owner = np.array(MK), np.array(MJ), np.array(owner)
    p2 = Polar(c=c2, rigorous=True)
    t0 = time.time()
    ap2 = APriori(p2, **CERT, elements=np.array(nb2))
    ok2, _ = ap2.certify(MK, MJ)
    t_model = time.time() - t0
    agree = [bool(ok2[owner == i].all()) == bool(ok[i]) for i in sub if (owner == i).any()]
    res["model"] = dict(model_branches=int(c2.nl), model_pairs=n_model, utility_pairs=n_util,
                        same_zone_pairs=same, sampled_section_pairs=int(len(sub)), model_pairs_for_them=int(len(MK)),
                        model_screened=float(ok2.mean()) if len(ok2) else None,
                        all_model_pairs_agree_with_section=float(np.mean(agree)) if agree else None,
                        t_screen_model=t_model, t_screen_section_same_pairs=t_screen * len(sub) / len(K))
    log("model view", res["model"])
OUT.write_text(json.dumps(res, indent=1, default=float))
log("wrote", OUT)
