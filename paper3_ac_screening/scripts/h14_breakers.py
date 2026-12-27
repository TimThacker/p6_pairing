"""H.14: P1 and P6 events from a synthetic node-breaker layout, in the bounding-set search, against brute force.

    OMP_NUM_THREADS=1 uv run python paper3_ac_screening/scripts/h14_breakers.py case118 [thermal=1] [lam=1.0]
    OMP_NUM_THREADS=1 uv run python paper3_ac_screening/scripts/h14_breakers.py case_illinois200 thermal=1

The layout (:class:`p6bound.common.breakers.Layout`: rings, breaker-and-a-half, breakerless taps and radial units, shared
line-transformer positions) defines the P1 elements (breaker-to-breaker zones, each the branch set its own event
removes) and processes every P6 pair of valid elements on the switching state. Additive pairs (a branch outage equal
to the disjoint union of the two elements) take keys from the zone bounds; the other pairs (bus splits, isolated
injections, extra branches) are evaluated by their own Newton (:func:`p6bound.common.breakers.solve`) and never excluded.

Brute force: Newton on every pair in the same process (``Polar.newton_outage`` for additive pairs, ``solve`` for the
others; CPU seconds). Checks: the search's violated criteria and minimum sets against brute force (voltage and, with
``thermal=1``, branch MVA), every key against the Newton value of its pair (none below), and ``solve`` against
``Polar.newton_outage`` on additive pairs. Writes ``paper3_ac_screening/results/h14_breakers_<case>.json``.
"""
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.common.breakers import Layout, solve  # noqa: E402
from p6bound.common.zones import Sections  # noqa: E402
from p6bound.linear.hitting import min_hitting_set  # noqa: E402
from p6bound.nonlinear.ac import ACCase  # noqa: E402
from p6bound.nonlinear.acsearch import ACVoltageSearch, brute_force_voltage  # noqa: E402

case = sys.argv[1]
opt = dict(a.split("=") for a in sys.argv[2:])
lam = float(opt.get("lam", 1.0))
thermal = opt.get("thermal", "0") == "1"
tol = 1e-8
ROOT = Path(__file__).resolve().parents[2]

c0 = time.process_time()
c = ACCase(lam, name=case)
L = Layout(c)
evs, el = L.singles()
K, J, E = L.pairs(el)
cpu_events = time.process_time() - c0
summary = L.summary()
# the zone model's own validity agrees with the event processor on branch events
sec = Sections(c, L.elements)
assert all(sec.valid([z]) == evs[z].valid for z in range(len(evs)) if evs[z].kind == "branch")
kinds = Counter("additive" if e.additive else ("split" if e.splits else "isolated injection" if e.inj_lost
                                               else "extra branch") for e in E)
print(summary)
print(f"P1 valid {len(el)} of {len(evs)}; P6 valid pairs {len(K)}: {dict(kinds)} ({cpu_events:.1f} s CPU)")


def solver(ev):
    return lambda: (lambda r: (r[0], r[1], r[3]))(solve(c, ev))


custom = {i: solver(e) for i, e in enumerate(E) if not e.additive}
c1 = time.process_time()
S = ACVoltageSearch(lam, name=case, K=K, J=J, elements=L.elements, pipeline="direct", thermal=thermal,
                    custom=custom)
res = S.run(tie_tol=tol)
cpu_search = time.process_time() - c1
counts = S.counts()
print("search", counts, f"{cpu_search:.1f} s CPU")

# brute force: Newton on every pair
c2 = time.process_time()
n, nl = len(K), c.nl
Vm = np.full((n, c.nb), np.nan)
Fl = np.full((n, nl), np.nan)
extra = {}
outs = S._out_branches(S.K, S.J) if thermal else None
for i, e in enumerate(E):
    if e.additive:
        x, ok, _ = S.p.newton_outage([int(K[i]), int(J[i])], tol=1e-11)
        if ok:
            Vm[i] = S.p.full(x)[1]
            if thermal:
                Fl[i] = S.flows(x, outs[i])
    else:
        ok, vm, ex, fl = solve(c, e)
        if ok:
            Vm[i], Fl[i] = vm, fl
            extra[i] = ex
cpu_brute = time.process_time() - c2
print(f"CPU: search {cpu_search:.1f} s, brute force {cpu_brute:.1f} s (x{cpu_brute / cpu_search:.2f})")


def compare(res, bf, border):
    bf = {k: v for k, v in bf.items() if k not in border}
    viol_s = {key for key, r in res.items() if r.status == "violated"} - border
    viol_b = set(bf)
    mism = []
    for key in sorted(viol_s | viol_b, key=str):
        r = res[key]
        if key not in viol_b or key not in viol_s:
            mism.append(dict(criterion=str(key), search=r.status, brute="violated" if key in viol_b else "no"))
        elif bf[key][1] not in r.ties:
            mism.append(dict(criterion=str(key), issue="brute argbest not in search ties"))
    ts = [res[k].ties for k in sorted(viol_s, key=str)]
    return viol_s, viol_b, mism, ts, [bf[k][2] for k in sorted(viol_b, key=str)]


resv = {k: r for k, r in res.items() if r.kind == "voltage"}
bf, no_ac, border = brute_force_voltage(Vm, K, J, S.pq, S.vlo, S.vhi, tol=tol)
vs, vb, mism, ts, tb = compare(resv, bf, border)
out = dict(case=case, lam=lam, layout=summary, p1_valid=len(el), p1_total=len(evs),
           p6_pairs=len(K), p6_kinds=dict(kinds), cpu_events=round(cpu_events, 1),
           counts=counts, cpu_search=round(cpu_search, 1), cpu_brute=round(cpu_brute, 1),
           speedup=round(cpu_brute / cpu_search, 2),
           voltage=dict(criteria=len(resv), violated_search=len(vs), violated_brute=len(vb), mismatches=mism,
                        borderline=[str(b) for b in sorted(border)],
                        S_min_search=min_hitting_set(ts) if ts else 0, S_min_brute=min_hitting_set(tb) if tb else 0),
           flagged=S.flagged, brute_no_ac=no_ac)
# keys against Newton on every pair with a key
pr = S.capped & ~np.isnan(Vm).any(1)
vq = Vm[pr][:, S.pq]
nq = len(S.pq)
out["voltage"].update(key_checked_pairs=int(pr.sum()),
                      key_violations=int(((vq > S.key_hi[pr, :nq] + 1e-12) | (vq < S.key_lo[pr] - 1e-12)).sum()))
if thermal:
    resf = {k: r for k, r in res.items() if r.kind == "flow"}
    bff, _, bordf = brute_force_voltage(Fl, K, J, np.arange(nl), np.full(nl, -np.inf), S.ratings, tol=tol)
    bff = {("flow", m): v for (m, _), v in bff.items()}
    bordf = {("flow", m) for m, _ in bordf}
    fs, fb, mf, tfs, tfb = compare(resf, bff, bordf)
    kf = S.key_hi[pr, nq:]
    out["thermal"] = dict(criteria=len(resf), violated_search=len(fs), violated_brute=len(fb), mismatches=mf,
                          S_min_search=min_hitting_set(tfs) if tfs else 0,
                          S_min_brute=min_hitting_set(tfb) if tfb else 0,
                          S_min_all_search=min_hitting_set(ts + tfs) if ts + tfs else 0,
                          S_min_all_brute=min_hitting_set(tb + tfb) if tb + tfb else 0,
                          key_violations=int((kf < Fl[pr] - 1e-12).sum()))
# split parts: their voltages are criteria of the split bus too; only non-additive pairs (all evaluated) have them
vlo, vhi = S.vlo, S.vhi
out["split_parts"] = dict(pairs=len([i for i in extra if extra[i]]),
                          violations=[dict(pair=[int(K[i]), int(J[i])], bus=b, vm=v) for i, ex in extra.items()
                                      for b, v in ex if v < vlo[b] or v > vhi[b]])
# solve() against Polar.newton_outage on additive pairs
rng = np.random.default_rng(0)
ad = [i for i, e in enumerate(E) if e.additive]
dmax = 0.0
for i in rng.choice(ad, min(200, len(ad)), replace=False):
    ok, vm, _, _ = solve(c, E[i])
    if ok and not np.isnan(Vm[i]).any():
        dmax = max(dmax, float(np.abs(vm - Vm[i]).max()))
out["solve_vs_polar_max_dvm"] = dmax
out["examples"] = [dict(pair=[int(K[i]), int(J[i])], lost=list(e.lost), dead=list(e.dead),
                        splits={int(b): [[list(x) for x in q] for q in P] for b, P in e.splits.items()},
                        inj_lost=list(e.inj_lost), opened=len(e.opened))
                   for i, e in [(i, e) for i, e in enumerate(E) if not e.additive][:6]]
print({k: v for k, v in out.items() if k not in ("examples",)})
p = ROOT / "paper3_ac_screening" / "results" / f"h14_breakers_{case}{'_thermal' if thermal else ''}.json"
p.write_text(json.dumps(out, indent=1, default=float))
print("wrote", p)
