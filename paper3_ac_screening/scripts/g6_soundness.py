"""Generality check: soundness and coverage of the C4 exact test on held-out networks and conditions.

    uv run python paper3_ac_screening/scripts/g6_soundness.py case39|path/to/case.m [lams=0.8,1.0,1.1,1.2]
        [ops=vset-,qload+,redisp]
        [form=terminal] [direct=1] [dense=1] [scan=1] [n_el=150] [n_pairs=4000] [n_check=150] [seed=0]

The screening test's parameters are frozen at ``ACVoltageSearch.APRIORI[1]`` (chosen on IEEE 118 and
ACTIVSg200); nothing is tuned per case. Per cell (load scaling ``lam`` as given, and each variant ``op`` of
``p6bound.common.cases.OPS`` at ``lam = 1``):

* elements: every branch, or ``n_el`` sampled ones (seeded) when there are more;
* pairs: the non-islanding pairs among them, subsampled to ``n_pairs``;
* coverage: share of self-screening elements and of screened-out pairs (``direct=1``: the scan, then the direct pair
  test of F.13 on the pairs it misses; ``covered_scan`` is the scan alone; ``dense=0``: the direct test without
  the dense pair bound of F.16);
* soundness: for up to ``n_check`` screened-out pairs, a float64 Newton solve of the pair outage from the base
  point (``Polar.newton_step``, mismatch 1e-11). Every PQ voltage must satisfy
  ``|Vm - Vm0 - dV^L| <= bound``; a screened-out pair where Newton does not converge is reported separately
  (the screening test says a solution exists in its box, so Newton failing there is worth a look).

``scan=0`` (H.14): the direct test alone on every pair, as the end-to-end pipeline and the search use it (H.9,
H.12); the soundness check then compares Newton with the interval that pipeline excludes on, the pair's linear
prediction ``yhat`` with ``|Vm - Vm0 - yhat| <= iota + bound`` (``pair_direct(full=True)``). Output tag ``_noscan``.

Writes ``paper3_ac_screening/results/g6_soundness_<case>.json`` (one row per cell; cells whose base power flow does not
solve are recorded as failed); ``tag=<t>`` appends ``_<t>`` to the file name.
"""
import json
import sys
import time
import traceback
import warnings
from pathlib import Path

import networkx as nx
import numpy as np

warnings.filterwarnings("ignore")
from p6bound.nonlinear.ac import ACCase  # noqa: E402
from p6bound.nonlinear.acsearch import ACVoltageSearch  # noqa: E402
from p6bound.nonlinear.apriori import APriori  # noqa: E402
from p6bound.nonlinear.polar import Polar  # noqa: E402

case = sys.argv[1]
kw = dict(a.split("=") for a in sys.argv[2:])
lams = [float(x) for x in kw.get("lams", "0.8,1.0,1.1,1.2").split(",")]
ops = [x for x in kw.get("ops", "vset-,qload+,redisp").split(",") if x]
form = kw.get("form", "terminal")
direct = kw.get("direct", "1") == "1"
dense = kw.get("dense", "1") == "1"
scan = kw.get("scan", "1") == "1"
n_el, n_pairs, n_check = int(kw.get("n_el", 150)), int(kw.get("n_pairs", 4000)), int(kw.get("n_check", 150))
seed = int(kw.get("seed", 0))
ROOT = Path(__file__).resolve().parents[2]
TAG = Path(case).stem if case.endswith(".m") else case   # a MATPOWER file path (ACTIVSg2000) is tagged by its stem
OUT = ROOT / "paper3_ac_screening" / "results" / (f"g6_soundness_{TAG}{'' if form == 'terminal' else '_' + form}"
                                      f"{'_direct' if direct else ''}{'_dense' if dense else ''}"
                                      f"{'' if scan else '_noscan'}{'_' + kw['tag'] if 'tag' in kw else ''}.json")
T0 = time.time()
CERT = dict(ACVoltageSearch.APRIORI[1], form=form, dense=dense)


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def graph(c):
    G = nx.MultiGraph()
    G.add_nodes_from(range(c.nb))
    for o in range(c.nl):
        G.add_edge(int(c.f[o]), int(c.t[o]), key=o)
    return G


def connected_without(G, c, outs):
    H = G.copy()
    for o in outs:
        H.remove_edge(int(c.f[o]), int(c.t[o]), key=int(o))
    return nx.is_connected(H)


rng = np.random.default_rng(seed)
cells = [(lam, None) for lam in lams] + [(1.0, op) for op in ops]
rows = []
el = K = J = None
for lam, op in cells:
    row = dict(lam=lam, op=op)
    try:
        t0 = time.time()
        c = ACCase(lam, name=case, op=op)
        p = Polar(c=c, rigorous=True)
        if el is None:                                   # same topology in every cell: sample once
            G = graph(c)
            single = [o for o in range(c.nl) if connected_without(G, c, [o])]
            el = np.sort(rng.choice(single, n_el, replace=False)) if len(single) > n_el else np.array(single)
            KK, JJ = [], []
            for a, k in enumerate(el):                   # (k, j) islands iff j is a bridge of G - k
                Hk = G.copy()
                Hk.remove_edge(int(c.f[k]), int(c.t[k]), key=int(k))
                br = {frozenset(e) for e in nx.bridges(nx.Graph(Hk))} if nx.is_connected(Hk) else None
                multi = {frozenset((u, v)) for u, v, _ in Hk.edges(keys=True)
                         if Hk.number_of_edges(u, v) > 1}
                for j in el[a + 1:]:
                    e = frozenset((int(c.f[j]), int(c.t[j])))
                    if br is not None and not (e in br and e not in multi):
                        KK.append(k)
                        JJ.append(j)
            K, J = np.array(KK), np.array(JJ)
            if len(K) > n_pairs:
                s = np.sort(rng.choice(len(K), n_pairs, replace=False))
                K, J = K[s], J[s]
            log(case, "branches", c.nl, "elements", len(el), "pairs", len(K))
        ap = APriori(p, **CERT, elements=el)
        light = ap.light_el.any(0)
        if not scan:                                     # H.14: the direct test alone
            ok_scan = np.zeros(len(K), bool)
            ok = ap.pair_direct(K, J)[0]
        else:
            ok_scan = ap.pair_theta(K, J)[0]
        if scan and direct:                    # F.13: the direct pair test on the pairs the scan misses
            m = np.flatnonzero(~ok_scan)
            okd, bd = ap.pair_direct(K[m], J[m])
            ok = ok_scan.copy()
            ok[m[okd]] = True
        elif scan:
            ok = ok_scan
        row.update(branches=int(c.nl), elements=len(el), pairs=len(K), light=float(light.mean()),
                   light_light=float(np.mean(light[ap.pos[K]] & light[ap.pos[J]])), covered=float(ok.mean()),
                   n_covered=int(ok.sum()), covered_scan=float(ok_scan.mean()), t_cert=round(time.time() - t0, 1))
        cert = np.flatnonzero(ok)
        sel = cert[np.sort(rng.choice(len(cert), min(n_check, len(cert)), replace=False))] if len(cert) else cert
        viol, nonconv, worst = [], [], 0.0
        if len(sel) and not scan:                        # against the interval the pipeline excludes on
            ok_a, bd, _, _, _, YH, IO = ap.pair_direct(K[sel], J[sel], full=True)
            pn = Polar(c=c, rigorous=False)
            x0 = pn.xb()
            for q, i in enumerate(sel):
                if not ok_a[q]:
                    continue
                x, _, conv = pn.newton_step(x0, c.ybus((int(K[i]), int(J[i])))[0], tol=1e-11)
                if not conv:
                    nonconv.append([int(K[i]), int(J[i])])
                    continue
                dv = np.abs(pn.full(x)[1][p.pq] - p.vm[p.pq] - YH[q, p.vsl])
                bnd = IO[q, p.vsl] + bd[q]
                worst = max(worst, float((dv / np.maximum(bnd, 1e-300)).max()))
                if np.any(dv > bnd):
                    viol.append(dict(pair=[int(K[i]), int(J[i])], excess=float((dv - bnd).max())))
            row.update(pair_recheck_ok=float(ok_a.mean()), checked_direct=len(sel))
        elif len(sel):
            ok_a, bound = ap.certify(K[sel], J[sel]) if direct else ap.pair(K[sel], J[sel])[::2]
            sd = ~ok_scan[sel]                           # checked pairs that only the direct test screens out
            _, dL, _, _, _ = p.enclose(K[sel], J[sel])
            pn = Polar(c=c, rigorous=False)
            x0 = pn.xb()
            for q, i in enumerate(sel):
                if not ok_a[q]:
                    continue
                x, _, conv = pn.newton_step(x0, c.ybus((int(K[i]), int(J[i])))[0], tol=1e-11)
                if not conv:
                    nonconv.append([int(K[i]), int(J[i])])
                    continue
                vm = pn.full(x)[1]
                dv = np.abs(vm[p.pq] - p.vm[p.pq] - dL[q, p.nth:])
                r = dv / np.maximum(bound[q], 1e-300)
                worst = max(worst, float(r.max()))
                if np.any(dv > bound[q] + 1e-9):
                    viol.append(dict(pair=[int(K[i]), int(J[i])], excess=float((dv - bound[q]).max())))
            row.update(pair_recheck_ok=float(ok_a.mean()), checked_direct=int(sd.sum()))
        row.update(checked=len(sel), violations=viol, newton_failed_on_certified=nonconv, worst_ratio=worst,
                   seconds=round(time.time() - t0, 1))
        log(lam, op, {k: v for k, v in row.items() if k not in ("violations",)})
    except Exception as exc:                             # record, never invent
        row.update(failed=repr(exc), trace=traceback.format_exc()[-800:])
        log(lam, op, "FAILED", repr(exc))
    rows.append(row)
    OUT.write_text(json.dumps(dict(case=TAG, form=form, scan=scan, cert={k: (list(v) if isinstance(v, tuple) else v)
                                                                for k, v in CERT.items()},
                                   n_el=n_el, n_pairs=n_pairs, n_check=n_check, seed=seed, cells=rows),
                              indent=1, default=float))
log("wrote", OUT)
