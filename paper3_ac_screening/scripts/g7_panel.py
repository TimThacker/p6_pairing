"""Tightening panel: pair coverage of C4 exact-test variants on in-sample and held-out networks.

    uv run python paper3_ac_screening/scripts/g7_panel.py neumann=0,4,8,16 [cases=case39,case57,case30,case89pegase,case118]

Uses the element and pair samples of ``g6_soundness.py`` (seed 0, same sizes) at lam = 1, so a variant is judged
on networks it was not developed on. Writes ``paper3_ac_screening/results/g7_panel_<param>.json``.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.nonlinear.ac import ACCase  # noqa: E402
from p6bound.nonlinear.acsearch import ACVoltageSearch  # noqa: E402
from p6bound.nonlinear.apriori import APriori  # noqa: E402
from p6bound.nonlinear.polar import Polar  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
kw = dict(a.split("=") for a in sys.argv[1:])
cases = kw.pop("cases", "case39,case57,case30,case89pegase,case118").split(",")
(param, vals), = kw.items()


def conv(v):
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v


vals = [conv(v) for v in vals.split(",")]
ROOT = Path(__file__).resolve().parents[2]
out = {}
for case in cases:
    g = json.loads((ROOT / "paper3_ac_screening" / "results" / f"g6_soundness_{case}.json").read_text())
    c = ACCase(1.0, name=case)
    p = Polar(c=c, rigorous=True)
    # rebuild g6's samples (same seed and order)
    import networkx as nx
    rng = np.random.default_rng(g["seed"])
    G = nx.MultiGraph()
    G.add_nodes_from(range(c.nb))
    for o in range(c.nl):
        G.add_edge(int(c.f[o]), int(c.t[o]), key=o)

    def conn(outs):
        H = G.copy()
        for o in outs:
            H.remove_edge(int(c.f[o]), int(c.t[o]), key=int(o))
        return nx.is_connected(H)
    single = [o for o in range(c.nl) if conn([o])]
    el = np.sort(rng.choice(single, g["n_el"], replace=False)) if len(single) > g["n_el"] else np.array(single)
    K, J = map(np.array, zip(*[(k, j) for a, k in enumerate(el) for j in el[a + 1:] if conn([k, j])]))
    if len(K) > g["n_pairs"]:
        s = np.sort(rng.choice(len(K), g["n_pairs"], replace=False))
        K, J = K[s], J[s]
    out[case] = {}
    for v in vals:
        t0 = time.time()
        ap = APriori(p, **dict(ACVoltageSearch.APRIORI[1], **{param: v}), elements=el)
        ok = ap.pair_theta(K, J)[0]
        L = ap.light_el.any(0)
        union = ok if v == vals[0] else union | ok
        out[case][str(v)] = dict(covered=float(ok.mean()), union_so_far=float(union.mean()), light_light=float(np.mean(L[ap.pos[K]] & L[ap.pos[J]])),
                                 seconds=round(time.time() - t0, 1))
        print(case, param, v, out[case][str(v)], flush=True)
(ROOT / "paper3_ac_screening" / "results" / f"g7_panel_{param}.json").write_text(json.dumps(out, indent=1))
