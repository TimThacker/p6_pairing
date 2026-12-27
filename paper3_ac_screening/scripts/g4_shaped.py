"""F.9: pair coverage of the C4 variants (global / element boxes, terminal / difference form, F1 / shaped).

    uv run python paper3_ac_screening/scripts/g4_shaped.py case_illinois200 [alphas=0.25,0.49,0.7,0.85,0.95]

All non-islanding pairs among the studied elements of ``g1_index.py`` (IEEE 118: the stored pair set).
Writes ``paper3_ac_screening/results/g4_shaped_<case>.json``.
"""
import json
import sys
import time
import warnings

import networkx as nx
import numpy as np

warnings.filterwarnings("ignore")
from p6bound.nonlinear.apriori import APriori  # noqa: E402
from p6bound.nonlinear.polar import Polar  # noqa: E402

case = sys.argv[1]
kw = dict(a.split("=") for a in sys.argv[2:])
al = tuple(float(a) for a in kw.get("alphas", "0.25,0.49,0.7,0.85,0.95").split(","))
p = Polar(1.0, name=case, rigorous=True)
if case == "case118":
    d = np.load("paper1_linear_bounding_sets/results/ac_loads_1.0.npz")
    K, J = d["K"].astype(int), d["J"].astype(int)
    good = None
else:
    good = np.array(json.load(open(f"paper3_ac_screening/results/g1_{case}_1.0.json"))["K"])
    c = p.c
    G = nx.MultiGraph()
    G.add_nodes_from(range(c.nb))
    for o in range(c.nl):
        G.add_edge(int(c.f[o]), int(c.t[o]), key=o)
    KK, JJ = [], []
    for a, k in enumerate(good):
        for j in good[a + 1:]:
            H = G.copy()
            H.remove_edge(int(c.f[k]), int(c.t[k]), key=int(k))
            H.remove_edge(int(c.f[j]), int(c.t[j]), key=int(j))
            if nx.is_connected(H):
                KK.append(k)
                JJ.append(j)
    K, J = np.array(KK), np.array(JJ)
res, oks = {}, {}
for form in ("terminal", "vdiff"):
    for boxes in ("global", "element"):
        t0 = time.time()
        ap = APriori(p, cap_th=0.3, cap_v=0.1, alphas=al, gain="shaped", form=form, boxes=boxes, elements=good)
        t1 = time.time()
        ok1 = ap.pair_theta_f1(K, J)[0]
        ok2 = ap.pair_theta(K, J)[0]
        name = f"{boxes}_{form}"
        oks[name + "_F1"], oks[name + "_shaped"] = ok1, ok2
        light = (ap.light_el if boxes == "element" else ap.light).any(0)
        res[name] = dict(light=int(light.sum()), F1=float(ok1.mean()), shaped=float(ok2.mean()),
                         setup_s=round(t1 - t0, 1), pairs_s=round(time.time() - t1, 1))
        print(name, res[name], flush=True)
u = np.any(list(oks.values()), 0)
out = dict(case=case, alphas=al, n_pairs=len(K), n_elements=int(len(good) if good is not None else p.c.nl),
           variants=res, union=float(u.mean()))
print("union", out["union"])
json.dump(out, open(f"paper3_ac_screening/results/g4_shaped_{case}.json", "w"), indent=1, default=float)
