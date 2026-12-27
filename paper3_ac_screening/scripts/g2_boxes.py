"""Part G / F.8: per-element cap boxes and the choice of majorant form for the single fixed points of C4.

    uv run python paper3_ac_screening/scripts/g2_boxes.py case118 [n=all|100]

Self-screening (any alpha on a 3-point grid) for: the global cap box (0.3 / 0.1, terminal form, the C4 default),
per-element boxes with the terminal form, per-element boxes with the difference form (C.6'), and the union
of the two forms (each is a valid test). Binned by the C3 contraction factor ``s_o`` of
``g1_index.py``. Writes ``paper3_ac_screening/results/g2_boxes_<case>.json``.
"""
import json
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.nonlinear.apriori import APriori  # noqa: E402
from p6bound.nonlinear.polar import Polar  # noqa: E402

case = sys.argv[1]
kw = dict(a.split("=") for a in sys.argv[2:])
g = json.load(open(f"paper3_ac_screening/results/g1_{case}_1.0.json"))
K, s = np.array(g["K"]), np.array(g["s_o"])
if kw.get("n", "all") != "all":
    pick = np.sort(np.random.default_rng(1).choice(len(K), min(int(kw["n"]), len(K)), replace=False))
    K, s = K[pick], s[pick]
T0 = time.time()
p = Polar(1.0, name=case, rigorous=True)
common = dict(cap_th=0.3, cap_v=0.1, elements=K, alphas=(0.25, 0.49, 0.85))
L, secs = {}, {}
for name, opt in (("global_terminal", dict(form="terminal")),
                  ("element_terminal", dict(form="terminal", boxes="element")),
                  ("element_vdiff", dict(form="vdiff", boxes="element"))):
    t0 = time.time()
    ap = APriori(p, **common, **opt)
    L[name] = (ap.light_el if opt.get("boxes") == "element" else ap.light).any(0)
    secs[name] = round(time.time() - t0, 1)
    print(f"[{time.time() - T0:6.0f}s] {name}: light {L[name].sum()}/{len(K)}", flush=True)
L["element_union"] = L["element_terminal"] | L["element_vdiff"]
bins = [0, 0.02, 0.05, 0.1, 0.25, np.inf]
tab = []
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (s >= lo) & (s < hi)
    tab.append(dict(lo=lo, hi=hi, n=int(m.sum()), **{k: int((v & m).sum()) for k, v in L.items()}))
out = dict(case=case, n=len(K), light={k: int(v.sum()) for k, v in L.items()}, by_s=tab, seconds=secs)
print(json.dumps(out, default=float))
json.dump(dict(out, K=K.tolist(), s_o=s.tolist(), **{f"light_{k}": v.tolist() for k, v in L.items()}),
          open(f"paper3_ac_screening/results/g2_boxes_{case}.json", "w"), indent=1, default=float)
