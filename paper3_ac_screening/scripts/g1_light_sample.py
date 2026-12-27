"""Part G, step 1: C4 self-screening against the contraction factor on a sample of elements (large systems).

    uv run python paper3_ac_screening/scripts/g1_light_sample.py case1354pegase [n=100]

Uses the first ``n`` (seeded) elements of the ``g1_index.py`` sample. Writes ``paper3_ac_screening/results/g1_light_<case>.json``.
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
n = int(dict(a.split("=") for a in sys.argv[2:]).get("n", 100))
g = json.load(open(f"paper3_ac_screening/results/g1_{case}_1.0.json"))
rng = np.random.default_rng(1)
pick = np.sort(rng.choice(len(g["K"]), min(n, len(g["K"])), replace=False))
K = np.array(g["K"])[pick]
s = np.array(g["s_o"])[pick]
t0 = time.time()
p = Polar(1.0, name=case, rigorous=True)
ap = APriori(p, cap_th=0.3, cap_v=0.1, elements=K, alphas=(0.15, 0.25, 0.35, 0.45, 0.49, 0.7, 0.85, 0.95))
light = ap.light.any(0)
bins = [0, 0.02, 0.05, 0.1, 0.25, np.inf]
tab = [dict(lo=bins[i], hi=bins[i + 1], n=int(((s >= bins[i]) & (s < bins[i + 1])).sum()),
            light=int((light & (s >= bins[i]) & (s < bins[i + 1])).sum())) for i in range(len(bins) - 1)]
out = dict(case=case, n=len(K), light=int(light.sum()), K=K.tolist(), s_o=s.tolist(), light_el=light.tolist(),
           light_share_by_s=tab, seconds=round(time.time() - t0, 1))
print(json.dumps({k: v for k, v in out.items() if k not in ("K", "s_o", "light_el")}, default=float))
json.dump(out, open(f"paper3_ac_screening/results/g1_light_{case}.json", "w"), indent=1, default=float)
