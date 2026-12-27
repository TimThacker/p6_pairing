"""Part G, step 1 analysis: how the indices of ``g1_index.py`` relate to what screening needs.

    uv run python paper3_ac_screening/scripts/g1_relate.py

* Per element (IEEE 118, ACTIVSg200, all singles): C4 self-screening (any alpha, cap 0.3 / 0.1) against each index.
  Reports the area under the ROC curve (AUC) of each index as a predictor of "not self-screening", and the share of self-screening
  elements by bin of the outage contraction factor.
* Per network (the four systems at lam = 1.0): index quantiles next to the targets stored by ``c11_systems.py``
  (C3 pair share, self-screening (C4) share and pair coverage, linear-screening misses / false alarms).

Writes ``paper3_ac_screening/results/g1_relate.json``.
"""
import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.nonlinear.apriori import APriori  # noqa: E402
from p6bound.nonlinear.polar import Polar  # noqa: E402

D = Path("data") / "nonlinear"
IDX = ("s_o", "rho_rel", "e_ang_L", "e_v_L", "e_ang_DC", "e_flow_DC", "dv_ac", "dth_ac")


def auc(score, pos):
    """P(score of a random positive > score of a random negative), ties count half."""
    s, y = np.asarray(score, float), np.asarray(pos, bool)
    m = np.isfinite(s)
    s, y = s[m], y[m]
    if y.all() or not y.any():
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    r = np.empty(len(s))
    r[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                       # average ranks over ties
        k = s == v
        r[k] = r[k].mean()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


out = dict(per_element={}, per_network=[])
for case in ("case118", "case_illinois200"):
    g = json.loads((D / f"g1_{case}_1.0.json").read_text())
    K = np.array(g["K"])
    p = Polar(1.0, name=case, rigorous=True)
    ap = APriori(p, cap_th=0.3, cap_v=0.1, elements=K,
                 alphas=(0.15, 0.25, 0.35, 0.45, 0.49, 0.7, 0.85, 0.95))
    light = ap.light.any(0)
    res = dict(n=len(K), light=int(light.sum()), auc_not_light={})
    for k in IDX:
        res["auc_not_light"][k] = auc(g[k], ~light)
    s = np.array(g["s_o"])
    bins = [0, 0.02, 0.05, 0.1, 0.25, np.inf]
    res["light_share_by_s"] = [dict(lo=bins[i], hi=bins[i + 1], n=int(((s >= bins[i]) & (s < bins[i + 1])).sum()),
                                    light=int((light & (s >= bins[i]) & (s < bins[i + 1])).sum()))
                               for i in range(len(bins) - 1)]
    out["per_element"][case] = res
    print(case, json.dumps(res, default=float))

for case in ("case118", "case_illinois200", "case1354pegase", "case2869pegase"):
    gp, sp_ = D / f"g1_{case}_1.0.json", D / f"systems_{case}_1.0.json"
    if not gp.exists() or not sp_.exists():
        print("missing", case)
        continue
    g, s = json.loads(gp.read_text())["summary"], json.loads(sp_.read_text())
    row = dict(case=case,
               s_p50=g["s_o"]["p50"], s_p90=g["s_o"]["p90"], share_s_lt_0p1=g["share_s_below_0.1"],
               e_ang_L_p50=g["e_ang_L"]["p50"], e_ang_L_p90=g["e_ang_L"]["p90"],
               e_v_L_p50=g["e_v_L"]["p50"], e_ang_DC_p50=g["e_ang_DC"]["p50"], e_flow_DC_p50=g["e_flow_DC"]["p50"],
               dv_ac_p50=g["dv_ac"]["p50"], rho_rel_p50=g.get("rho_rel", {}).get("p50"),
               c3_pair_share=s["C3"]["certified"] / s["n_pairs"],
               c4_light_share=s["C4"]["light"] / s["C4"]["elements"],
               c4_pair_share=s["C4"]["certified"] / s["C4"]["pairs"],
               screen_missed=s["screen"]["missed"], screen_false=s["screen"]["false"], screen_ac=s["screen"]["ac"],
               screen_corr=s["screen"]["corr"])
    out["per_network"].append(row)
    print(json.dumps(row, default=float))
(D / "g1_relate.json").write_text(json.dumps(out, indent=1, default=float))
print("wrote", D / "g1_relate.json")
