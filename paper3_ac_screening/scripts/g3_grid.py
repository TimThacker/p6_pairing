"""Part G, step 3: the operating-point grid (paper3_ac_screening/notes/part_g_nonlinearity_index.md, G.3).

    uv run python paper3_ac_screening/scripts/g3_grid.py case118 [c4=1] [n_single=300]

Cells: lam in {0.8, 0.9, 1.0, 1.1} as given, and the variants vset-, qload+, redisp of
``p6bound.common.cases.OPS`` at lam = 1.0. Per cell:

* ``g1_index.py`` (indices and N-1 screening counts), run as a subprocess;
* with ``c4=1`` (IEEE 118, ACTIVSg200): C4 self-screening and pair coverage over all non-islanding pairs, for
  the default test (global box, terminal form, per-pair gain F1) and for per-element boxes with the
  difference form (F.8), and their union.

Writes ``paper3_ac_screening/results/g3_grid_<case>.json``. Cells whose base AC power flow does not solve are recorded
as failed.
"""
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import networkx as nx
import numpy as np

warnings.filterwarnings("ignore")
from p6bound.nonlinear.ac import ACCase  # noqa: E402
from p6bound.nonlinear.apriori import APriori  # noqa: E402
from p6bound.nonlinear.polar import Polar  # noqa: E402

case = sys.argv[1]
kw = dict(a.split("=") for a in sys.argv[2:])
do_c4 = kw.get("c4", "0") == "1"
n_single = kw.get("n_single", "300")
CELLS = [(0.8, None), (0.9, None), (1.0, None), (1.1, None), (1.0, "vset-"), (1.0, "qload+"), (1.0, "redisp")]
ROOT = Path(__file__).resolve().parents[2]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def pairs(c, good):
    G = nx.MultiGraph()
    G.add_nodes_from(range(c.nb))
    for o in range(c.nl):
        G.add_edge(int(c.f[o]), int(c.t[o]), key=o)
    K, J = [], []
    for a, k in enumerate(good):
        for j in good[a + 1:]:
            H = G.copy()
            H.remove_edge(int(c.f[k]), int(c.t[k]), key=int(k))
            H.remove_edge(int(c.f[j]), int(c.t[j]), key=int(j))
            if nx.is_connected(H):
                K.append(k)
                J.append(j)
    return np.array(K), np.array(J)


rows, PK = [], None
for lam, op in CELLS:
    tag = f"{lam}" + (f"_{op}" if op else "")
    row = dict(lam=lam, op=op)
    cmd = [sys.executable, str(ROOT / "paper3_ac_screening/scripts/g1_index.py"), case, str(lam), f"n_single={n_single}"]
    if op:
        cmd.append(f"op={op}")
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    gp = ROOT / "paper3_ac_screening" / "results" / f"g1_{case}_{tag}.json"
    if r.returncode != 0 or not gp.exists():
        row["failed"] = (r.stderr or r.stdout)[-400:]
        log(tag, "FAILED")
        rows.append(row)
        continue
    g = json.loads(gp.read_text())
    S = g["summary"]
    row.update(n=g["n_studied"], s_p50=S["s_o"]["p50"], share_s_lt_0p1=S["share_s_below_0.1"],
               e_ang_L_p50=S["e_ang_L"]["p50"], e_ang_L_p90=S["e_ang_L"]["p90"], e_v_L_p50=S["e_v_L"]["p50"],
               e_ang_DC_p50=S["e_ang_DC"]["p50"], e_flow_DC_p50=S["e_flow_DC"]["p50"], dv_ac_p50=S["dv_ac"]["p50"],
               c3_single_share=S["c3_single_share"], screen=g["screen"])
    log(tag, "indices", {k: row[k] for k in ("s_p50", "share_s_lt_0p1", "e_ang_L_p50", "e_ang_DC_p50")})
    if do_c4:
        c = ACCase(lam, name=case, op=op)
        p = Polar(c=c)
        good = np.array(g["K"])
        if PK is None:
            PK, PJ = pairs(c, good)                     # topology is the same in every cell
        common = dict(cap_th=0.3, cap_v=0.1, alphas=(0.25, 0.49, 0.85), gain="pair", elements=good)
        res = {}
        for name, opt in (("default", dict(form="terminal")), ("element_vdiff", dict(form="vdiff", boxes="element"))):
            t0 = time.time()
            ap = APriori(p, **common, **opt)
            ok = ap.pair_theta(PK, PJ)[0]
            light = (ap.light_el if "element" in name else ap.light).any(0)
            res[name] = ok
            row[f"light_{name}"] = float(light.mean())
            row[f"pairs_{name}"] = float(ok.mean())
            row[f"sec_{name}"] = round(time.time() - t0, 1)
        row["pairs_union"] = float((res["default"] | res["element_vdiff"]).mean())
        row["n_pairs"] = len(PK)
        log(tag, "C4", {k: row[k] for k in row if k.startswith(("light_", "pairs_"))})
    rows.append(row)
    (ROOT / "paper3_ac_screening" / "results" / f"g3_grid_{case}.json").write_text(json.dumps(dict(case=case, cells=rows), indent=1,
                                                                             default=float))
log("done")
