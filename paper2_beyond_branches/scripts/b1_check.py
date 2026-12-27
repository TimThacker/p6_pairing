import json
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from collections import Counter

from p6bound.linear.adjust import Adjuster
from p6bound.linear.search import setup

c = setup("case118")
# sanity: post-k LODF bound |d^(k)_mj| <= xi^(k)_m / sqrt(b_j Q^(k)_jj)
D, Q, b = c["D"], c["Q"], c["b"]; worst = 0
for k in c["E"][::7]:
    Qk = np.diag(Q) - Q[:, k] ** 2 / Q[k, k]
    for j in c["E"][::5]:
        if j == k or 1 - D[k, j] * D[j, k] < 1e-9: continue
        d = (D[:, j] + D[:, k] * D[k, j]) / (1 - D[k, j] * D[j, k]); d[[k, j]] = 0
        bound = np.sqrt(np.maximum(b * Qk, 0)) / np.sqrt(b[j] * Qk[j])
        worst = max(worst, np.max(np.abs(d) / np.maximum(bound, 1e-300)))
print("max |d^(k)_mj| / bound (must be <= 1):", worst)
for lam, shed in ((0.8, False), (0.9, False), (1.0, False), (0.8, True), (0.9, True), (1.0, True)):
    ref = json.load(open(f"paper1_linear_bounding_sets/results/redispatch_{lam}{'_shed' if shed else ''}.json"))["results"]
    ad = Adjuster(c=c, lam=lam, shed=shed)
    t = time.time(); rs = ad.run("search"); ts = time.time() - t
    t = time.time(); re_ = ad.run("enum"); te = time.time() - t
    same = sum(a["status"] == b["status"] for a, b in zip(rs, ref))
    samew = sum(a.get("witness_j") == b.get("witness_j") and a.get("witness_rows") == b.get("witness_rows") for a, b in zip(rs, ref))
    samerd = max((abs(a["redispatch"] - b["redispatch"]) for a, b in zip(rs, ref) if a["status"] == "pass_rd" and b["status"] == "pass_rd"), default=0)
    ev_s = sum(r["evals"] for r in rs); ev_e = sum(r["evals"] for r in re_)
    st = Counter(r["status"] for r in rs)
    b1f = [(r["witness_rows"], r["b1_bound"]) for r in rs if r["status"] == "pass_rd"]
    b1i = [(r["ph1_rows"], r["b1_bound"], r["witness_rows"]) for r in rs if r["status"] == "fail"]
    okf = all(w <= bnd for w, bnd in b1f); oki = all(p <= bnd for p, bnd, _ in b1i)
    print(f"lam={lam} shed={shed}: status {dict(st)}; status match {same}/{len(ref)}, witness match {samew}/{len(ref)}, "
          f"max |redispatch diff| {samerd:.2e}; row evals search {ev_s} vs enum {ev_e} ({ev_e/ev_s:.0f}x); time {ts:.1f}s vs {te:.1f}s")
    print(f"   Thm B1 feasible: witness rows <= |F|-1 for all: {okf}; max witness {max([w for w,_ in b1f], default=0)}, "
          f"|F|-1 distribution {Counter(bnd for _, bnd in b1f)}")
    print(f"   Thm B1 infeasible: phase-1 support <= |F_u|: {oki}; (ph1 support, bound, IIS) {Counter(b1i).most_common(6)}")
