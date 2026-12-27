"""Part B on a large system: bound-based separation against enumeration, for a sample of first contingencies.

Usage: python b5_systems.py <case> [n_k=40] [lam=0.9] [shed=0]

Reports, per sampled first contingency, whether the two separations agree (status,
redispatch, witness), the row evaluations of each, and Theorem B1 (witness <= |F| - 1).
"""
import json
import sys
import time
import warnings
from collections import Counter

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.linear.adjust import Adjuster
from p6bound.linear.search import setup

name = sys.argv[1]
kw = dict(a.split("=") for a in sys.argv[2:])
nk, lam, shed = int(kw.get("n_k", 40)), float(kw.get("lam", 0.9)), bool(int(kw.get("shed", 0)))
rng = np.random.default_rng(0)
c = setup(name)
ad = Adjuster(c=c, lam=lam, shed=shed)
ks = np.sort(rng.choice(c["E"], min(nk, len(c["E"])), replace=False))
rows = []
ts = te = 0.0
for k in ks:
    t = time.time(); rs = ad.first(int(k), "search"); ts += time.time() - t
    t = time.time(); re_ = ad.first(int(k), "enum"); te += time.time() - t
    agree = rs["status"] == re_["status"] and abs(rs.get("redispatch", 0) - re_.get("redispatch", 0)) < 1e-8
    rows.append(dict(k=int(k), status=rs["status"], agree=bool(agree), evals=rs["evals"], evals_enum=re_["evals"],
                     witness=rs.get("witness_rows"), b1=rs.get("b1_bound")))
st = Counter(r["status"] for r in rows)
ev_s, ev_e = sum(r["evals"] for r in rows), sum(r["evals_enum"] for r in rows)
b1 = [(r["witness"], r["b1"]) for r in rows if r["status"] == "pass_rd"]
print(f"{name} lam={lam} shed={shed}: {len(rows)} first contingencies, status {dict(st)}; agree {sum(r['agree'] for r in rows)}/{len(rows)}; "
      f"row evals search {ev_s:.2e} vs enum {ev_e:.2e} ({ev_e / max(ev_s, 1):.0f}x); time {ts:.0f}s vs {te:.0f}s; "
      f"B1 witness <= |F|-1: {sum(w <= bnd for w, bnd in b1)}/{len(b1)}, max witness {max([w for w, _ in b1], default=0)}",
      flush=True)
json.dump(dict(case=name, lam=lam, shed=shed, rows=rows), open(f"paper2_beyond_branches/results/b5_{name}_{lam}_{int(shed)}.json", "w"))
