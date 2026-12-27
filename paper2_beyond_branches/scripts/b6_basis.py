"""Part B: witness size against the active rows at the optimal vertex (Theorem B1 with its degeneracy term).

For every first contingency that is secured by redispatch or insecure, at the vertex of the last LP: the
number of variables n (one more in phase 1, for the relaxation t), the variables strictly inside their
bounds |F|, the active rows r, the degeneracy delta = (1 + active bounds + r) - n, and the witness. The
counting identity r = |F| - 1 + delta (+ 1 in phase 1) and witness <= r are checked.

    uv run python paper2_beyond_branches/scripts/b6_basis.py case118 lam=0.9 shed=0 n_k=0 deadline=1500   # n_k=0: all
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

warnings.filterwarnings("ignore")
from p6bound.linear.adjust import Adjuster  # noqa: E402
from p6bound.linear.search import setup  # noqa: E402

TOL = 1e-8
name = sys.argv[1]
kw = dict(a.split("=") for a in sys.argv[2:])
lam, shed, nk = float(kw.get("lam", 0.9)), bool(int(kw.get("shed", 0))), int(kw.get("n_k", 0))
deadline = time.time() + float(kw.get("deadline", 1500))
c = setup(name)
ad = Adjuster(c=c, lam=lam, shed=shed)
ub = np.r_[np.maximum(ad.hi, 0), np.maximum(-ad.lo, 0), ad.pdl]
ks = c["E"] if nk == 0 else np.sort(np.random.default_rng(0).choice(c["E"], min(nk, len(c["E"])), replace=False))

last = {}
solve = ad._solve


def spy_solve(A, bub):
    out = solve(A, bub)
    if len(A):
        last["solve"] = (A, bub)
    return out


def vertex(A, bub, phase1):
    G, L = ad.G, ad.L
    M = np.hstack([A[:, :G], -A[:, :G], A[:, G:]])
    n = 2 * G + L
    cost = np.r_[np.ones(2 * G), ad.shed_cost * np.ones(L)]
    Aeq = np.r_[np.ones(G), -np.ones(G), np.ones(L)]
    bnds = [(0, h) for h in ub]
    if phase1:
        M, cost, Aeq = np.hstack([M, -np.ones((len(M), 1))]), np.r_[np.zeros(n), 1.0], np.r_[Aeq, 0.0]
        bnds = bnds + [(None, None)]
    r = linprog(cost, A_ub=M, b_ub=bub, A_eq=Aeq[None, :], b_eq=[0], bounds=bnds, method="highs-ds")
    x = r.x[:n]
    lo, hi = x <= TOL, x >= ub - TOL
    active_bounds = int(np.sum(lo | hi))                       # a variable with zero range counts once
    rows = int(np.sum(np.abs(M @ r.x - bub) <= TOL))
    wit = int(np.sum(np.abs(r.ineqlin.marginals) > TOL))
    F = int(np.sum(~lo & ~hi))
    N = n + int(phase1)
    return dict(n=N, F=F, rows_active=rows, delta=1 + active_bounds + rows - N, witness=wit)


ad._solve = spy_solve
out = []
for k in ks:
    if time.time() > deadline:
        print("deadline")
        break
    last.clear()
    r = ad.first(int(k), "search")
    if r["status"] == "pass0":
        continue
    if r["status"] == "pass_rd":
        v = vertex(*last["solve"], False)
    else:
        # the last LP of a failed k is inside the deletion filter: take the phase-1 constraints instead
        rows = {}
        orig = ad._phase1

        def grab(A, bub):
            rows["p1"] = (A, bub)
            return orig(A, bub)

        ad._phase1 = grab
        ad.first(int(k), "search")
        ad._phase1 = orig
        v = vertex(*rows["p1"], True)
    v.update(k=int(k), status=r["status"], iis=r["witness_rows"] if r["status"] == "fail" else None,
             d=ad.NU - 1, ident=v["rows_active"] == v["F"] - 1 + v["delta"] + (r["status"] == "fail"))
    out.append(v)
p = Path(__file__).resolve().parents[2] / "paper2_beyond_branches" / "results" / f"b6_{name}_{lam}_{int(shed)}.json"
p.write_text(json.dumps(dict(case=name, lam=lam, shed=shed, n_first=len(ks), rows=out), indent=0))
for st in ("pass_rd", "fail"):
    R = [v for v in out if v["status"] == st]
    if R:
        print(name, lam, shed, st, len(R), "identity", sum(v["ident"] for v in R), "witness<=active", sum(v["witness"] <= v["rows_active"] for v in R),
              "nondegenerate", sum(v["delta"] == 0 for v in R), "witness=active", sum(v["witness"] == v["rows_active"] for v in R),
              "max witness", max(v["witness"] for v in R), "max active", max(v["rows_active"] for v in R),
              "max iis", max((v["iis"] or 0) for v in R), "iis<=active", sum((v["iis"] or 0) <= v["rows_active"] for v in R))
