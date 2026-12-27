"""Which term of the exact-family pair test (F.11) binds on self-screening pairs that fail?

    uv run python paper3_ac_screening/scripts/g5_pairdiag.py case_illinois200 form=vdiff

Re-evaluates the first try (``w = 4 pibar + 1e-4``) of :meth:`APriori._scan_el` for the exact family and
records per pair: ``kappa0`` (single remainders pushed through), ``kD`` (box-growth corrections),
``lxy``, ``gamma``, ``beta_d``, ``pibar`` and the reason the scalar test fails (``gamma >= 1``, no root, box) and whether F.12's componentwise test
passes it. Also the
same quantities for the pairs that pass. Writes ``paper3_ac_screening/results/g5_pairdiag_<case>.json``.
"""
import json
import sys
import warnings
from collections import Counter

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.linear.search import setup  # noqa: E402
from p6bound.nonlinear.acsearch import ACVoltageSearch  # noqa: E402
from p6bound.nonlinear.apriori import APriori  # noqa: E402
from p6bound.nonlinear.polar import Polar  # noqa: E402

case = sys.argv[1]
form = dict(a.split("=") for a in sys.argv[2:]).get("form", "terminal")
p = Polar(1.0, name=case, rigorous=True)
c0 = setup(case)
K, J = c0["K"][~c0["island"]], c0["J"][~c0["island"]]
kw = dict(ACVoltageSearch.APRIORI[1], form=form)
ok_sc = APriori(p, **kw, vector=False).pair_theta(K, J)[0]       # scalar test (F.11)
ap = APriori(p, **kw)
ap._el_tables()
ok_all = ap.pair_theta(K, J)[0]                                   # with the componentwise test (F.12)
print("scalar pass", int(ok_sc.sum()), "vector pass", int(ok_all.sum()), "lost", int((ok_sc & ~ok_all).sum()),
      flush=True)
c = ap.coupling(K, J)
k, j = ap.pos[K], ap.pos[J]
cf = c / (1 - c)
pib = np.hypot(ap.pi[k, j], ap.pi[j, k]) / (1 - c)
Lt = ap.light_el
g = 0
cand = np.flatnonzero(Lt[g, k] & Lt[g, j] & (c < 1))
print("pairs", len(K), "light-light", len(cand), "pass", int(ok_all.sum()), flush=True)
free = ~np.isfinite(ap.cap)
rows = []
for c0_ in range(0, len(cand), 300):
    idx = cand[c0_:c0_ + 300]
    kk, jj = k[idx], j[idx]
    Z, E = ap.zeta[kk] + ap.zeta[jj], ap.eta[kk] + ap.eta[jj]
    ch = ap.chi_el[g]
    kap0 = (ch[jj, kk] + (ch[kk, kk] + ch[jj, kk]) * cf[idx]) + (ch[kk, jj] + (ch[jj, jj] + ch[kk, jj]) * cf[idx])
    tk, tj = ap.tt_el[g, kk], ap.tt_el[g, jj]
    w = 4 * pib[idx] + 1e-4
    Bk, Bj = ap.box_el[g, kk], ap.box_el[g, jj]
    B = Bk + Bj + w[:, None] * Z
    B[:, free] = np.inf
    cB = np.stack([ap.term_coef(b) for b in B])
    _, Dp = ap.shaped_profile(Z, E, cf[idx], coef=cB)
    B = Bk + Bj + w[:, None] * Dp
    B[:, free] = np.inf
    cB = np.stack([ap.term_coef(b) for b in B])
    bd, _ = ap._beta(Dp, E, cf[idx], cB)
    Dk = np.maximum(ap.rhat(tk, K[idx], cB) - ap.R_el[g, kk], 0)
    Dj = np.maximum(ap.rhat(tj, J[idx], cB) - ap.R_el[g, jj], 0)
    kD = ap._lam(Dk, Dp, E, cf[idx]) + ap._lam(Dj, Dp, E, cf[idx])
    lxy = 2 * ap._lam(ap._qxy(tk, tj, cB), Dp, E, cf[idx])
    gam = 2 * ap._lam(ap._qxy(tk + tj, Dp, cB), Dp, E, cf[idx])
    q1 = kap0 + kD + lxy
    one = 1 - gam
    disc = one ** 2 - 4 * bd * (q1 + pib[idx])
    for q in range(len(idx)):
        why = ("pass" if ok_sc[idx[q]] else "pass_vector" if ok_all[idx[q]] else "gamma>=1" if one[q] <= 0 else "no_root" if disc[q] <= 0
               else "box_or_retry")
        rows.append(dict(i=int(idx[q]), why=why, kap0=float(kap0[q]), kD=float(kD[q]), lxy=float(lxy[q]),
                         gam=float(gam[q]), beta=float(bd[q]), pib=float(pib[q]), c=float(c[idx[q]])))
print(Counter(r["why"] for r in rows))
for why in ("pass", "pass_vector", "gamma>=1", "no_root", "box_or_retry"):
    R = [r for r in rows if r["why"] == why]
    if R:
        print(why, {f: [round(float(np.quantile([r[f] for r in R], q)), 4) for q in (0.1, 0.5, 0.9)]
                    for f in ("kap0", "kD", "lxy", "gam", "beta", "pib", "c")})
json.dump(dict(case=case, form=form, n_pairs=len(K), scalar_pass=int(ok_sc.sum()), vector_pass=int(ok_all.sum()),
               rows=rows), open(f"paper3_ac_screening/results/g5_pairdiag_{case}_{form}.json", "w"))
