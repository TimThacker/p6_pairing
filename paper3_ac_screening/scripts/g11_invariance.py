"""Part G.10: invariance of the outage contraction factor ``s_o`` (Proposition G2), checked numerically.

    uv run python paper3_ac_screening/scripts/g11_invariance.py [n_dense=12]

Three checks on IEEE 118 at λ = 1.0, every non-islanding single outage:

1. *Uniform equation scaling, end to end.* The power base 100 MVA -> 1000 MVA divides every per-unit power and
   admittance by 10, i.e. ``F -> S F`` with ``S = I / 10``. ``s_o`` must not move (beyond rounding).
2. *The reported ``spec`` is the Perron root.* ``Polar.enclose`` reports a Collatz–Wielandt upper bound
   ``max_i (L w)_i / w_i`` on the spectral radius of ``L = |E J_o^-1| N(t)``. For ``n_dense`` outages, ``L`` is
   formed column by column and its spectral radius computed densely; then ``rho(D L D^-1) = rho(L)`` for random
   positive diagonal ``D`` (the change of edge units of Proposition G2).
3. *Non-diagonal changes are not covered.* The terminal and difference forms describe the same edge state through
   coordinates related by a non-diagonal map (``d_b = v_f - v_t``). Their ``s_o`` differ, which is the stated limit.

Writes ``paper3_ac_screening/results/g11_invariance_case118.json``.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
import pandapower.networks as pn  # noqa: E402

from p6bound.nonlinear.ac import ACCase  # noqa: E402
from p6bound.nonlinear.polar import Polar  # noqa: E402

kw = dict(a.split("=") for a in sys.argv[1:])
n_dense = int(kw.get("n_dense", 12))
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper3_ac_screening" / "results" / "g11_invariance_case118.json"


def case_with_base(sn):
    orig = pn.case118

    def patched():
        net = orig()
        net.sn_mva = sn
        return net
    pn.case118 = patched
    try:
        return ACCase(1.0)
    finally:
        pn.case118 = orig


def singles(c):
    import scipy.sparse as sp
    import scipy.sparse.csgraph as cg
    out = []
    for b in range(c.nl):
        keep = np.ones(c.nl, bool)
        keep[b] = False
        A = sp.coo_matrix((np.ones(keep.sum()), (c.f[keep], c.t[keep])), shape=(c.nb, c.nb))
        if cg.connected_components(A, directed=False)[0] == 1:
            out.append(b)
    return np.array(out)


res = {}
c100 = case_with_base(100.0)
c1000 = case_with_base(1000.0)
K = singles(c100)
spec = {}
for name, c, forms in (("base100", c100, ("terminal", "diff")), ("base1000", c1000, ("terminal", "diff")),
                       ("terminal", c100, ("terminal",)), ("diff", c100, ("diff",))):
    p = Polar(c=c, forms=forms)
    ok, dL, yL, rho, sp_ = p.enclose(K)
    spec[name] = sp_
    print(name, "median s_o", np.median(sp_), "ok", int(ok.sum()), "/", len(K), flush=True)
rel = np.abs(spec["base1000"] - spec["base100"]) / np.maximum(spec["base100"], 1e-300)
res["base_change"] = dict(n=len(K), max_rel_change=float(rel.max()), median_s_o=float(np.median(spec["base100"])))
print("1. power base 100 -> 1000 MVA: max relative change of s_o", rel.max(), flush=True)

# 2. dense Perron root of L for a sample of outages, and rho(D L D^-1)
p = Polar(c=c100)
rng = np.random.default_rng(0)
sample = rng.choice(K, size=min(n_dense, len(K)), replace=False)
rows = []
for k in sample:
    ok, dL, yL, rho, sp_ = p.enclose(np.array([k]))
    Jp, _, _ = p.single_inverse(np.array([k]), with_P=True)
    G = np.abs(p.Esp @ Jp[0])
    live = np.ones((1, c100.nl), bool)
    live[0, k] = False
    a = np.abs(yL)
    a[:, :c100.nl] *= live
    a[:, p.dsl] *= live
    _, Nfun = p._rbar(a + rho, live)
    nc = p.nc
    L = np.zeros((nc, nc))
    for i in range(nc):                            # L e_i, column by column
        e = np.zeros((1, nc))
        e[0, i] = 1.0
        L[:, i] = G @ Nfun(e)[0]
    lam = float(np.max(np.abs(np.linalg.eigvals(L))))
    d = np.exp(rng.normal(size=nc) * 2)
    lam_d = float(np.max(np.abs(np.linalg.eigvals((d[:, None] * L) / d[None, :]))))
    rows.append(dict(k=int(k), spec=float(sp_[0]), perron=lam, perron_scaled=lam_d))
    print(f"   k {k}: reported {sp_[0]:.6f} >= Perron root {lam:.6f}; after random D: {lam_d:.6f}", flush=True)
res["dense"] = rows
print("2. spec >= Perron root on all:", all(r["spec"] >= r["perron"] * (1 - 1e-9) for r in rows),
      "| max |rho(DLD^-1) - rho(L)| / rho(L):",
      max(abs(r["perron_scaled"] - r["perron"]) / max(r["perron"], 1e-300) for r in rows), flush=True)

# 3. terminal vs difference coordinates (a non-diagonal change)
ratio = spec["diff"] / np.maximum(spec["terminal"], 1e-300)
res["forms"] = dict(median_terminal=float(np.median(spec["terminal"])), median_diff=float(np.median(spec["diff"])),
                    ratio_p10=float(np.quantile(ratio, 0.1)), ratio_p90=float(np.quantile(ratio, 0.9)))
print("3. difference / terminal form s_o: p10", res["forms"]["ratio_p10"], "p90", res["forms"]["ratio_p90"])
OUT.write_text(json.dumps(res, indent=1))
