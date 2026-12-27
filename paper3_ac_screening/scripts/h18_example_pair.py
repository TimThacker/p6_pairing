"""One screened-out pair in detail, for the figures of the AC paper (J3).

    OMP_NUM_THREADS=1 uv run python paper3_ac_screening/scripts/h18_example_pair.py case118

1. Screens every non-islanding pair of the case at load 1.0 with the fast settings and keeps the pairs whose
   proved intervals lie inside the calibrated voltage band (the pairs that a study excludes). The example is the
   kept pair with the largest proved radius at a load bus: the hardest pair that still passes.
2. Error bars: at every PQ bus the linear prediction, the proved radius, the band and the Newton solution.
3. The box map: T(delta) = delta - J_p^-1 f_p(x_b + delta), whose fixed points are the AC solutions of the pair.
   A 13 x 13 grid over two edge coordinates is filled with states of the box (linear programs over |E delta| <= t,
   extreme in a random direction of the other coordinates); their images under T use the full nonlinear equations.

Writes paper3_ac_screening/results/example_pair_<case>.json.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.optimize import linprog

warnings.filterwarnings("ignore")
from p6bound.nonlinear.ac import ACCase  # noqa: E402
from p6bound.nonlinear.acadjust import ac_vband  # noqa: E402
from p6bound.nonlinear.acsearch import ACVoltageSearch  # noqa: E402
from p6bound.nonlinear.apriori import APriori  # noqa: E402
from p6bound.nonlinear.polar import Polar  # noqa: E402

case = sys.argv[1]
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)  # noqa: E731
c = ACCase(1.0, name=case)
p = Polar(c=c, rigorous=True)
G = nx.MultiGraph()
G.add_nodes_from(range(c.nb))
for o in range(c.nl):
    G.add_edge(int(c.f[o]), int(c.t[o]), key=o)


def connected(outs):
    H = G.copy()
    for o in outs:
        H.remove_edge(int(c.f[o]), int(c.t[o]), key=int(o))
    return nx.is_connected(H)


el = np.array([o for o in range(c.nl) if connected([o])])
K, J = np.array([(k, j) for a, k in enumerate(el) for j in el[a + 1:]]).T
ap = APriori(p, **dict(ACVoltageSearch.APRIORI[1], form="vdiff", dense=True), elements=el)
log("tables", len(el), "elements", len(K), "pairs; edge coordinates", ap.nc)
vlo, vhi = ac_vband(case)
lo, hi = vlo[p.pq], vhi[p.pq]
best = None
rads = []
for s in range(0, len(K), 1500):
    ok, bd, T, B, R, YH, IO = ap.pair_direct(K[s:s + 1500], J[s:s + 1500], full=True)
    cen, rad = p.vm[p.pq] + YH[:, p.vsl], IO[:, p.vsl] + np.where(ok[:, None], bd, np.inf)
    keep = ok & np.all((cen - rad >= lo) & (cen + rad <= hi), 1)
    for i in np.flatnonzero(keep):
        rads.append(rad[i].max())
        if best is None or rad[i].max() > best[0]:
            best = (rad[i].max(), int(K[s + i]), int(J[s + i]), T[i].copy(), R[i].copy(), YH[i].copy(), IO[i].copy(),
                    cen[i].copy(), rad[i].copy())
    if time.time() - T0 > 900:
        log("deadline")
        break
log("excluded pairs", len(rads), "largest radius", best[0], "median of the maxima", float(np.median(rads)))
_, k, j, t, gr, yh, io, cen, rad = best

# Newton and the box map
pn = Polar(c=c, rigorous=False)
Y2 = c.ybus((k, j))[0]
x0 = pn.xb()
x, _, conv = pn.newton_step(x0, Y2, tol=1e-12)
assert conv
vac = pn.full(x)[1][p.pq]
assert np.all(np.abs(vac - cen) <= rad)
fp = lambda d: np.asarray(pn.mismatch(x0 + d, Y2))  # noqa: E731
Jp = np.asarray(pn.jac(x0, Y2))
Jinv = np.linalg.inv(Jp)
sgn = 1.0 if np.linalg.norm(fp(1e-3 * Jinv[:, 0]) - fp(0 * x0) - 1e-3 * np.eye(len(x0))[:, 0]) < 1e-3 else -1.0
Tmap = lambda d: d - sgn * Jinv @ fp(d)  # noqa: E731
E = np.array([pn.Eapply(v[None])[0] for v in np.eye(len(x0))]).T
yl, yac = E @ Tmap(np.zeros(len(x0))), E @ (x - x0)
removed = [k, j, ap.nc - c.nl + k, ap.nc - c.nl + j]      # coordinates of the two outaged branches: no claim is made
live = np.setdiff1d(np.arange(ap.nc), removed)
log("pair", k, j, "buses", [(int(c.f[o]) + 1, int(c.t[o]) + 1) for o in (k, j)], "|T(0) - yhat| / iota max",
    float((np.abs(yl - yh) / np.maximum(io, 1e-300))[np.isfinite(io)].max()))
gap = np.abs(yac - yh) <= io + gr
log("Newton inside the proved interval at", int(gap[live].sum()), "of", len(live), "coordinates")

# coordinates to draw: the branch angle difference and the bus magnitude with the largest box
nl = c.nl
isv = np.zeros(len(t), bool)
isv[p.vsl] = True
ang = np.arange(nl)
skip = {k, j}
def reach(row):
    ub = np.r_[t[live], t[live]]
    r = linprog(-E[row], A_ub=np.vstack([E[live], -E[live]]), b_ub=ub, bounds=[(None, None)] * E.shape[1], method="highs")
    return -r.fun


cand_a = [i for i in np.argsort(-(gr / t)[:nl] * t[:nl]) if i not in skip][:6]
cand_v = [i for i in np.flatnonzero(isv)[np.argsort(-gr[isv])]][:6]
i1 = max(cand_a, key=lambda i: reach(i) / t[i])
i2 = max(cand_v, key=lambda i: reach(i) / t[i])
log("coordinates", i1, i2, "reach", reach(i1) / t[i1], reach(i2) / t[i2])
pos = live[(io + gr)[live] > 0]                              # voltages held at a setpoint have radius zero
src, img = [], []
Aub, bub = np.vstack([E[live], -E[live]]), np.r_[t[live], t[live]]
rng = np.random.default_rng(0)
for a in np.linspace(-1, 1, 13):
    for b in np.linspace(-1, 1, 13):
        # a state of the box with these two coordinates, as extreme as possible in a random direction of the others
        obj = rng.normal(size=len(live)) / t[live] @ E[live]
        r = linprog(obj, A_ub=Aub, b_ub=bub, A_eq=E[[i1, i2]], b_eq=[0.999 * a * t[i1], 0.999 * b * t[i2]],
                    bounds=[(None, None)] * E.shape[1], method="highs")
        if r.status != 0:
            continue
        d = r.x / max(1.0, (1 + 1e-9) * float((np.abs(E @ r.x) / t)[live].max()))      # the solver's tolerance: back inside the box
        yy, ti = E @ d, E @ Tmap(d)
        assert np.all((np.abs(yy) <= t * (1 + 1e-12))[live])
        src.append([a, b, yy[i1], yy[i2]])
        img.append([ti[i1], ti[i2], float((np.abs(ti) / t)[live].max()), float((np.abs(ti - yh)[pos] / (io + gr)[pos]).max())])
log("states", len(src))
img = np.array(img)
log("largest |T(y)|/t over every coordinate", img[:, 2].max(), "largest |T(y) - prediction|/radius", img[:, 3].max())
# Picard path of the same map from the base point
path, d = [], np.zeros(len(x0))
for _ in range(6):
    path.append([float((E @ d)[i1]), float((E @ d)[i2])])
    d = Tmap(d)
vslot = {int(s): n for n, s in enumerate(np.arange(*p.vsl.indices(len(t))) if isinstance(p.vsl, slice) else p.vsl)}
out = dict(case=case, lam=1.0, pair=[k, j], branches=[[int(c.f[o]) + 1, int(c.t[o]) + 1] for o in (k, j)],
           excluded_pairs=len(rads), pairs=len(K), radius_max=float(best[0]), radius_median_of_max=float(np.median(rads)),
           bus=[int(b) + 1 for b in p.pq], v_base=p.vm[p.pq].tolist(), v_lin=cen.tolist(), radius=rad.tolist(), v_ac=vac.tolist(),
           vmin=lo.tolist(), vmax=hi.tolist(),
           box=dict(coord=[f"angle difference of branch {int(c.f[i1]) + 1}-{int(c.t[i1]) + 1}", f"voltage at bus {int(p.pq[vslot[int(i2)]]) + 1}"],
                    t=[float(t[i1]), float(t[i2])], center=[float(yh[i1]), float(yh[i2])],
                    radius=[float(gr[i1] + io[i1]), float(gr[i2] + io[i2])], ac=[float(yac[i1]), float(yac[i2])],
                    source=np.array(src).tolist(), image=img.tolist(), path=path,
                    worst_map_ratio=float(img[:, 2].max()), worst_image_ratio=float(img[:, 3].max()), n_coordinates=len(live)))
P = Path(__file__).resolve().parents[2] / "paper3_ac_screening" / "results" / f"example_pair_{case}.json"
P.write_text(json.dumps(out))
log("wrote", P)
