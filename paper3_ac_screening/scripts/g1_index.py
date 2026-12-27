"""Part G, step 1: outage-indexed nonlinearity indices (paper3_ac_screening/notes/part_g_nonlinearity_index.md, G.2).

    uv run python paper3_ac_screening/scripts/g1_index.py case118 [lam] [n_single=300] [seed=0] [op=vset-|qload+|redisp]

Per non-islanding single outage ``o`` (all of them when there are at most ``n_single``):

* G-e, empirical gaps against float64 AC Newton from the base point:
  - ``e_ang_L``: max over live branches of |dtheta_b^AC - dtheta_b^L| / max |dtheta_b^AC| (polar linear model at
    the AC base, i.e. pure nonlinearity);
  - ``e_ang_DC``: the same for the cold-start DC model at the AC injections (model error + nonlinearity);
  - ``e_v_L``: max |dv^AC - dv^L| / max |dv^AC| over PQ buses (DC predicts no voltage change);
  - ``e_flow_DC``: max |dP^AC_b - dP^DC_b| / max |dP^AC_b| over live branches (MW, from-end);
  - ``dv_ac``: max |dv^AC| (p.u.), the voltage change DC ignores.
* G-s, ``s_o``: the C3 single-outage contraction factor (spectral radius of the Lipschitz matrix), and ``c3_ok``.
* G-rho: ``rho_rel`` = max_m rho_m / max |dv^L| (guaranteed remainder relative to the linear voltage change).

N-1 screening counts (summed over the studied outages), against AC:
* voltage band [0.94, 1.06] at PQ buses, outage-induced violations (buses inside the band at the base): count,
  and those missed / falsely flagged by the polar linear model (DC, which keeps the base voltages, misses all);
* thermal (rate_a > 0, MVA at either end): overloads, and those missed / falsely flagged by DC (|P| vs rate).

Writes ``paper3_ac_screening/results/g1_<case>_<lam>[_<op>].json`` (per-outage arrays and quantiles).
"""
import json
import sys
import time
import warnings

import networkx as nx
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

warnings.filterwarnings("ignore")
from p6bound.nonlinear.ac import ACCase  # noqa: E402
from p6bound.nonlinear.polar import Polar  # noqa: E402

case = sys.argv[1]
lam = float(sys.argv[2]) if len(sys.argv) > 2 and "=" not in sys.argv[2] else 1.0
kw = dict(a.split("=") for a in sys.argv[2:] if "=" in a)
n_single = int(kw.get("n_single", 300))
op = kw.get("op")
rng = np.random.default_rng(int(kw.get("seed", 0)))
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


c = ACCase(lam, name=case, op=op)
p = Polar(c=c)
nl, nb, ref = c.nl, c.nb, c.ref
f, t = c.f, c.t

# ---------------------------------------------------------------- non-islanding single outages
G = nx.MultiGraph()
G.add_nodes_from(range(nb))
for o in range(nl):
    G.add_edge(int(f[o]), int(t[o]), key=o)
mult = {}
for o in range(nl):
    e = (min(f[o], t[o]), max(f[o], t[o]))
    mult[e] = mult.get(e, 0) + 1
br = {(min(a, b), max(a, b)) for a, b in nx.bridges(nx.Graph(G))}
bridge = np.array([(min(f[o], t[o]), max(f[o], t[o])) in br and mult[(min(f[o], t[o]), max(f[o], t[o]))] == 1
                   for o in range(nl)])
live_br = c.branch[:, 10].real > 0
good = np.flatnonzero(~bridge & live_br & np.isfinite(p.DL).all((1, 2)))
K = good if len(good) <= n_single else np.sort(rng.choice(good, n_single, replace=False))
log(f"{case} lam={lam} op={op}: buses {nb}, branches {nl}, non-islanding {len(good)}, studied {len(K)}")

# ---------------------------------------------------------------- DC model (cold start, AC injections)
xbr = c.branch[:, 3].real
tap = c.branch[:, 8].real
tap = np.where(tap == 0, 1.0, tap)
bser = 1.0 / (xbr * tap)
nsb = p.nsb


def dc_theta(out=None):
    w = bser * live_br
    if out is not None:
        w = w.copy()
        w[out] = 0.0
    A = sp.csr_matrix((np.r_[np.ones(nl), -np.ones(nl)], (np.r_[np.arange(nl), np.arange(nl)], np.r_[f, t])),
                      shape=(nl, nb))
    B = (A.T @ sp.diags(w) @ A).tocsr()                  # sum_b w_b (e_f - e_t)(e_f - e_t)^T
    th = np.zeros(nb)
    th[nsb] = spl.spsolve(B[nsb][:, nsb].tocsc(), c.Pspec[nsb])
    return th


th_dc0 = dc_theta()
th0, vm0 = p.full(p.xb())
V0 = vm0 * np.exp(1j * th0)
_, Yf0, _ = c.ybus(())
rate = c.branch[:, 5].real
VLO, VHI = 0.94, 1.06
scr = dict(v_ac=0, v_lin_missed=0, v_lin_false=0, th_ac=0, th_dc_missed=0, th_dc_false=0)
vbase_viol = (vm0[p.pq] < VLO) | (vm0[p.pq] > VHI)
Pf0 = (V0[f] * np.conj(Yf0 @ V0)).real * c.base
Fdc0 = bser * (th_dc0[f] - th_dc0[t]) * c.base

# ---------------------------------------------------------------- C3 singles (linear prediction, contraction)
t1 = time.time()
ok3, dL, yL, rho, spec = p.enclose(K)
log(f"C3 singles: certified {ok3.sum()}/{len(K)} ({time.time() - t1:.0f}s)")

rec = {k: np.full(len(K), np.nan) for k in ("e_ang_L", "e_ang_DC", "e_v_L", "e_flow_DC", "dv_ac", "dth_ac", "rho_rel")}
conv = np.zeros(len(K), bool)
for i, o in enumerate(K):
    Y, Yf, _ = c.ybus((int(o),))
    x, last, ok = p.newton_step(p.xb(), Y, tol=1e-11)
    conv[i] = ok
    if not ok:
        continue
    th, vm = p.full(x)
    thL, vmL = p.full(p.xb() + dL[i])
    thD = dc_theta(int(o))
    live = np.ones(nl, bool)
    live[o] = False
    live &= live_br
    dthA = (th[f] - th[t] - (th0[f] - th0[t]))[live]
    dthL = (thL[f] - thL[t] - (th0[f] - th0[t]))[live]
    dthD = (thD[f] - thD[t] - (th_dc0[f] - th_dc0[t]))[live]
    dvA, dvL = (vm - vm0)[p.pq], (vmL - vm0)[p.pq]
    V = vm * np.exp(1j * th)
    dPA = ((V[f] * np.conj(Yf @ V)).real * c.base - Pf0)[live]
    dPD = (bser * (thD[f] - thD[t]) * c.base - Fdc0)[live]
    sa = np.abs(dthA).max()
    rec["dth_ac"][i] = sa
    rec["e_ang_L"][i] = np.abs(dthA - dthL).max() / sa
    rec["e_ang_DC"][i] = np.abs(dthA - dthD).max() / sa
    rec["e_v_L"][i] = np.abs(dvA - dvL).max() / max(np.abs(dvA).max(), 1e-12)
    rec["dv_ac"][i] = np.abs(dvA).max()
    rec["e_flow_DC"][i] = np.abs(dPA - dPD).max() / max(np.abs(dPA).max(), 1e-9)
    va, vl = vm[p.pq], vmL[p.pq]
    av = ((va < VLO) | (va > VHI)) & ~vbase_viol          # outage-induced violations only
    lv = ((vl < VLO) | (vl > VHI)) & ~vbase_viol
    scr["v_ac"] += int(av.sum())
    scr["v_lin_missed"] += int((av & ~lv).sum())
    scr["v_lin_false"] += int((lv & ~av).sum())
    _, _, Yt = c.ybus((int(o),))
    S = np.maximum(np.abs(V[f] * np.conj(Yf @ V)), np.abs(V[t] * np.conj(Yt @ V))) * c.base
    rl = live & (rate > 0)
    tha = rl & (S > rate)
    thd = rl & (np.abs(bser * (thD[f] - thD[t]) * c.base) > rate)
    scr["th_ac"] += int(tha.sum())
    scr["th_dc_missed"] += int((tha & ~thd).sum())
    scr["th_dc_false"] += int((thd & ~tha).sum())
    if ok3[i]:
        rec["rho_rel"][i] = rho[i][p.vsl].max() / max(np.abs(yL[i][p.vsl]).max(), 1e-12)
log(f"AC Newton: converged {conv.sum()}/{len(K)}")


def q(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {}
    return dict(n=int(len(v)), p50=float(np.median(v)), p90=float(np.quantile(v, 0.9)), max=float(v.max()))


spec = np.asarray(spec, float)
summary = {k: q(v) for k, v in rec.items()}
summary["s_o"] = q(spec)
summary["share_s_below_0.1"] = float(np.mean(spec < 0.1))
summary["share_s_below_0.25"] = float(np.mean(spec < 0.25))
summary["c3_single_share"] = float(ok3.mean())
out = dict(case=case, lam=lam, op=op, screen=scr, nb=nb, nl=nl, n_good=len(good), n_studied=len(K),
           ac_conv=int(conv.sum()),
           summary=summary, K=K.tolist(), s_o=spec.tolist(), c3_ok=ok3.tolist(),
           **{k: v.tolist() for k, v in rec.items()}, seconds=round(time.time() - T0, 1))
for k, v in summary.items():
    log(k, v)
log("screen", scr)
path = f"paper3_ac_screening/results/g1_{case}_{lam}" + (f"_{op}" if op else "") + ".json"
json.dump(out, open(path, "w"), indent=1, default=float)
log("wrote", path)
