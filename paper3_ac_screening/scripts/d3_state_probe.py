"""Probe (not a proof): how small must state boxes be before the relaxation of D.3 proves k insecure?

Usage: python d3_state_probe.py [k=2] [j=9] [dv=0.01] [dth=5,2,1]

Runs Algorithm D1 on k to get its best control, takes the AC states of (k,) and (k, j) there, and
re-solves the relaxation of {k, (k, j)} (redispatch free) with *assumed* bounds:
  - every non-fixed bus |V| within dv p.u. of the two AC states (dv=0 leaves the band alone);
  - every network bus pair's angle within dth degrees of its AC envelope, through
    |Im(w e^{-j phi0})| <= tan(D) Re(w e^{-j phi0}) and Re(w e^{-j phi0}) >= cos(D) L(c_a, c_b),
    L a plane under sqrt(c_a c_b) valid at the four corners of the magnitude box.
The bounds contain the AC states, but they are not proved, so a positive bound only says that
branching to boxes of this size could close k. Results for k=2: paper3_ac_screening/notes/part_d_ac_adjustment.md, D.3a.
"""
import sys
import time
import warnings

import numpy as np
import scipy.sparse as sp

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)
from p6bound.nonlinear.acadjust import ACAdjust  # noqa: E402

kw = dict(a.split("=", 1) for a in sys.argv[1:])
k, j, dv = int(kw.get("k", 2)), int(kw.get("j", 9)), float(kw.get("dv", 0.01))
dths = [float(x) for x in kw.get("dth", "5,2,1").split(",")]


def ts():
    return time.strftime("%H:%M:%S")


a = ACAdjust("case118", 1.0)
a.CONIC, a.STALL = False, 10**9
c = a.c
scen = [(k,)] + [(k, int(x)) for x in a.partners(k)]
Ys = {s: a.net.Y_of(s) for s in scen}
st, u, xs, _, hist = a.slp(k, scen, Ys, np.zeros(a.G), max_iter=40)
print(f"[{ts()}] SLP {st}, worst {hist[-1]:+.4f}")
Vs = [c.V_of(xs[s]) for s in [(k,), (k, j)]]
for s, V in zip([(k,), (k, j)], Vs):
    B = [o for o in range(c.nl) if o not in s]
    d = np.degrees(np.abs(np.angle(V[c.f[B]] * np.conj(V[c.t[B]]))))
    print(f"AC state {s}: max branch angle {d.max():.2f} deg, {int((d > 5).sum())} branches above 5 deg")
vmin, vmax = np.abs(Vs).min(0), np.abs(Vs).max(0)
fixed = set(np.r_[c.pv, c.ref].tolist())
nbase = len({(min(int(c.f[o]), int(c.t[o])), max(int(c.f[o]), int(c.t[o]))) for o in range(c.nl)})
orig_cb, orig_build = a._cbounds, a._relax_build


def cbounds():
    lo, hi = orig_cb()
    if dv > 0:
        nlo, nhi = np.maximum(lo, (vmin - dv) ** 2), np.minimum(hi, (vmax + dv) ** 2)
        for i in range(c.nb):
            if i not in fixed and nlo[i] <= nhi[i]:
                lo[i], hi[i] = nlo[i], nhi[i]
    return lo, hi


def env(pa, pb):
    ph = [np.angle(V[pa] * np.conj(V[pb])) for V in Vs]
    return 0.5 * (min(ph) + max(ph)), 0.5 * (max(ph) - min(ph))


TH = None


def build(scen, cuts):
    A, b, lb, ub, lay = orig_build(scen, cuts)
    if TH is None:
        return A, b, lb, ub, lay
    clo, chi = a._cbounds()
    R, C, V, Bv, r = [], [], [], [], 0
    for s in scen:
        L = lay[s]
        for q in range(nbase):                      # the network pairs come first in a.pairs
            pa, pb = a.pairs[L["pids"][q]]
            cw, sw, ca, cb = L["ipc"] + q, L["ips"] + q, L["ic"] + pa, L["ic"] + pb
            ph0, hw = env(pa, pb)
            tn, cs, c0, s0 = np.tan(TH + hw), np.cos(TH + hw), np.cos(ph0), np.sin(ph0)
            for sg in (1, -1):                      # sg Im(w e^{-j ph0}) <= tan Re(w e^{-j ph0})
                R += [r] * 3
                C += [sw, cw, a.G]
                V += [sg * c0 - tn * s0, -sg * s0 - tn * c0, -1.0]
                Bv.append(0.0)
                r += 1
            la, ua, lb_, ub_ = clo[pa], chi[pa], clo[pb], chi[pb]
            verts = [(la, lb_), (ua, lb_), (la, ub_), (ua, ub_)]
            f = [np.sqrt(x * y) for x, y in verts]
            for tri in ((0, 1, 2), (1, 2, 3), (0, 1, 3), (0, 2, 3)):
                M = np.array([[verts[i][0], verts[i][1], 1.0] for i in tri])
                g = np.linalg.solve(M, [f[i] for i in tri])
                if all(g[0] * x + g[1] * y + g[2] <= fv + 1e-12 for (x, y), fv in zip(verts, f)):
                    R += [r] * 5
                    C += [cw, sw, ca, cb, a.G]
                    V += [-c0, -s0, cs * g[0], cs * g[1], -1.0]
                    Bv.append(-cs * g[2])
                    r += 1
    E = sp.csr_matrix((V, (R, C)), shape=(r, A.shape[1]))
    return sp.vstack([A, E]).tocsr(), np.r_[b, Bv], lb, ub, lay


a._cbounds, a._relax_build = cbounds, build
for th in dths:
    TH = np.radians(th)
    t1 = time.time()
    pr, bd, t, _, _ = a.relax(k, [j], rounds=40)
    print(f"[{ts()}] |V| +-{dv} p.u., angles +-{th} deg of AC: LP t {t:+.3e}, bound {bd:+.3e}, "
          f"proved {pr} ({time.time() - t1:.0f}s)")
