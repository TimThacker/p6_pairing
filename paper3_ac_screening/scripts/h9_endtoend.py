"""End to end (H.9): brute-force AC contingency analysis against screening plus AC solves of what is left.

    uv run python paper3_ac_screening/scripts/h9_endtoend.py case118 [lam=1.0] [n_el=all] [pipes=cheap,cheap+direct,...]
        [zones=tapped]

The contingency set is every non-bridge branch (N-1) and every non-islanding pair of them (N-1-1), or the pairs
of ``n_el`` sampled elements. The criterion is the N-1-calibrated voltage band of :func:`acadjust.ac_vband` at
PQ buses (generator Q limits are not modelled, in either method).

* **Brute force**: a float64 sparse Newton solve of every contingency from the base point (mismatch 1e-8,
  at most 30 iterations, as ``h1_wallclock.py``). A contingency *needs study* when Newton does not converge or a
  PQ voltage leaves the band.
* **A pipeline**: setup (the per-element tables of every tier it uses), then each tier on what the earlier tiers
  left, then Newton on what is still left. A tier *excludes* a contingency only when it proves the AC solution
  exists and every PQ voltage interval lies inside the band. The Newton time of a contingency is its time in the
  brute-force run (the same solve).
* **Safety**: every excluded contingency must be secure in the brute-force run; the count of exclusions that are
  not is reported (it must be 0).

Tiers: ``cheap`` (scalar element scan, global boxes; C.7), ``scan`` (per-element boxes, shaped profile; F.8-F.12),
``direct`` (the direct pair test with the H.5 block operator; F.16). Single outages are excluded by the single
fixed points of any tier's tables.

Everything runs on one thread (``OMP_NUM_THREADS=1`` is set here), and times are CPU seconds of this process, so
the comparison is per core; both methods parallelize over contingencies the same way.

With sampled elements the setup is spread over fewer pairs than in a full study. The output therefore also
projects the full network: ``N`` elements, setup ``N x`` per element, about ``N^2 / 2`` pairs at the measured
per-pair rates and shares.

``zones=tapped`` (H.10) studies breaker-to-breaker sections instead of branches, by one rule that needs no data
beyond the case: a bus with exactly two branches, no generation and not the reference is a tap or tee inside a
section, so its two branches belong to one section (chains merge); every other branch is its own section. A
section's outage removes its branches and isolates its interior buses, whose load is lost (``Polar(elements=)``);
brute force replaces their equations the same way. Voltage criteria are checked at the live PQ buses. The rule
and the valid contingencies (connected after the outage, reference bus not isolated) are :mod:`p6bound.common.zones`.

Writes ``paper3_ac_screening/results/h9_endtoend_<case>_<lam>[_zones].json``
(``out=<path>`` writes elsewhere).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spl  # noqa: E402

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from g6_soundness_lib import connected_without, graph, sample_pairs  # noqa: E402

from p6bound.common.zones import Sections  # noqa: E402
from p6bound.nonlinear.ac import ACCase  # noqa: E402
from p6bound.nonlinear.acadjust import ac_vband  # noqa: E402
from p6bound.nonlinear.acsearch import ACVoltageSearch  # noqa: E402
from p6bound.nonlinear.apriori import APriori  # noqa: E402
from p6bound.nonlinear.polar import Polar  # noqa: E402

case = sys.argv[1]
kw = dict(a.split("=") for a in sys.argv[2:])
lam = float(kw.get("lam", 1.0))
n_el = int(kw["n_el"]) if "n_el" in kw else 10 ** 9
pipes = kw.get("pipes", "cheap,cheap+direct,cheap+scan+direct,direct").split(",")
zones = kw.get("zones", "none")
ROOT = Path(__file__).resolve().parents[2]
OUT = (Path(kw["out"]) if "out" in kw
       else ROOT / "paper3_ac_screening" / "results" / f"h9_endtoend_{case}_{lam}{'_zones' if zones != 'none' else ''}.json")
CPU = time.process_time
T0 = time.time()
CFG = dict(cheap=dict(cap_th=0.3, cap_v=0.1, gain="element", form="vdiff"),
           full=dict(ACVoltageSearch.APRIORI[1], form="vdiff", dense=True))
# ``ap=key:value,...``: options of the screening test (APriori), e.g. ``ap=profile:tight`` or ``ap=whole_max:1e6``
for kv in (kw["ap"].split(",") if "ap" in kw else []):
    k_, v_ = kv.split(":")
    CFG["full"][k_] = {"1": True, "0": False}.get(v_, v_) if k_ != "whole_max" else float(v_)


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def newton(pn, x0, Y, dead_rows=None):
    """Newton from ``x0``; the equations on ``dead_rows`` (isolated buses) are replaced by ``x_i = x0_i``."""
    x, ok = x0.copy(), False
    if dead_rows is not None and len(dead_rows):
        dm = np.zeros(len(x0), bool)
        dm[dead_rows] = True
        Dl, Dd = sp.diags((~dm).astype(float)), sp.diags(dm.astype(float))
    else:
        dm = None
    for _ in range(30):
        F = pn.mismatch(x, Y)
        Jx = pn.jac(x, Y, sparse=True)
        if dm is not None:
            F = np.where(dm, x - x0, F)
            Jx = Dl @ Jx + Dd
        if np.abs(F).max() < 1e-8:
            ok = True
            break
        dx = spl.splu(Jx.tocsc()).solve(F)
        if not np.all(np.isfinite(dx)) or np.abs(dx).max() > 10:
            break
        x = x - dx
    return x, ok


c = ACCase(lam, name=case)
vlo, vhi = ac_vband(case)


if zones == "none":
    p = Polar(c=c, rigorous=True)
    pn = Polar(c=c, rigorous=False)
    el, K, J = sample_pairs(c, np.random.default_rng(0), n_el, 10 ** 9)
    G = graph(c)
    N_all = sum(1 for o in range(c.nl) if connected_without(G, c, [o]))
else:
    sec = Sections(c)                  # the tap rule; valid = connected and the reference bus not isolated
    secs = sec.secs
    p = Polar(c=c, rigorous=True, elements=secs)
    pn = Polar(c=c, rigorous=False)
    valid = sec.singles()
    N_all = len(valid)
    rng = np.random.default_rng(0)
    el = np.sort(rng.choice(valid, min(n_el, len(valid)), replace=False))
    K, J = sec.pairs(el)
    multi = sum(1 for e in el if (p.el_br[e] >= 0).sum() > 1)
    log("sections:", len(secs), "valid", N_all, "with several branches:", multi,
        "with dead buses:", sum(1 for e in el if p.el_dead[e]))
lo, hi = vlo[p.pq], vhi[p.pq]
log(case, "lam", lam, "buses", c.nb, "elements", len(el), "of", N_all, "pairs", len(K))


def dead_of(O):
    return p.outage(O)[1] if zones != "none" else ()


def live_mask(outs):
    m = np.ones((len(outs), len(p.pq)), bool)
    for i, O in enumerate(outs):
        d = dead_of(O)
        if d:
            m[i] = ~np.isin(p.pq, d)
    return m

# ---------------------------------------------------------------- brute force
x0 = pn.xb()


def study(outs):
    t, need = np.zeros(len(outs)), np.zeros(len(outs), bool)
    for i, o in enumerate(outs):
        if zones == "none":
            br, dead = tuple(int(v) for v in o), ()
        else:
            br, dead = p.outage(list(o))
        dr = np.array([r for b in dead for r in (p.row_p[b], p.row_q[b]) if r >= 0], int)
        s = CPU()
        x, ok = newton(pn, x0, c.ybus(br)[0], dr)
        t[i] = CPU() - s
        vm = pn.full(x)[1][p.pq] if ok else None
        live = ~np.isin(p.pq, dead)
        need[i] = (not ok) or bool(np.any(vm[live] < lo[live]) or np.any(vm[live] > hi[live]))
    return t, need


t1, need1 = study([(o,) for o in el])
log(f"brute force N-1: {t1.sum():.1f} s, {need1.sum()} need study")
t2, need2 = study(list(zip(K, J)))
log(f"brute force N-1-1: {t2.sum():.1f} s, {need2.sum()} of {len(K)} need study")
brute = float(t1.sum() + t2.sum())


# ---------------------------------------------------------------- tiers
def inside(cen, rad, live=None):
    """Every (live) PQ voltage interval inside the band."""
    live = np.ones(cen.shape, bool) if live is None else live
    good = np.isfinite(rad) & (cen - rad >= lo) & (cen + rad <= hi)
    return np.all(good | ~live, 1)


def singles_excluded(ap):
    nth = p.nth
    v = p.vm[p.pq][None] + ap.delta[:, nth:]
    r = ap.derr[:, nth:] + ap.rho_light[:, p.vsl]
    light = (ap.light_el if ap.boxes == "element" else ap.light).any(0)
    return light & inside(v, r, live_mask([(int(o),) for o in ap.el]))


def scan_tier(ap, idx):
    """``pair`` (scan) on the pairs ``idx``: the excluded ones."""
    k, j = ap.pos[K[idx]], ap.pos[J[idx]]
    cc = ap.coupling(K[idx], J[idx])
    ok, _, bound = ap.pair(K[idx], J[idx], cc)
    nth = p.nth
    pib = np.hypot(ap.pi[k, j], ap.pi[j, k]) / (1 - cc)
    cen = p.vm[p.pq][None] + ap.delta[k, nth:] + ap.delta[j, nth:]
    rad = (ap.derr[k, nth:] + ap.derr[j, nth:] + np.hypot(ap.zeta[k], ap.zeta[j])[:, p.vsl] * pib[:, None]
           + np.where(ok[:, None], bound, np.inf))
    return idx[ok & inside(cen, rad, live_mask(list(zip(K[idx], J[idx]))))]


def direct_tier(ap, idx):
    ok, bound, _, _, _, YH, IO = ap.pair_direct(K[idx], J[idx], full=True)
    cen = p.vm[p.pq][None] + YH[:, p.vsl]
    rad = IO[:, p.vsl] + np.where(ok[:, None], bound, np.inf)
    return idx[ok & inside(cen, rad, live_mask(list(zip(K[idx], J[idx]))))]


setup_cache = {}


def get_ap(name):
    if name not in setup_cache:
        s = CPU()
        ap = APriori(p, **CFG[name], elements=el)
        if name == "full":
            ap._direct_tables()
        setup_cache[name] = (ap, CPU() - s)
        log(f"setup {name}: {setup_cache[name][1]:.1f} s ({setup_cache[name][1] / len(el) * 1e3:.0f} ms per element)")
    return setup_cache[name]


rows = []
for pipe in pipes:
    tiers = pipe.split("+")
    setup = 0.0
    used = set()
    tt = {}
    left = np.arange(len(K))
    excl_pairs = np.zeros(len(K), bool)
    aps = []
    for tier in tiers:
        apname = "cheap" if tier == "cheap" else "full"
        ap, ts = get_ap(apname)
        if apname not in used:
            setup += ts
            used.add(apname)
        aps.append(ap)
        s = CPU()
        ex = scan_tier(ap, left) if tier in ("cheap", "scan") else direct_tier(ap, left)
        tt[tier] = CPU() - s
        excl_pairs[ex] = True
        left = np.setdiff1d(left, ex)
        log(f"  {pipe}: {tier} on {len(left) + len(ex)} pairs, {tt[tier]:.1f} s, excludes {len(ex)}")
    excl1 = np.any([singles_excluded(a) for a in aps], 0)
    newton_left = float(t1[~excl1].sum() + t2[~excl_pairs].sum())
    total = setup + sum(tt.values()) + newton_left
    miss = int((excl1 & need1).sum() + (excl_pairs & need2).sum())
    # projection to all N_all elements: setup per element, per-pair rates and shares as measured
    npairs_full = N_all * (N_all - 1) / 2
    per_pair_newton = t2.mean()
    per_pair_screen = sum(tt.values()) / len(K)
    proj_brute = npairs_full * per_pair_newton + N_all * t1.mean()
    proj_pipe = (setup / len(el) * N_all + npairs_full * (per_pair_screen + (1 - excl_pairs.mean()) * per_pair_newton)
                 + N_all * (1 - excl1.mean()) * t1.mean())
    r = dict(pipe=pipe, setup=setup, tiers=tt, newton_left=newton_left, total=total, brute=brute,
             speedup=brute / total, excluded_pairs=float(excl_pairs.mean()), excluded_singles=float(excl1.mean()),
             unsafe_exclusions=miss, projected_brute=proj_brute, projected_pipeline=proj_pipe,
             projected_speedup=proj_brute / proj_pipe)
    rows.append(r)
    log(f"{pipe}: total {total:.1f} s vs brute force {brute:.1f} s (x{brute / total:.2f}); excluded "
        f"{100 * excl_pairs.mean():.1f}% of pairs, {100 * excl1.mean():.1f}% of singles; unsafe exclusions {miss}; "
        f"projected full network x{proj_brute / proj_pipe:.2f}")
    OUT.write_text(json.dumps(dict(case=case, lam=lam, zones=zones, buses=int(c.nb), elements=len(el),
                                   elements_all=N_all,
                                   pairs=len(K), brute_n1=float(t1.sum()), brute_n11=float(t2.sum()),
                                   need_n1=int(need1.sum()), need_n11=int(need2.sum()),
                                   newton_per_pair=float(t2.mean()), pipelines=rows), indent=1))
log("wrote", OUT)
