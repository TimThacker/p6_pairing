"""Part F: AC-exact voltage search (paper3_ac_screening/notes/part_f_ac_exact_search.md).

F-T0: every key (weak, capped) bounds the stored brute-force AC voltage from above.
F-T1 (subset): on a subset of IEEE 118 pairs the search's violated criteria, argbest and
minimum bounding set agree with brute force. The full F-T1 is
``paper3_ac_screening/scripts/f1_acsearch.py`` (about 15 minutes per load level).
"""
from pathlib import Path

import numpy as np
import pytest

from p6bound.linear.hitting import min_hitting_set
from p6bound.nonlinear.acsearch import ACVoltageSearch, brute_force_voltage

DATA = Path(__file__).resolve().parents[2] / "paper1_linear_bounding_sets" / "results"


@pytest.fixture(scope="module", params=["direct", "partf"])
def sub(request):
    """Both pipelines: the direct one (H.12, keys from the direct test, Newton + post-solve proof) and Part F's."""
    d = np.load(DATA / "ac_loads_1.0.npz")
    K, J, Vm = d["K"].astype(int), d["J"].astype(int), d["Vm"].astype(float)
    # all pairs among 40 elements: a closed subset, so the weak heap's pairs are all present
    el = np.unique(np.r_[K, J])[::4][:40]
    sel = np.flatnonzero(np.isin(K, el) & np.isin(J, el))
    return ACVoltageSearch(1.0, K=K[sel], J=J[sel], pipeline=request.param), Vm[sel]


def test_keys_bound_brute_force_ac(sub):
    S, Vm = sub
    has = ~np.isnan(Vm).any(1)
    for mask in (S.capped, S.weak):
        idx = np.flatnonzero(mask & has)
        for i in range(len(S.pq)):
            for s in (1, -1):
                if mask is S.capped:
                    key = S.keys_capped(i, s, idx)
                else:
                    el, W = S.scores(i, s)
                    Wf = np.full(S.p.c.nl, np.nan)
                    Wf[el] = W
                    key = s * S.v0[i] + Wf[S.K[idx]] + Wf[S.J[idx]]
                assert np.all(np.isfinite(key))
                assert np.all(key >= s * Vm[idx, S.pq[i]] - 1e-7)


def test_search_matches_brute_force_on_subset(sub):
    S, Vm = sub
    lo, hi = S.vlo.copy(), S.vhi.copy()
    # tighten the band so that some criteria are violated on the subset
    v = Vm[~np.isnan(Vm).any(1)]
    S.vlo = np.maximum(lo, np.quantile(v, 0.02, axis=0))
    S.vhi = np.minimum(hi, np.quantile(v, 0.98, axis=0))
    res = S.run(tie_tol=1e-6)                      # the reference is float32: compare at its resolution
    bf, _, border = brute_force_voltage(Vm, S.K, S.J, S.pq, S.vlo, S.vhi)
    assert len(border) < 0.2 * len(res)
    viol = {k for k, r in res.items() if r.status == "violated"} - border
    bf = {k: v for k, v in bf.items() if k not in border}
    assert len(bf) > 5
    assert viol == set(bf)
    assert not any(r.status == "undecided" for k, r in res.items() if k not in border)
    for k in viol:
        assert bf[k][1] in res[k].ties
    assert min_hitting_set([res[k].ties for k in sorted(viol)]) == min_hitting_set([bf[k][2] for k in sorted(viol)])
    assert S.counts()["evaluated"] <= len(S.K)


def test_cim_zones_exact_and_sound():
    """N2.3: the CIM with zone elements. ``A - U S V^T`` equals the post-outage Jacobian (isolated buses' equations
    replaced by ``x_i = x_b,i``) within the stated bound, and the tiered enclosure contains the Newton solution, for
    pairs whose dead set is the union of the elements' (low-rank tiers) and for a pair that isolates a bus neither
    element isolates alone (Newton tier)."""
    from p6bound.nonlinear.ac import ACCase
    from p6bound.nonlinear.cim import CIM
    from p6bound.nonlinear.polar import Polar
    c = ACCase(1.0, name="case118")
    f, t = np.asarray(c.f), np.asarray(c.t)
    deg = np.bincount(np.r_[f, t], minlength=c.nb)
    pv = set(np.asarray(c.pv).tolist())
    taps = [i for i in range(c.nb) if deg[i] == 2 and i != c.ref and i not in pv]
    zones = [tuple(np.flatnonzero((f == i) | (t == i)).tolist()) for i in taps[:3]]
    a, b = np.flatnonzero((f == taps[3]) | (t == taps[3]))          # the pair (a, b) isolates taps[3]
    radial_pv = [i for i in pv if deg[i] == 1]
    extra = [(int(np.flatnonzero((f == radial_pv[0]) | (t == radial_pv[0]))[0]),)] if radial_pv else []
    els = zones + [(int(a),), (int(b),)] + extra + [(5,), (40,), (100,)]
    ia, ib = len(zones), len(zones) + 1                              # the two halves of taps[3]
    s0 = len(els) - 3                                                # the three single branches
    cm = CIM(c=c, rigorous=True, elements=els)
    xb = cm.xb()
    for e in range(len(els)):
        Y, dY, dv = cm.model((e,))
        lr = (cm.U[e] * cm.sig[e]) @ cm.Vt[e].T
        idx = cm.tv[e][cm.tv[e] >= 0]
        rep = np.zeros_like(lr)
        rep[np.ix_(idx, idx)] = cm.rep[e][:len(idx), :len(idx)]
        diff = np.abs(cm.A - cm.jacobian(xb, Y, dv) - lr)
        assert np.all(diff <= rep + 1e-15)
    pairs = [(0, s0), (1, s0 + 1), (2, s0 + 2), (0, 1), (ia, ib)] + ([(ib + 1, s0)] if extra else [])
    K, J = np.array(pairs).T
    assert not cm.additive(ia, ib) and all(cm.additive(int(k), int(j)) for k, j in pairs[:4])
    ok, tier, X, rho, _ = cm.enclose_tiers(K, J)
    assert ok.all() and tier[4] == 3
    p = Polar(c=c, rigorous=False, elements=els)
    for i in range(len(K)):
        x, conv, dead = p.newton_outage([K[i], J[i]], tol=1e-11)
        assert conv
        vm = p.full(x)[1][cm.nsb]
        assert np.all(np.abs(vm - cm.vm(X[i])[cm.nsb]) <= rho[i, :cm.nv])
        assert np.all(np.abs(vm[np.isin(cm.nsb, dead)] - np.abs(c.V0[cm.nsb][np.isin(cm.nsb, dead)])) < 1e-12)


def test_search_matches_brute_force_on_sections():
    """N2.3: the bounding-set search over breaker-to-breaker sections (tap rule) agrees with Newton on every
    section pair of a subset (isolated buses held at base, their load lost), criterion by criterion, and every
    brute-force worst pair is among the search's ties. (The full-network runs, ``f1_acsearch.py zones=tapped``, also
    give the same minimum bounding set; on this tightened band many pairs lie within an enclosure radius.)"""
    from p6bound.common.zones import Sections
    from p6bound.nonlinear.ac import ACCase
    sec = Sections(ACCase(1.0, name="case118"))
    el = sec.singles()
    multi = [e for e in el if len(sec.secs[e]) > 1]
    sub = np.unique(np.r_[multi[:12], el[::9]])
    K, J = sec.pairs(sub)
    S = ACVoltageSearch(1.0, K=K, J=J, elements=sec.secs)                  # the direct pipeline
    assert S.pipeline == "direct" and S.dead            # some pairs isolate buses
    Vm = np.full((len(K), S.p.c.nb), np.nan)
    for i, (k, j) in enumerate(zip(K, J)):
        x, ok, _ = S.p.newton_outage([int(k), int(j)], tol=1e-11)
        if ok:
            Vm[i] = S.p.full(x)[1]
    v = Vm[~np.isnan(Vm).any(1)]
    S.vlo = np.maximum(S.vlo, np.quantile(v, 0.02, axis=0))
    S.vhi = np.minimum(S.vhi, np.quantile(v, 0.98, axis=0))
    res = S.run(tie_tol=1e-8)
    bf, _, border = brute_force_voltage(Vm, K, J, S.pq, S.vlo, S.vhi, tol=1e-8)
    bf = {k: v for k, v in bf.items() if k not in border}
    viol = {k for k, r in res.items() if r.status == "violated"} - border
    assert len(bf) > 5 and viol == set(bf)
    for key in viol:                                      # every brute-force worst pair is a tie of the search
        assert set(bf[key][2]) <= set(res[key].ties)
    # wider tie sets (enclosure radii above the reference's tolerance) can only make the bounding set smaller
    assert min_hitting_set([res[k].ties for k in sorted(viol)]) <= min_hitting_set([bf[k][2] for k in sorted(viol)])


def test_thermal_keys_bound_newton_and_search_matches():
    """H.13: for every pair the direct test proves, the flow key bounds ``max(|S_from|, |S_to|)`` of the Newton
    solution on every branch (sections, isolated buses held at base); the thermal search over a subset agrees with
    brute force (violated branches, brute-force worst pairs among the ties)."""
    from p6bound.common.zones import Sections
    from p6bound.nonlinear.ac import ACCase
    sec = Sections(ACCase(1.0, name="case118"))
    el = sec.singles()
    multi = [e for e in el if len(sec.secs[e]) > 1]
    K, J = sec.pairs(np.unique(np.r_[multi[:10], el[::10]]))
    S = ACVoltageSearch(1.0, K=K, J=J, elements=sec.secs, thermal=True)
    nq = len(S.pq)
    Fl = np.full((len(K), S.case.nl), np.nan)
    for i, (br, (k, j)) in enumerate(zip(S._out_branches(K, J), zip(K, J))):
        x, ok, _ = S.p.newton_outage([int(k), int(j)], tol=1e-11)
        if ok:
            Fl[i] = S.flows(x, br)
    pr = S.capped & ~np.isnan(Fl).any(1)
    assert pr.sum() > 0.8 * len(K)
    assert np.all(S.key_hi[pr, nq:] >= Fl[pr])
    gap = S.key_hi[pr, nq:] - Fl[pr]
    assert np.median(gap) < 0.05 * np.median(S.ratings)              # the keys are not vacuous
    res = S.run(tie_tol=1e-8)
    bf, _, border = brute_force_voltage(Fl, K, J, np.arange(S.case.nl), np.full(S.case.nl, -np.inf), S.ratings,
                                        tol=1e-8)
    viol = {k[1] for k, r in res.items() if r.kind == "flow" and r.status == "violated"}
    assert viol == {m for (m, sg) in bf if (m, sg) not in border} and len(viol) > 3
    for (m, sg), v in bf.items():
        assert set(v[2]) <= set(res[("flow", m)].ties)
