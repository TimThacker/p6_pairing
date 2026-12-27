"""H.14: node-breaker P1 / P6 events (p6bound.common.breakers) and their use in the bounding-set search."""
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")
from p6bound.common.breakers import Layout, solve  # noqa: E402
from p6bound.common.zones import Sections  # noqa: E402
from p6bound.nonlinear.ac import ACCase  # noqa: E402
from p6bound.nonlinear.acsearch import ACVoltageSearch, brute_force_voltage  # noqa: E402
from p6bound.nonlinear.polar import Polar  # noqa: E402


@pytest.fixture(scope="module")
def l39():
    c = ACCase(1.0, name="case39")
    L = Layout(c)
    evs, el = L.singles()
    K, J, E = L.pairs(el)
    return c, L, evs, el, K, J, E


def test_zones_partition_branches_and_singles_are_branch_events(l39):
    c, L, evs, el, *_ = l39
    br = sorted(b for z in L.zone_branches for b in z)
    assert br == list(range(c.nl))                      # every branch in exactly one zone
    assert any(len(e) > 1 for e in L.elements)          # some P1 events remove several branches
    sec = Sections(c, L.elements)
    for z, ev in enumerate(evs):
        assert ev.kind == "branch" and ev.additive
        assert ev.lost == tuple(sec.outage([z])[0]) and ev.dead == tuple(sec.outage([z])[1])
        assert ev.valid == sec.valid([z])


def test_additive_pairs_are_the_zone_outage_and_solve_matches_polar(l39):
    c, L, evs, el, K, J, E = l39
    p = Polar(c=c, rigorous=False, elements=L.elements)
    n = 0
    for i, ev in enumerate(E):
        if not ev.additive:
            continue
        br, dead = p.outage([int(K[i]), int(J[i])])
        assert ev.lost == tuple(br) and ev.dead == tuple(dead)
        if n < 25:
            ok, vm, ex, fl = solve(c, ev)
            x, ok2, _ = p.newton_outage([int(K[i]), int(J[i])], tol=1e-11)
            assert ok == ok2 and not ex
            if ok:
                assert np.abs(vm - p.full(x)[1]).max() < 1e-9
                assert np.all(fl[list(ev.lost)] == 0)
            n += 1
    assert any(not e.additive for e in E)               # IEEE 39 has pairs that are not the union of two singles


def test_bus_split_events_solve():
    c = ACCase(1.0, name="case118")
    L = Layout(c)
    _, el = L.singles()
    K, J, E = L.pairs(el)
    sp_ = [e for e in E if e.splits]
    assert sp_
    for ev in sp_[:5]:
        ok, vm, ex, fl = solve(c, ev)
        assert ok and len(ex) == sum(len(P) for P in ev.splits.values())
        b, v = ex[0]
        assert abs(v - vm[b]) > 1e-6                    # the two parts of the split bus are separate buses
        assert np.all(fl[list(ev.lost)] == 0)


def test_search_on_breaker_events_matches_brute_force(l39):
    c, L, evs, el, K, J, E = l39
    custom = {i: (lambda e: lambda: (lambda r: (r[0], r[1], r[3]))(solve(c, e)))(e)
              for i, e in enumerate(E) if not e.additive}
    S = ACVoltageSearch(1.0, name="case39", K=K, J=J, elements=L.elements, pipeline="direct", custom=custom)
    res = S.run(tie_tol=1e-8)
    assert S.evaluated[sorted(custom)].all()            # never excluded
    Vm = np.full((len(K), c.nb), np.nan)
    for i, e in enumerate(E):
        if e.additive:
            x, ok, _ = S.p.newton_outage([int(K[i]), int(J[i])], tol=1e-11)
            if ok:
                Vm[i] = S.p.full(x)[1]
        else:
            ok, vm, _, _ = solve(c, e)
            if ok:
                Vm[i] = vm
    bf, _, border = brute_force_voltage(Vm, K, J, S.pq, S.vlo, S.vhi, tol=1e-8)
    viol = {k for k, r in res.items() if r.status == "violated"} - border
    assert viol == set(bf) - border
    for k in viol:
        assert bf[k][1] in res[k].ties
    pr = S.capped & ~np.isnan(Vm).any(1)                # keys bound Newton
    vq = Vm[pr][:, S.pq]
    assert np.all(vq <= S.key_hi[pr, :len(S.pq)] + 1e-12) and np.all(vq >= S.key_lo[pr] - 1e-12)
