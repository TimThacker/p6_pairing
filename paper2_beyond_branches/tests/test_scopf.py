"""Part E in DC: the exact corrective SC-OPF (notes/linear/part_e_corrective_scopf_dc.md, E.6)."""
import numpy as np
import pytest

from p6bound.linear.scopf import CorrectiveSCOPF, check_against_part_b
from p6bound.linear.search import setup

pytest.importorskip("pandapower")


def _full_lp(sc, k):
    """The Part E LP with every row and every second stage written out."""
    c = sc.c
    fk, Hg, HL, Js, Dk = sc._post_k(k)
    rows = [("II", m, s) for m in range(c["nl"]) if m != k for s in (1, -1)]
    rows += [(t, m, jj, s) for t in ("III", "IV") for jj in range(len(Js))
             for m in range(c["nl"]) if m != k for s in (1, -1)]
    return sc._lp(k, rows, list(range(len(Js))), fk, Hg, HL, Js, Dk)


def test_e_t1_reduces_to_part_b():
    c = setup("case118")
    out = check_against_part_b("case118", 0.8, ks=c["E"][::4])
    assert all(r["part_b"] == r["part_e"] for r in out)
    assert all(abs(r["rd_b"] - r["rd_e"]) <= 1e-6 for r in out)
    assert {r["part_e"] for r in out} >= {"secure_no_action", "secure_redispatch", "insecure"}


@pytest.mark.parametrize("name,lam,kappa,step", [("case39", 1.0, 1.2, 1), ("case39", 1.1, 1.3, 1),
                                                ("case57", 1.0, 1.2, 8)])
def test_e_t2_generation_equals_full_lp(name, lam, kappa, step):
    sc = CorrectiveSCOPF(name, lam=lam, kappa=kappa)
    # the full LP is dense, so IEEE 57 samples every 8th first contingency here
    # (all 79 were checked on 2026-11-23, paper2_beyond_branches/notes/part_e_corrective_scopf_dc.md E.7)
    for r in sc.run(sc.c["E"][::step]):
        assert r.max_residual <= 1e-9
        full = _full_lp(sc, r.k)
        if full is None:
            assert r.status == "insecure"
        else:
            assert r.status != "insecure"
            assert abs(full[2] - (r.cost or 0.0)) <= 1e-7 * max(1.0, abs(full[2]))


def test_e_t3_relaxes_part_b_and_monotone_in_kappa():
    c = setup("case39")
    base = {r.k: r for r in CorrectiveSCOPF(c=c, kappa=1.0, second_stage=False, shed=False).run()}
    prev = base
    for kappa in (1.1, 1.2):
        cur = {r.k: r for r in CorrectiveSCOPF(c=c, kappa=kappa).run()}
        for k, r in prev.items():
            if r.status != "insecure":
                assert cur[k].status != "insecure"
                assert cur[k].cost <= r.cost + 1e-7
        prev = cur


def test_base_dispatch_outside_limits_is_restored():
    sc = CorrectiveSCOPF("case39", lam=1.1, kappa=1.3)
    assert not sc.base_ok
    for r in sc.run():
        if r.u is not None:
            p = sc.pg + r.u
            assert np.all(p <= sc.pmax + 1e-9) and np.all(p >= sc.pmin - 1e-9)


def test_first_set_matches_rank_one_path_and_direct_resolve():
    """Multi-element first stages (Aim 2): the refactored post-outage state is exact."""
    from p6bound.linear.dc import solve_flows

    c = setup("case39")
    sc = CorrectiveSCOPF(c=c, lam=1.0, kappa=1.2)
    for k in c["E"][:10]:
        a, b = sc.first(int(k)), sc.first_set([int(k)], label=int(k))
        assert a.status == b.status and abs((a.cost or 0) - (b.cost or 0)) <= 1e-7
    # two branches out: post-outage flows equal a direct DC re-solve
    E = list(c["E"])
    K = None
    for i in range(len(E)):
        for j in range(i + 1, len(E)):
            if sc._post_set([E[i], E[j]]) is not None and sc._last_island_buses == 0:
                K = [E[i], E[j]]
                break
        if K:
            break
    fK = sc._post_set(K)[0]
    assert np.allclose(fK, solve_flows(c, out=K), atol=1e-9)
    # a generator lost: the slack picks up its output
    g = 0
    P = c["A"].T @ c["f"]
    P[int(c["gbus"][g])] -= c["pg"][g]
    assert np.allclose(sc._post_set([], [g])[0], solve_flows(c, P=P), atol=1e-9)
    r = sc.first_set([], [g], label="gen0")
    assert r.status in {"secure_no_action", "secure_redispatch", "secure_with_load_loss", "insecure"}
    if r.u is not None:
        assert abs(r.u[g]) <= 1e-12                      # the lost unit is not redispatched


def test_islanded_injection_is_consequential_loss():
    """A first stage that islands a bus with load: the load is lost, the rest is solved."""

    c = setup("case39")
    sc = CorrectiveSCOPF(c=c, lam=1.0, kappa=1.2)
    bridge = [i for i in range(c["nl"]) if c["bridge"][i]]
    assert bridge, "case39 has radial branches"
    post = sc._post_set([bridge[0]])
    assert post is not None and sc._last_island_buses >= 1 and sc._last_island_mw > 0
    r = sc.first_set([bridge[0]], label="radial", sequence=False)
    assert r.islanded_mw == pytest.approx(sc._last_island_mw)


def test_distributed_pickup():
    """Distributed slack: equals the single slack when nothing is lost; balances a lost unit."""
    from p6bound.linear.dc import solve_flows

    c = setup("case39")
    s1 = CorrectiveSCOPF(c=c, kappa=1.2)
    s2 = CorrectiveSCOPF(c=c, kappa=1.2, pickup="distributed")
    k = int(c["E"][4])
    assert np.allclose(s1._post_set([k])[0], s2._post_set([k])[0], atol=1e-12)
    g = 2
    fK = s2._post_set([], [g])[0]
    P = c["A"].T @ c["f"]
    P[int(c["gbus"][g])] -= c["pg"][g]
    a = c["pmax"].copy()
    a[g] = 0.0
    a /= a.sum()
    np.add.at(P, c["gbus"].astype(int), a * c["pg"][g])
    assert np.allclose(fK, solve_flows(c, P=P), atol=1e-9)
    # all-P1 ratings: distributed pickup does not inflate ratings the way a single slack does
    r1 = CorrectiveSCOPF(c=c, ratings="all_p1").RN / c["R"]
    r2 = CorrectiveSCOPF(c=c, ratings="all_p1", pickup="distributed").RN / c["R"]
    assert r2.max() <= r1.max() + 1e-12
