"""Extension Parts C-H in AC (notes/nonlinear/): AC enclosures and screening tests, reactive limits, AC adjustment,
guaranteed-sensitivity redispatch, sections and the H.9 speed-ups."""
import json
from pathlib import Path

import numpy as np
import pytest

from p6bound.linear.search import setup

DATA = Path(__file__).resolve().parents[2] / "paper1_linear_bounding_sets" / "results"


def test_cim_pair_formula_coupling_and_enclosure():
    from p6bound.nonlinear.cim import CIM
    cm = CIM(1.0)
    xb = cm.xb()
    K, J = np.array([0, 5, 40, 100]), np.array([10, 60, 90, 120])
    delta, M = cm.pair_delta(K, J)
    for n in range(len(K)):
        Y2 = cm.c.ybus((K[n], J[n]))[0].toarray()
        direct = np.linalg.solve(cm.jacobian(Y=Y2), -cm.F(xb, Y2))
        assert np.allclose(direct, delta[n], atol=1e-10)
    assert np.all(cm.coupling(K, J) < 1)
    ok, x, rho, _ = cm.enclose_chord(K, J, steps=40)
    nv = cm.nv
    for n in np.flatnonzero(ok):
        sol, conv = cm.newton(x[n].copy(), cm.c.ybus((K[n], J[n]))[0].toarray(), tol=1e-13)
        assert conv
        err = np.hypot(*(sol - x[n])[:2 * nv].reshape(2, nv))
        assert np.all(err <= rho[n, :nv])


def test_chord_refresh_and_post_base_certify_hard_pairs():
    from p6bound.nonlinear.cim import CIM
    cm = CIM(1.0)
    K, J = np.array([0, 1, 2]), np.array([173, 173, 173])          # C2' fails on these
    assert not cm.enclose_chord(K, J, steps=40)[0].any()
    nv = cm.nv
    ok, x, rho, _, used = cm.enclose_refresh(K, J)
    ok2, x2, rho2, _, _ = cm.enclose_post(173, K)
    for n in range(3):
        sol, conv = cm.newton(cm.xb(), cm.c.ybus((K[n], J[n]))[0].toarray(), tol=1e-13)
        assert conv
        for o, xx, rr in ((ok, x, rho), (ok2, x2, rho2)):
            if o[n]:
                assert np.all(np.hypot(*(sol - xx[n])[:2 * nv].reshape(2, nv)) <= rr[n, :nv])
    assert (ok | ok2).all() and (used[ok] > 0).all()


def test_polar_edge_enclosure_and_apriori_bound():
    from p6bound.nonlinear.apriori import APriori
    from p6bound.nonlinear.polar import Polar
    p = Polar(1.0)
    K, J = np.array([0, 5, 40, 100, 3]), np.array([10, 60, 90, 120, 150])
    Jp, _ = p.pair_inverse(K, J)
    for n in range(len(K)):
        assert np.allclose(Jp[n], np.linalg.inv(p.jac(Y=p.c.ybus((K[n], J[n]))[0].toarray())), atol=1e-10)
    assert np.all(p.coupling(K, J) < 1)
    ap = APriori(p, cap_th=0.3, cap_v=0.1)
    d = np.load(DATA / "ac_loads_1.0.npz")
    Ka, Ja = d["K"].astype(int), d["J"].astype(int)
    sel = np.flatnonzero(ap.pair(Ka, Ja)[0])[::400]                 # a spread of pairs screened out a priori
    K, J = np.r_[K, Ka[sel]], np.r_[J, Ja[sel]]
    ok_a, _, bound = ap.pair(K, J)
    ok, dL, _, rho, _ = p.enclose(K, J)
    assert ok.sum() >= 5 and ok_a.sum() >= 5
    for n in range(len(K)):
        sol, conv = p.newton(p.xb(), p.c.ybus((K[n], J[n]))[0].toarray(), tol=1e-13)
        assert conv
        dv = np.abs(sol[p.nth:] - p.xb()[p.nth:] - dL[n, p.nth:])
        if ok[n]:
            assert np.all(dv <= rho[n, p.vsl])
        if ok_a[n]:
            assert np.all(dv <= bound[n])


def test_apriori_pair_gain():
    """F.7: the per-pair gain bounds G_p Rhat(z), never exceeds the element gain, and its pairs are contained."""
    from p6bound.nonlinear.apriori import APriori
    from p6bound.nonlinear.polar import Polar
    p = Polar(1.0)
    kw = dict(cap_th=0.3, cap_v=0.1, alphas=(0.15, 0.25, 0.35, 0.45, 0.49, 0.7, 0.85, 0.95))
    ae, ap = APriori(p, **kw), APriori(p, gain="pair", **kw)
    d = np.load(DATA / "ac_loads_1.0.npz")
    Ka, Ja = d["K"].astype(int), d["J"].astype(int)
    ok_e, ok_p = ae.pair(Ka, Ja)[0], ap.pair(Ka, Ja)[0]
    assert not (ok_e & ~ok_p).any() and ok_p.sum() > 1.3 * ok_e.sum()
    # gain against the exact pair matrix, on a spread of pairs
    sel = np.flatnonzero(ok_p)[::300]
    K, J = Ka[sel], Ja[sel]
    g = ap.pair_gain(K, J)
    k, j = ap.pos[K], ap.pos[J]
    c = ap.coupling(K, J)
    ez = ap.etaRz
    g_el = 2 * (ap.mu[k] + ap.mu[j] + (ez[k, k] + ez[j, k] + ez[k, j] + ez[j, j]) * (1 + c / (1 - c)))
    assert np.all(g <= g_el)
    Jp, _ = p.pair_inverse(K, J)
    for n in range(len(K)):
        z = ap.zeta[k[n]] + ap.zeta[j[n]]
        assert np.all(np.abs(p.Esp @ Jp[n]) @ ap.rhat(z)[0] <= g[n] * z * (1 + 1e-9))
    # containment of the newly screened-out pairs against Newton
    new = np.flatnonzero(ok_p & ~ok_e)[::150]
    K, J = Ka[new], Ja[new]
    ok_a, _, bound = ap.pair(K, J)
    assert ok_a.all()
    _, dL, _, _, _ = p.enclose(K, J)
    for n in range(len(K)):
        sol, conv = p.newton(p.xb(), p.c.ybus((K[n], J[n]))[0].toarray(), tol=1e-13)
        assert conv
        assert np.all(np.abs(sol[p.nth:] - p.xb()[p.nth:] - dL[n, p.nth:]) <= bound[n])


def test_apriori_shaped_profile():
    """F.9: shaped profile d >= zeta_k + zeta_j with both split families; covers more and stays contained."""
    from p6bound.nonlinear.apriori import APriori
    from p6bound.nonlinear.polar import Polar
    p = Polar(1.0)
    kw = dict(cap_th=0.3, cap_v=0.1, alphas=(0.25, 0.49, 0.7, 0.85, 0.95))
    a1, a2 = APriori(p, gain="pair", **kw), APriori(p, gain="shaped", **kw)
    d = np.load(DATA / "ac_loads_1.0.npz")
    Ka, Ja, Vm = d["K"].astype(int), d["J"].astype(int), d["Vm"].astype(float)
    sub = np.arange(0, len(Ka), 3)
    ok1, ok2 = a1.pair_theta(Ka[sub], Ja[sub])[0], a2.pair_theta(Ka[sub], Ja[sub])[0]
    assert ok2.sum() > 1.3 * ok1.sum()
    prof = a2.last_prof[ok2]
    k, j = a2.pos[Ka[sub][ok2]], a2.pos[Ja[sub][ok2]]
    assert np.all(prof >= (a2.zeta[k] + a2.zeta[j])[:, p.vsl])          # d >= z
    sel = sub[np.flatnonzero(ok2)[::60]]
    ok_a, _, bound = a2.pair(Ka[sel], Ja[sel])
    assert ok_a.all()
    _, dL, _, _, _ = p.enclose(Ka[sel], Ja[sel])
    dv = np.abs(Vm[sel][:, p.pq] - p.vm[p.pq][None] - dL[:, p.nth:])
    has = ~np.isnan(dv).any(1)
    assert np.all(dv[has] <= bound[has] + 2e-6)                          # stored voltages are float32


def test_apriori_exact_expansion():
    """F.11: exact expansion (alpha = 1, no PSD shift, per-element boxes); covers more and stays contained."""

    from p6bound.nonlinear.apriori import APriori
    from p6bound.nonlinear.polar import Polar
    p = Polar(1.0)
    ap = APriori(p, cap_th=0.3, cap_v=0.1, alphas=(1.0,), gain="shaped", split="exact", shift="none",
                 boxes="element")
    with pytest.raises(AssertionError):
        ap.pair_theta_f1(np.array([0]), np.array([5]))                  # convex splits need the PSD shift
    d = np.load(DATA / "ac_loads_1.0.npz")
    Ka, Ja, Vm = d["K"].astype(int), d["J"].astype(int), d["Vm"].astype(float)
    sub = np.arange(0, len(Ka), 3)
    ok = ap.pair_theta(Ka[sub], Ja[sub])[0]
    assert ok.mean() > 0.4
    sel = sub[np.flatnonzero(ok)[::80]]
    ok_a, _, bound = ap.pair(Ka[sel], Ja[sel])
    assert ok_a.all()
    _, dL, _, _, _ = p.enclose(Ka[sel], Ja[sel])
    dv = np.abs(Vm[sel][:, p.pq] - p.vm[p.pq][None] - dL[:, p.nth:])
    has = ~np.isnan(dv).any(1)
    assert np.all(dv[has] <= bound[has] + 2e-6)


def test_apriori_componentwise_neumann():
    """F.12: componentwise exact-family test and Neumann profile; never lose a pair, stay contained."""
    from p6bound.nonlinear.apriori import APriori
    from p6bound.nonlinear.polar import Polar
    p = Polar(1.0)
    kw = dict(cap_th=0.3, cap_v=0.1, alphas=(1.0,), gain="shaped", split="exact", shift="none", boxes="element")
    d = np.load(DATA / "ac_loads_1.0.npz")
    Ka, Ja, Vm = d["K"].astype(int), d["J"].astype(int), d["Vm"].astype(float)
    sub = np.arange(0, len(Ka), 5)
    ok0 = APriori(p, **kw, vector=False, neumann=0).pair_theta(Ka[sub], Ja[sub])[0]
    ap = APriori(p, **kw)
    ok = ap.pair_theta(Ka[sub], Ja[sub])[0]
    assert not (ok0 & ~ok).any() and ok.mean() > ok0.mean() + 0.1
    sel = sub[np.flatnonzero(ok & ~ok0)[::40]]
    ok_a, _, bound = ap.pair(Ka[sel], Ja[sel])
    assert ok_a.all()
    _, dL, _, _, _ = p.enclose(Ka[sel], Ja[sel])
    dv = np.abs(Vm[sel][:, p.pq] - p.vm[p.pq][None] - dL[:, p.nth:])
    has = ~np.isnan(dv).any(1)
    assert np.all(dv[has] <= bound[has] + 2e-6)


def test_apriori_direct_pair():
    """F.13: the rank-8 Woodbury bound dominates |E J_p^-1|; the direct test adds pairs and stays contained."""
    from p6bound.nonlinear.apriori import APriori
    from p6bound.nonlinear.polar import Polar
    p = Polar(1.0)
    kw = dict(cap_th=0.3, cap_v=0.1, alphas=(1.0,), gain="shaped", split="exact", shift="none", boxes="element")
    d = np.load(DATA / "ac_loads_1.0.npz")
    Ka, Ja, Vm = d["K"].astype(int), d["J"].astype(int), d["Vm"].astype(float)
    ap = APriori(p, **kw)
    ap._direct_tables()
    sub = np.arange(0, len(Ka), 7)
    # the matrix bound, entrywise, on a few pairs
    q = sub[:6]
    Nb, good = ap._ninv(Ka[q], Ja[q])
    assert good.all()
    Zp, _ = p.pair_inverse(Ka[q], Ja[q])
    k, j = ap.pos[Ka[q]], ap.pos[Ja[q]]
    F = np.concatenate([ap.F_el[k], ap.F_el[j]], 2)
    W = np.concatenate([ap.W_el[k], ap.W_el[j]], 1)
    G = ap.G0[None] + np.einsum("ner,nrs,nsj->nej", F, Nb, W)
    for n in range(len(q)):
        assert np.all(np.abs(np.asarray(p.Esp @ Zp[n])) <= G[n] * (1 + 1e-9) + 1e-12)
    ok_scan = ap.pair_theta(Ka[sub], Ja[sub])[0]
    miss = sub[~ok_scan]
    okd, bd = ap.pair_direct(Ka[miss], Ja[miss])
    assert okd.sum() >= 50
    sel = np.flatnonzero(okd)[::10]
    _, dL, _, _, _ = p.enclose(Ka[miss[sel]], Ja[miss[sel]])
    dv = np.abs(Vm[miss[sel]][:, p.pq] - p.vm[p.pq][None] - dL[:, p.nth:])
    has = ~np.isnan(dv).any(1)
    assert has.sum() >= 5 and np.all(dv[has] <= bd[sel][has] + 2e-6)


def test_apriori_direct_dense():
    """F.16: the dense pair bound dominates |E J_p^-1| and |y^L_p|, screens out a superset, and stays contained."""
    from p6bound.nonlinear.apriori import APriori
    from p6bound.nonlinear.polar import Polar
    p = Polar(1.0)
    kw = dict(cap_th=0.3, cap_v=0.1, alphas=(1.0,), gain="shaped", split="exact", shift="none", boxes="element")
    d = np.load(DATA / "ac_loads_1.0.npz")
    Ka, Ja, Vm = d["K"].astype(int), d["J"].astype(int), d["Vm"].astype(float)
    ap = APriori(p, **kw, dense=True)
    ap._direct_tables()
    sub = np.arange(3, len(Ka), 11)
    q = sub[:6]
    k, j = ap.pos[Ka[q]], ap.pos[Ja[q]]
    op, good = ap._gdense(k, j, Ka[q], Ja[q])
    assert good.all()
    Zp, _ = p.pair_inverse(Ka[q], Ja[q])
    nv = p.nvar
    for n in range(len(q)):                      # the operator on unit vectors: column bounds of |E J_p^-1|
        G = np.stack([op.mv(np.eye(nv)[i:i + 1], np.array([n]))[0] for i in range(nv)], 1)
        EZ = np.asarray(p.Esp @ Zp[n])
        assert np.all(np.abs(EZ) <= G * (1 + 1e-9) + 1e-12)
    # the linear step: |y^L_p - centre| <= radius
    qp = p.q[Ka[q]] + p.q[Ja[q]]
    yl, io = op.linear(qp, np.zeros_like(qp))
    exact = np.stack([np.asarray(p.Esp @ (Zp[n] @ qp[n])) for n in range(len(q))])
    assert np.all(np.abs(exact - yl) <= io * (1 + 1e-9) + 1e-12)
    ok_scan = ap.pair_theta(Ka[sub], Ja[sub])[0]
    miss = sub[~ok_scan]
    okd, bd = ap.pair_direct(Ka[miss], Ja[miss])
    ap0 = APriori(p, **kw)
    ok0, _ = ap0.pair_direct(Ka[miss], Ja[miss])
    assert np.all(okd >= ok0) and okd.sum() > ok0.sum()
    sel = np.flatnonzero(okd & ~ok0)[:20]
    _, dL, _, _, _ = p.enclose(Ka[miss[sel]], Ja[miss[sel]])
    dv = np.abs(Vm[miss[sel]][:, p.pq] - p.vm[p.pq][None] - dL[:, p.nth:])
    has = ~np.isnan(dv).any(1)
    assert has.sum() >= 3 and np.all(dv[has] <= bd[sel][has] + 2e-6)


def test_qlim_switching():
    """PV -> PQ switching: the limited solution respects every limit and is consistent."""
    from p6bound.nonlinear.ac import ACCase
    from p6bound.nonlinear.qlim import bus_qlim, consistent, newton_qlim, q_inj
    c = ACCase(1.0)
    qlo, qhi = bus_qlim(c)
    assert np.isfinite(qhi[c.pv]).all() and np.isinf(qhi[c.pq]).all()
    Y = c.ybus(())[0]
    x, conv, pv, qspec, nsw = newton_qlim(c, Y, c.x_of(c.V0), qlo, qhi, tol=1e-10)
    assert conv and nsw > 0 and len(pv) < len(c.pv)
    V = c.V_of(x)
    Q = q_inj(c, Y, V)
    assert np.all(Q[pv] <= qhi[pv] + 1e-6) and np.all(Q[pv] >= qlo[pv] - 1e-6)
    sw = np.setdiff1d(c.pv, pv)
    assert np.allclose(Q[sw], qspec[sw], atol=1e-8)
    assert consistent(c, pv, Y, V, qlo, qhi)


def test_qcheck_directional_and_switched_base():
    """F.15: the directional Q bound is never looser and contains fixed-type Newton; the switched-base screen
    encloses the switching Newton solution of every pair it accepts."""
    from p6bound.nonlinear.ac import ACCase
    from p6bound.nonlinear.acsearch import ACVoltageSearch
    from p6bound.nonlinear.apriori import APriori
    from p6bound.nonlinear.polar import Polar
    from p6bound.nonlinear.qlim import QCheck, newton_qlim, predicted_switch, q_inj, screen_switched
    c = ACCase(1.0, qlim=True)
    a = APriori(Polar(c=c, rigorous=True), **[x for x in ACVoltageSearch.APRIORI if x.get("split") == "exact"][0])
    s = setup("case118")
    K, J = s["K"][~s["island"]], s["J"][~s["island"]]
    rng = np.random.default_rng(1)
    sel = rng.choice(len(K), size=1500, replace=False)
    K, J = K[sel], J[sel]
    okd, _, T, B, R, YH, IO = a.pair_direct(K, J, a.coupling(K, J), full=True)
    qc = QCheck(a)
    q0, lo0, hi0 = qc.check(K, J, T, B, R, YH, IO)
    q1, lo1, hi1 = qc.check(K, J, T, B, R, YH, IO, directional=True)
    m = okd & np.isfinite(lo0).all(1)
    assert np.all((hi1 - lo1)[m] <= (hi0 - lo0)[m] * (1 + 1e-12))
    assert ((q1 & okd).sum() > (q0 & okd).sum())
    x0 = c.x_of(c.V0)
    for i in rng.choice(np.flatnonzero(m), size=25, replace=False):
        Y = c.ybus((int(K[i]), int(J[i])))[0]
        x, conv, _ = c.newton(Y, x0, tol=1e-12)
        assert conv
        Q = q_inj(c, Y, c.V_of(x))[qc.pvb]
        assert np.all((Q >= lo1[i] - 1e-9) & (Q <= hi1[i] + 1e-9))
    fail = np.flatnonzero(okd & ~q1)
    vlo, vhi, info = screen_switched(c, [x for x in ACVoltageSearch.APRIORI if x.get("split") == "exact"][0],
                                     K, J, fail, predicted_switch(qc, lo1, hi1), min_group=15)
    assert len(vlo) > 0
    for i in list(vlo)[:30]:
        Y = c.ybus((int(K[i]), int(J[i])))[0]
        x, conv, pv, _, nsw = newton_qlim(c, Y, x0, tol=1e-11)
        assert conv and nsw > 0
        vm = np.abs(c.V_of(x))
        assert np.all((vm >= vlo[i] - 1e-9) & (vm <= vhi[i] + 1e-9))


def test_evaluate_limited_matches_switching_newton():
    """F.14: the limited evaluation encloses the switching Newton solution and reports its type changes."""
    from p6bound.nonlinear.ac import ACCase
    from p6bound.nonlinear.qlim import evaluate_limited, newton_qlim
    c = ACCase(1.0, qlim=True)
    x0 = c.x_of(c.V0)
    n_sw = 0
    for k, j in [(5, 20), (5, 2), (10, 30), (40, 60), (100, 120)]:
        r = evaluate_limited(c, (k, j), x0)
        assert r["ok"]
        x, conv, pv, _, nsw = newton_qlim(c, c.ybus((k, j))[0], x0, tol=1e-12)
        assert conv and nsw == r["switched"]
        vm = np.abs(c.V_of(x))
        assert np.all(np.abs(vm - r["vm"]) <= r["rad"] + 1e-9)
        n_sw += nsw > 0
    assert n_sw >= 1


def test_rounding_lemmas_bound_true_errors():
    from p6bound.nonlinear.rounding import DenseDefect, WoodburyDefect, inverse_radius
    rng = np.random.default_rng(5)
    n, r = 40, 3
    Uq, _ = np.linalg.qr(rng.normal(size=(n, n)))
    A = Uq @ np.diag(np.logspace(0, -4, n)) @ Uq.T + 0.1 * rng.normal(size=(n, n))
    Z = np.linalg.inv(A.astype(np.float32)).astype(float)               # visibly inexact inverse
    base = DenseDefect(Z, A)
    eps = base.eps()
    true = np.abs(np.linalg.inv(A) - Z)
    assert np.all(true <= inverse_radius(eps) * np.abs(Z).max(0)[None] + 1e-15)          # Lemma R1
    # Lemma R2: Woodbury update with an inexact small inverse
    U, V = rng.normal(size=(n, r)), rng.normal(size=(n, r))
    S = np.diag(rng.uniform(0.5, 2, r))
    X, W = Z @ U, V.T @ Z
    M = np.linalg.inv(S) - V.T @ X
    P = np.linalg.inv(M.astype(np.float32)).astype(float)
    Z2 = Z + X @ P @ W
    A2 = A - U @ S @ V.T
    d = WoodburyDefect(base, Z2, U, S, V, X, P, W, kX=n, kW=n, kV=n)
    assert np.abs(np.eye(n) - Z2 @ A2).sum(1).max() <= d.eps()


def test_polar_rigorous_defect_difference_form_and_islanding():
    from p6bound.nonlinear.polar import Polar
    p = Polar(1.0)
    K, J = np.array([0, 40, 100]), np.array([10, 90, 120])
    Zp, M, P = p.pair_inverse(K, J, with_P=True)
    for n in range(len(K)):
        eps = p.defect((K[n], J[n]), Zp[n], M[n], P[n])
        res = np.abs(np.eye(p.nvar) - Zp[n] @ p.jac(Y=p.c.ybus((K[n], J[n]))[0])).sum(1).max()
        assert res <= eps < 1e-7
    # the difference-form majorant (C.6') encloses more single outages on ACTIVSg200
    good = np.array([o for o in range(30)])
    q_t = Polar(1.0, name="case_illinois200", rigorous=False, forms=("terminal",))
    q_b = Polar(1.0, name="case_illinois200", rigorous=False)
    ok_t = q_t.enclose(good)[0]
    ok_b = q_b.enclose(good)[0]
    assert ok_b.sum() > ok_t.sum() and not (ok_t & ~ok_b).any()
    # an islanding pair: the float-only enclosure is fooled, the rigorous one is not
    q = Polar(1.2, name="case_illinois200")
    assert not q.enclose(np.array([42]), np.array([19]))[0][0]
    assert q.last_eps[0] > 1


def test_ac_adjust_relaxation_contains_ac_point_and_safe_bound():
    """Part D: Lemma D2 (the lifted AC solution satisfies every relaxation row) and Theorem D3
    (the safe bound is never positive on a feasible relaxation)."""
    from p6bound.nonlinear.acadjust import ACAdjust, ac_ratings
    a = ACAdjust("case118", 1.0, vmin=0.8, vmax=1.2, ratings=10 * ac_ratings("case118"))
    k = int(a.E[0])
    scen = [(k,)] + [(k, int(j)) for j in a.partners(k)[:2]]
    Ys = {s: a.net.Y_of(s) for s in scen}
    xs, ok, H, _ = a.evaluate(scen, Ys, np.zeros(a.G))
    assert all(ok.values()) and max(np.max(H[s]) for s in scen) < 0
    _, _, _, _, lay = a._relax_build(scen, {s: dict(th=[], cone=[]) for s in scen})
    cuts = {s: a._init_cuts(lay[s]) for s in scen}
    A, b, lb, ub, lay = a._relax_build(scen, cuts)
    z = np.zeros(A.shape[1])
    for s in scen:
        L, V = lay[s], a.c.V_of(xs[s])
        npair, nB = len(L["pids"]), L["nB"]
        w = V[a.pairs[L["pids"], 0]] * np.conj(V[a.pairs[L["pids"], 1]])
        Sf, St, *_ = a.net.flows(xs[s])
        S = np.empty(2 * nB, complex)
        S[0::2], S[1::2] = Sf[L["B"]], St[L["B"]]
        z[L["ic"]:L["ic"] + a.c.nb] = np.abs(V) ** 2
        z[L["ipc"]:L["ipc"] + npair], z[L["ips"]:L["ips"] + npair] = w.real, w.imag
        z[L["ipq"]:L["ipq"] + 2 * nB], z[L["ipq"] + 2 * nB:L["ipq"] + 4 * nB] = S.real, S.imag
    assert (A @ z - b).max() < 1e-11
    assert np.all(z >= lb - 1e-12) and np.all(z <= ub + 1e-12)
    proved, bound, t, uR, _ = a.relax(k, [s[1] for s in scen[1:]], rounds=2)
    assert not proved and bound <= 0 and t < 1e-9


def test_ac_vband_contains_every_n1_state():
    """Part D.1a: the calibrated band contains [0.95, 1.05] and every N-1 state at the base dispatch."""
    from p6bound.nonlinear.acadjust import ACAdjust
    a = ACAdjust("case118", 1.0)
    assert np.all(a.vmin <= 0.95) and np.all(a.vmax >= 1.05)
    scen = [(int(j),) for j in a.E]
    xs, ok, H, _ = a.evaluate(scen, {s: a.net.Y_of(s) for s in scen}, np.zeros(a.G))
    nl = a.c.nl
    assert all(ok.values())
    assert max(float(np.max(H[s][2 * nl:])) for s in scen) < 0


def test_ac_adjust_tightening_cuts_hold_at_ac_points():
    """Part D.3a: current cuts (Lemma D3) and clique PSD cuts (Lemma D4), separated at relaxation
    points, hold at the lifted AC states of a secure first contingency at the true ratings."""
    from p6bound.nonlinear.acadjust import ACAdjust
    a = ACAdjust("case118", 1.0)
    a.CONIC = False
    k = 80                                   # secure at u = 0 (proved in the IEEE 118 sweep)
    scen = [(k,)] + [(k, int(j)) for j in a.partners(k)[:3]]
    Ys = {s: a.net.Y_of(s) for s in scen}
    xs, ok, H, _ = a.evaluate(scen, Ys, np.zeros(a.G))
    assert all(ok.values()) and max(np.max(H[s]) for s in scen) <= 0
    proved, bound, t, uR, cuts = a.relax(k, [s[1] for s in scen[1:]], rounds=4)
    assert not proved and sum(len(v.get("psd", [])) for v in cuts.values()) > 0
    A, b, lb, ub, lay = a._relax_build(scen, cuts)
    z = np.zeros(A.shape[1])
    for s in scen:
        L, V = lay[s], a.c.V_of(xs[s])
        npair, nB = len(L["pids"]), L["nB"]
        w = V[a.pairs[L["pids"], 0]] * np.conj(V[a.pairs[L["pids"], 1]])
        Sf, St, *_ = a.net.flows(xs[s])
        S = np.empty(2 * nB, complex)
        S[0::2], S[1::2] = Sf[L["B"]], St[L["B"]]
        z[L["ic"]:L["ic"] + a.c.nb] = np.abs(V) ** 2
        z[L["ipc"]:L["ipc"] + npair], z[L["ips"]:L["ips"] + npair] = w.real, w.imag
        z[L["ipq"]:L["ipq"] + 2 * nB], z[L["ipq"] + 2 * nB:L["ipq"] + 4 * nB] = S.real, S.imag
    assert (A @ z - b).max() < 1e-9              # Newton tolerance of the AC states


def test_ac_adjust_grad_all_and_minimax_descent():
    """Part D.4c: the vectorized gradient equals the row-by-row one, and the minimax search never
    increases the worst criterion over the scenarios it is given."""
    from p6bound.nonlinear.acadjust import ACAdjust
    a = ACAdjust("case118", 1.0)
    k = 43                                   # secure with redispatch in the IEEE 118 sweep
    scen = [(k,)] + [(k, int(j)) for j in a.partners(k)[:12]]
    Ys = {s: a.net.Y_of(s) for s in scen}
    xs, ok, H, lus = a.evaluate(scen, Ys, np.zeros(a.G))
    s = scen[1]
    rows = np.flatnonzero(np.isfinite(H[s]))
    assert np.abs(a.grad_all(xs[s], lus[s])[rows] - a.grad(xs[s], lus[s], rows)).max() < 1e-12
    phi0 = max(float(np.max(H[s])) for s in scen)
    _, _, phi = a.minimax(scen, Ys, np.zeros(a.G), iters=6)
    assert phi <= phi0


def test_ac_adjust_secure_witness_is_sufficient_and_certified():
    """Part D.4b: the deletion filter returns a sufficient partner set whose control is proved secure
    by Theorem D1 over every scenario, and no partner of it can be dropped."""
    from p6bound.nonlinear.acadjust import ACAdjust
    a = ACAdjust("case118", 1.0)
    run = json.load(open(DATA.parents[1] / "paper3_ac_screening" / "results" / "d1_case118_1.0.json"))
    r = next(x for x in run["records"] if x["k"] == 43)
    res = a.secure_witness(43, r["witness"])
    assert res["sufficient"] and res["cert"]["ok"] and res["cert"]["max_margin"] <= 0
    assert 1 <= len(res["witness"]) <= len(r["witness"])
    assert res["trials"] == 1 + len(r["witness"])


def test_ac_adjust_witness_keeps_proof_on_timeout():
    """Part D: a budget that runs out in the witness filter keeps the proved set (not minimal)
    instead of turning a proved first contingency into an undecided one."""
    from p6bound.nonlinear.acadjust import ACAdjust, _Timeout
    a = ACAdjust.__new__(ACAdjust)
    a.verbose = False
    a.last_weight = {(5, 1): 0.0, (5, 2): 1.0, (5, 3): 2.0}

    def relax(k, W, cuts):
        raise _Timeout("relax")
    a.relax = relax
    assert a.witness(5, [1, 2, 3], {}) == [1, 2, 3] and not a.witness_minimal


def test_pair_post_and_bilinear():
    """H.4: rhat_bil is the derivative form of rhat, and the Newton-first proof contains a Newton solution and
    covers every pair the direct test screens out (a perturbed centre still contains the solution)."""
    from p6bound.nonlinear.apriori import APriori
    from p6bound.nonlinear.polar import Polar
    p = Polar(1.0)
    kw = dict(cap_th=0.3, cap_v=0.1, alphas=(1.0,), gain="shaped", split="exact", shift="none", boxes="element")
    ap = APriori(p, **kw, dense=True)
    rng = np.random.default_rng(0)
    T_ = rng.uniform(0, 0.05, (3, ap.nc))
    P_ = rng.uniform(0, 0.05, (3, ap.nc))
    assert np.allclose(ap.rhat_bil(T_, T_), 2 * ap.rhat(T_), rtol=1e-12)       # 2Q(t, t) = 2 Rhat(t)
    # polarization: Rhat(t + p) = Rhat(t) + 2Q(t, p) + Rhat(p)
    assert np.allclose(ap.rhat(T_ + P_), ap.rhat(T_) + ap.rhat_bil(T_, P_) + ap.rhat(P_), rtol=1e-9)
    d = np.load(DATA / "ac_loads_1.0.npz")
    Ka, Ja = d["K"].astype(int), d["J"].astype(int)
    sub = np.arange(5, len(Ka), 23)[:12]
    pn = Polar(1.0, rigorous=False)
    X = np.array([pn.newton_step(pn.xb(), p.c.ybus((int(k), int(j)))[0], tol=1e-11)[0]
                  for k, j in zip(Ka[sub], Ja[sub])])
    ok, bd = ap.pair_post(Ka[sub], Ja[sub], X)
    okf, bdf = ap.pair_post(Ka[sub], Ja[sub], X, dense=False)
    assert ok.sum() >= 10 and np.all(bd[ok] < 1e-8)
    okd, _ = ap.pair_direct(Ka[sub], Ja[sub])
    assert np.all(ok | ~okd)
    # centre moved by 1e-7 in every variable: the box must widen to about that size and still hold the solution
    ok2, bd2 = ap.pair_post(Ka[sub], Ja[sub], X + 1e-7)
    assert ok2.sum() >= ok.sum() - 1
    for n in np.flatnonzero(ok2):
        assert np.all(bd2[n] >= 1e-7 * (1 - 1e-6))


def test_sections_kron_equivalence():
    """H.3: a three-element section (line, series capacitor, line; zero-injection interior buses) reduces exactly
    to the original line, and its outage gives the same voltages as the equivalent branch outage."""
    import pandapower.networks as pnw
    from pandapower.pypower.makeYbus import makeYbus

    from p6bound.common.cases import load_net
    from p6bound.common.sections import expand, kron, solve_outage
    net = load_net(pnw.case39())
    lines = [int(net.line.index[3]), int(net.line.index[10])]
    net2, secs = expand(net, lines)
    Y1 = makeYbus(net._ppc["baseMVA"], net._ppc["bus"], net._ppc["branch"])[0].toarray()
    Y2 = makeYbus(net2._ppc["baseMVA"], net2._ppc["bus"], net2._ppc["branch"])[0].toarray()
    Yr, keep = kron(Y2, [i for s in secs for i in s["interior"]])
    b1 = net._pd2ppc_lookups["bus"][net.bus.index.values]
    b2 = net2._pd2ppc_lookups["bus"][net.bus.index.values]
    pos = {b: q for q, b in enumerate(keep)}
    perm = np.array([pos[b] for b in b2])
    assert np.abs(Yr[np.ix_(perm, perm)] - Y1[np.ix_(b1, b1)]).max() < 1e-10
    vm2, _ = solve_outage(net2, [secs[0]])
    import copy

    import pandapower as pp
    n1 = copy.deepcopy(net)
    n1.line.loc[lines[0], "in_service"] = False
    pp.runpp(n1, numba=False, tolerance_mva=1e-10)
    assert np.abs(vm2[:len(net.bus)] - n1.res_bus.vm_pu.values).max() < 1e-8


def _h9_ap(name=None, **extra):
    from p6bound.nonlinear.acsearch import ACVoltageSearch
    from p6bound.nonlinear.apriori import APriori
    from p6bound.nonlinear.polar import Polar
    p = Polar(1.0) if name is None else Polar(1.0, name=name)
    return APriori(p, **dict(ACVoltageSearch.APRIORI[1], form="vdiff", dense=True), **extra), p


def test_compact_curvature_forms_match_block_reference():
    """H.9: Rhat, its bilinear form and Q(x, y) in the six-coefficient block layout equal a direct evaluation of
    sum over blocks of s^T (H / 2) s plus the shunt terms; batched box coefficients equal per-box ones."""
    ap, p = _h9_ap()
    rng = np.random.default_rng(4)
    S = rng.uniform(0, 0.03, (4, ap.nc))
    T_ = rng.uniform(0, 0.03, (4, ap.nc))
    ref = np.zeros((4, p.nvar))
    refq = np.zeros((4, p.nvar))
    for H, coord, eq in ap._blocks_H(ap.cap):
        for a in range(3):
            for b in range(3):
                m = (eq >= 0) & (coord[:, a] >= 0) & (coord[:, b] >= 0)
                w = 0.5 * H[m, a, b]
                np.add.at(ref.T, eq[m], (w[:, None] * S[:, coord[m, a]].T * S[:, coord[m, b]].T))
                np.add.at(refq.T, eq[m], (w[:, None] * S[:, coord[m, a]].T * T_[:, coord[m, b]].T))
    for q, rows in enumerate(ap._shunt_rows):
        ref[:, rows] += ap._shunt[q] * S[:, ap._cv] ** 2
        refq[:, rows] += ap._shunt[q] * S[:, ap._cv] * T_[:, ap._cv]
    assert np.allclose(ap.rhat(S), ref, rtol=1e-12, atol=1e-300)
    assert np.all(ap.rhat(S) >= ref * (1 - 1e-15))                    # rounded up
    assert np.allclose(ap._qxy(S, T_, ap.t_c[None]), refq, rtol=1e-12, atol=1e-300)
    assert np.allclose(ap.rhat_bil(S, T_), 2 * refq, rtol=1e-12, atol=1e-300)
    boxes = np.minimum(ap.cap[None], ap.cap[None] * rng.uniform(0.2, 1.0, (5, ap.nc)))
    assert np.array_equal(ap.term_coefs(boxes), np.stack([ap.term_coef(b) for b in boxes]))


def test_dense_product_bounds():
    """H.9: the float32 product on rounded-up inputs bounds |M0| V from above; exc0 V is bounded by
    gamma_32 |M0| V + (1 + gamma_64) r0 Erow (zhat . V) (APriori._e0)."""
    ap, p = _h9_ap()
    ap._direct_tables()
    rng = np.random.default_rng(5)
    V = np.abs(rng.standard_normal((8, p.nvar))) * 10.0 ** rng.uniform(-8, 0, (8, 1))
    V[:, rng.random(p.nvar) < 0.3] = 0.0
    exact = V @ ap.aM0.T
    b32 = ap.absM0(V, f32=True)
    assert np.all(b32 >= exact) and np.max(b32 / np.where(exact > 0, exact, 1)) < 1.001
    assert np.all(ap._e0(V, exact) >= V @ ap.exc0.T)


def test_pair_operator_and_tabled_linear_step():
    """H.5 / H.9: the pair operator (whole or with a block kept exact) bounds |P| V for the computed pair matrix
    P = M0 + F^s N_c^-1 W^s, and the linear step from per-element tables agrees with the direct one."""
    from p6bound.nonlinear.rounding import UNIT
    d = np.load(DATA / "ac_loads_1.0.npz")
    K, J = d["K"].astype(int)[:40:4], d["J"].astype(int)[:40:4]
    ap, p = _h9_ap(elements=np.unique(np.r_[d["K"][:40:4], d["J"][:40:4]]).astype(int))
    ap._direct_tables()
    k, j = ap.pos[K], ap.pos[J]
    V = np.abs(np.random.default_rng(6).standard_normal((len(K), p.nvar)))
    for blk in (None, (16, 32)):
        ap.block = blk
        op, good = ap._gdense(k, j, K, J)
        _, _, Ni = ap._ninv(K, J, signed=True)
        P = ap.M0[None] + np.matmul(op.Fs, np.matmul(Ni, op.Ws))
        ref = np.einsum("nij,nj->ni", np.abs(P), V)
        m = op.mv(V)
        assert np.all(m[good] >= ref[good] * (1 - 1e-12))
        qp = p.q[K] + p.q[J]
        dqp = p.dq[K] + p.dq[J] + UNIT * (np.abs(p.q[K]) + np.abs(p.q[J])) + p.r0[None]
        y1, i1 = op.linear(qp, dqp)
        y2, i2 = op.linear(qp, dqp, kj=(k, j))
        assert np.all(np.abs(y1 - y2) <= i1 + i2)
        assert np.allclose(i2, i1, rtol=1e-3)


def test_pair_family_is_sound():
    """H.6: every pair proved by a shared family box has its Newton voltages within that bound of its linear
    prediction (enclosed by the pair's own centre and radius)."""
    from p6bound.nonlinear.polar import Polar
    d = np.load(DATA / "ac_loads_1.0.npz")
    K, J = d["K"].astype(int), d["J"].astype(int)
    k0 = np.bincount(K).argmax()
    m = np.flatnonzero(K == k0)[:24]
    K, J = K[m], J[m]
    ap, p = _h9_ap(elements=np.unique(np.r_[K, J]))
    ok, bd = ap.pair_family(K, J, fmax=8)
    assert ok.sum() >= 5
    okd, _, _, _, _, YH, IO = ap.pair_direct(K, J, full=True)
    pn = Polar(1.0, rigorous=False)
    for n in np.flatnonzero(ok & okd):
        x, _, conv = pn.newton_step(pn.xb(), p.c.ybus((int(K[n]), int(J[n])))[0], tol=1e-11)
        assert conv
        dV = pn.full(x)[1][p.pq] - p.vm[p.pq]
        assert np.all(np.abs(dV - YH[n][p.vsl]) <= IO[n][p.vsl] + bd[n])


def test_zone_elements_exact_and_sound():
    """H.10: a zone (branches removed together, isolated buses' equations replaced by x_i = x_i0, their load lost)
    has J - U S V^T equal to the post-outage Jacobian within the stated error bound, an exact Woodbury inverse and
    linear step, and the direct pair test on zone pairs is sound against Newton on the same outages."""
    from p6bound.nonlinear.acsearch import ACVoltageSearch
    from p6bound.nonlinear.apriori import APriori
    from p6bound.nonlinear.polar import Polar
    p0 = Polar(1.0, rigorous=False)
    c = p0.c
    deg = np.bincount(np.r_[p0.f, p0.t], minlength=c.nb)
    taps = [i for i in range(c.nb) if deg[i] == 2 and i != c.ref][:3]
    zones = [tuple(np.flatnonzero((p0.f == i) | (p0.t == i)).tolist()) for i in taps]
    hub = int(np.argmax(deg))
    zones.append(tuple(np.flatnonzero((p0.f == hub) | (p0.t == hub))[:2].tolist()))
    d = np.load(DATA / "ac_loads_1.0.npz")
    singles = [(int(o),) for o in np.unique(d["K"])[:6]]
    els = zones + singles
    p = Polar(c=c, rigorous=True, elements=els)
    pn = Polar(c=c, rigorous=False)
    xb = p.xb()
    for e in range(len(zones)):
        br, dead = p.outage([e])
        assert set(dead) <= set(taps) and (e == len(zones) - 1 or dead)
        Y = c.ybus(br)[0]
        Jn = p.jac(None, Y)
        dr = [r for i in dead for r in (p.row_p[i], p.row_q[i]) if r >= 0]
        for r in dr:
            Jn[r] = 0.0
            Jn[r, r] = 1.0
        diff = np.abs(Jn - (p.J - (p.U[e] * p.sig[e]) @ p.Vt[e].T))
        assert np.all(diff <= p._rep_matrix([e]).toarray() + 1e-15)
        Zi = p.single_inverse([e])[0]
        assert np.abs(Zi - np.linalg.inv(Jn)).max() < 1e-10
        F = p.mismatch(xb, Y)
        F[dr] = 0.0
        assert np.abs(Zi @ p.q[e] + np.linalg.solve(Jn, F)).max() < 1e-12      # the first Newton step
    ap = APriori(p, **dict(ACVoltageSearch.APRIORI[1], form="vdiff", dense=True))
    K = np.repeat(np.arange(len(zones)), len(singles))
    J = np.tile(np.arange(len(zones), len(els)), len(zones))
    ok, bd, _, _, _, YH, IO = ap.pair_direct(K, J, full=True)
    assert ok.sum() >= len(K) // 2
    for i in np.flatnonzero(ok):
        x, conv, dead = p.newton_outage([K[i], J[i]], tol=1e-11)
        assert conv
        live = ~np.isin(p.pq, dead)
        dV = pn.full(x)[1][p.pq] - p.vm[p.pq]
        assert np.all((np.abs(dV - YH[i][p.vsl]) <= IO[i][p.vsl] + bd[i])[live])
