import numpy as np

from p6bound.common.toy import grid_mesh
from p6bound.linear.lowrank import LowRankModel, dc_as_lowrank, inertia


def random_model(n=12, n_el=6, psd=True, seed=0):
    rng = np.random.default_rng(seed)
    U = [rng.normal(size=(n, 2)) * 0.6 for _ in range(n_el)]
    Sig = [np.abs(rng.normal(size=2)) + 0.1 if psd else rng.normal(size=2) for _ in range(n_el)]
    base = sum(u @ np.diag(np.abs(s)) @ u.T for u, s in zip(U, Sig))
    H = base + 2.0 * np.eye(n)
    z = [rng.normal(size=2) for _ in range(n_el)]
    return LowRankModel(H, U, Sig, z)


def test_woodbury_pair_formula():
    M = random_model()
    for O in ([0, 1], [2, 5], [3]):
        assert np.allclose(M.dz(O), M.dz_direct(O))


def test_haynsworth_inertia_formula():
    for seed in range(5):
        M = random_model(psd=False, seed=seed)
        for O in ([0, 1], [1, 4], [2, 3]):
            lhs, rhs = M.haynsworth(O)
            assert lhs == rhs


def test_coupling_below_one_for_psd_terms_and_bound_holds():
    M = random_model(psd=True, seed=3)
    ell = np.random.default_rng(9).normal(size=M.n)
    for k in range(6):
        for j in range(k + 1, 6):
            if M.collapses([k]) or M.collapses([j]) or M.collapses([k, j]):
                continue
            r = M.interaction_check(k, j, ell)
            assert r["c"] < 1
            assert abs(r["interaction"]) <= r["bound_inter"] * (1 + 1e-9) + 1e-12
            assert abs(r["pair"]) <= r["bound_pair"] * (1 + 1e-9) + 1e-12
            assert np.isclose(M.pair_value(k, j, ell), r["pair"])


def test_dc_is_a_lowrank_model_with_cycle_cosine():
    c = grid_mesh(3, 4, seed=1)
    M = dc_as_lowrank(c)
    Q = c["Q"]
    for k, j in ((0, 1), (2, 7), (4, 9)):
        assert np.isclose(M.coupling(k, j), abs(Q[k, j]) / np.sqrt(Q[k, k] * Q[j, j]))


def test_inertia_counts():
    assert inertia(np.diag([1.0, -2.0, 0.0])) == (1, 1, 1)
