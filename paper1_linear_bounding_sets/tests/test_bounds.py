import numpy as np

from p6bound.common.toy import grid_mesh, random_mesh
from p6bound.linear.bounds import (
    coupling_budget,
    extremal_configuration,
    interaction_dc,
    principal_cosine,
    strong_count_bound,
    tightness_constants,
)


def test_proposition_1_on_random_triples():
    c = random_mesh(30, 25, seed=5, radial_tail=0)
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(400):
        k, j, m = rng.choice(c["nl"], 3, replace=False)
        if c["dPhi"][k] > 1 - 1e-9 or c["dPhi"][j] > 1 - 1e-9:
            continue
        if 1 - c["D"][k, j] * c["D"][j, k] < 1e-9:
            continue
        r = interaction_dc(c, m, k, j)
        assert abs(r["interaction"]) <= r["bound_l2"] * (1 + 1e-9) + 1e-14
        assert r["bound_l2"] <= r["bound_sep"] + 1e-14
        assert abs(r["pair"]) <= r["cap"] * (1 + 1e-9) + 1e-14
        if r["bound_l2"] > 1e-12:
            worst = max(worst, abs(r["interaction"]) / r["bound_l2"])
    assert worst < 1


def test_tightness_extremal_configuration_attains_C2():
    for eps in (0.05, 0.2, 0.5):
        uk, uj, q, s = extremal_configuration(eps)
        U = np.column_stack([uk, uj])
        C = U.T @ U
        z = U @ (np.linalg.solve(C, s) - s)
        assert np.isclose(q @ z, tightness_constants(eps)["C2"])


def test_coupling_budget_identity_and_count():
    c = grid_mesh(4, 6, seed=0)
    lhs, rhs = coupling_budget(c)
    assert np.allclose(lhs, rhs, atol=1e-12)
    Q = c["Q"]
    q = np.diag(Q)
    cos2 = Q ** 2 / np.outer(q, q)
    eps, delta = 0.3, 0.2
    cnt = sum(1 for k in range(c["nl"]) for j in range(c["nl"])
              if k != j and cos2[k, j] > eps ** 2 and 1 - c["dPhi"][j] >= delta)
    assert cnt < strong_count_bound(c["nb"], eps, delta)


def test_principal_cosine_reduces_to_cosine_for_single_branches():
    c = grid_mesh(3, 4, seed=0)
    Q = c["Q"]
    cc, _, _ = principal_cosine(Q, [2], [5])
    assert np.isclose(cc, abs(Q[2, 5]) / np.sqrt(Q[2, 2] * Q[5, 5]))
