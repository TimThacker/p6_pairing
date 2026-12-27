import numpy as np

from p6bound.common.toy import four_bus, grid_mesh, random_mesh
from p6bound.linear.dc import (
    cycle_quantities,
    direct_pair_flow,
    pair_delta,
    pair_delta_cycle,
    solve_flows,
    transfer_current,
)


def test_four_bus_matches_figure_1():
    c = four_bus()
    f = c["f"] * 100
    assert abs(f[c["j"]]) < 1e-9                       # j carries no base flow
    assert np.isclose(f[c["m"]], 5 / 3)                 # 1.7 MW on m
    assert np.isclose(solve_flows(c, (c["k"],))[c["m"]] * 100, 5 / 3)
    assert np.isclose(solve_flows(c, (c["j"],))[c["m"]] * 100, 5 / 3)
    assert np.isclose(solve_flows(c, (c["k"], c["j"]))[c["m"]] * 100, 30.0)


def test_projector_properties():
    c = random_mesh(25, 15, seed=3)
    Pi = transfer_current(c)
    assert np.allclose(Pi, Pi.T)
    assert np.allclose(Pi @ Pi, Pi, atol=1e-10)
    assert np.isclose(np.trace(Pi), c["nb"] - 1)
    assert np.all(np.diag(Pi)[c["bridge"]] > 1 - 1e-9)


def test_pair_formula_equals_direct_solve():
    c = grid_mesh(4, 5, seed=1)
    rng = np.random.default_rng(0)
    for _ in range(50):
        k, j, m = rng.choice(c["nl"], 3, replace=False)
        d = pair_delta(c["D"], c["f"], m, np.array([k]), np.array([j]))[0]
        assert np.isclose(c["f"][m] + d, direct_pair_flow(c, k, j, m))
        dc, C, s, U = pair_delta_cycle(c, m, k, j)
        assert np.isclose(dc, d)
        assert np.allclose(np.diag(C), 1.0)


def test_kappa_is_cosine_squared():
    c = grid_mesh(3, 4, seed=2)
    q = cycle_quantities(c)
    D = c["D"]
    for k in range(c["nl"]):
        for j in range(c["nl"]):
            if k != j:
                assert np.isclose(D[k, j] * D[j, k], q["cos"][k, j] ** 2)


def test_single_change_in_cycle_form():
    c = grid_mesh(3, 4, seed=4)
    q = cycle_quantities(c)
    for m in range(c["nl"]):
        for k in range(c["nl"]):
            if k != m:
                assert np.isclose(c["D"][m, k] * c["f"][k], -q["xi"][m] * q["cos"][m, k] * q["S"][k])
