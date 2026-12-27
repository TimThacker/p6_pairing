"""Extension Parts A and B in the linear model (notes/linear/part_a_b_elements_adjustment.md): non-branch elements and
adjustment between contingencies."""
import json
from pathlib import Path

import numpy as np
import pytest

from p6bound.common.toy import random_mesh
from p6bound.linear.dc import solve_flows
from p6bound.linear.elements import (
    GeneralizedModel,
    MixedSearcher,
    dc_generator_data,
    gen_injections,
    mixed_brute_force,
)
from p6bound.linear.search import setup

DATA = Path(__file__).resolve().parents[2] / "paper1_linear_bounding_sets" / "results"


def _gen_case(seed=3):
    """Random mesh with six generators; the injections P are split into units and loads."""
    c = random_mesh(n=24, extra=16, seed=seed, radial_tail=2)
    rng = np.random.default_rng(seed)
    P = c["A"].T @ c["f"]
    gb = rng.choice(c["nb"], 6, replace=False)
    pg = rng.uniform(0.5, 2.0, 6)
    pd = np.zeros(c["nb"])
    np.add.at(pd, gb, pg)
    pd -= P                                    # P = gen - load at every bus
    c.update(gbus=gb, pg=pg, pmax=1.5 * pg, pmin=0 * pg, pd=pd)
    c = setup(c, alpha=1.0)
    return dc_generator_data(c)


def test_shift_then_remove_matches_direct_solve():
    c = _gen_case()
    P = c["A"].T @ c["f"]
    for g in range(c["G"]):
        for b in c["E"][:8]:
            direct = solve_flows(c, out=(b,), P=P + gen_injections(c, [g]))
            formula = c["f"] + c["DF"][g] + c["D"][:, b] * (c["f"][b] + c["DF"][g, b])
            formula[b] = 0
            assert np.allclose(direct, formula, atol=1e-10)


def test_cut_space_budget_identity():
    c = _gen_case()
    budget = (c["dPhi"][None, :] * c["tau"] ** 2).sum(1)
    assert np.allclose(budget[c["Eg"] > 0], 1.0, atol=1e-12)


def test_mixed_search_matches_brute_force():
    c = _gen_case()
    lam = 1.4
    c["R"] = 0.6 * c["R"]
    bf, _ = mixed_brute_force(c, lam)
    ms = MixedSearcher(c, 0.05, lam)
    n_viol = 0
    for (m, s), (v, ties) in bf.items():
        best, _, _, found = ms.search(m, s, collect_ties=True)
        if v > c["R"][m] + 1e-12:
            n_viol += 1
            assert best == pytest.approx(v, abs=1e-9)
            assert set(found) == set(ties)
        else:
            assert best <= c["R"][m] + 1e-12
    assert n_viol > 0


def test_generalized_model_interaction_bound():
    rng = np.random.default_rng(0)
    n = 12
    X = rng.normal(size=(n, n))
    H = X @ X.T + n * np.eye(n)
    U = [rng.normal(size=(n, 2)) * 0.6 for _ in range(4)] + [np.zeros((n, 0))]
    Sig = [np.array([1.0, 0.5]) for _ in range(4)] + [np.zeros(0)]
    z = [rng.normal(size=2) for _ in range(4)] + [np.zeros(0)]
    r = [rng.normal(size=n) * 0.3 for _ in range(4)] + [rng.normal(size=n)]
    gm = GeneralizedModel(H, U, Sig, z, r)
    for O in ([0, 1], [2, 3], [0, 4], [3, 4]):
        assert np.allclose(gm.dz(O), gm.dz_direct(O), atol=1e-10)
    for k, j in ([0, 1], [1, 2], [0, 3]):
        for _ in range(5):
            chk = gm.interaction_check(k, j, rng.normal(size=n))
            assert abs(chk["interaction"]) <= chk["bound"] * (1 + 1e-9) + 1e-12


def test_adjustment_reproduces_stored_study_and_basis_bound():
    from p6bound.linear.adjust import Adjuster
    ref = json.loads((DATA / "redispatch_1.0.json").read_text())["results"]
    ad = Adjuster("case118", lam=1.0)
    out = ad.run("pair")
    for a, b in zip(out, ref):
        assert a["status"] == b["status"]
        assert a.get("witness_j") == b.get("witness_j")
    enum_evals = sum(r["evals"] for r in ad.run("enum"))
    assert sum(r["evals"] for r in out) + ad.phase0_evals < enum_evals / 4
    # Theorem B1 (nondegenerate vertices on this case): witness rows <= |F| - 1
    assert all(r["witness_rows"] <= r["b1_bound"] for r in out if r["status"] == "pass_rd")
