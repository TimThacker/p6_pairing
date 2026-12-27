import pytest

from p6bound.linear.adjustment import deletion_filter, feasible, interval_example
from p6bound.linear.hitting import min_hitting_set, min_hitting_set_pairs


def test_min_hitting_set():
    ties = [[(1, 2), (3, 4)], [(3, 4), (5, 6)], [(7, 8)]]
    assert min_hitting_set(ties) == 2
    assert min_hitting_set_pairs(ties) == {(3, 4), (7, 8)}


def test_interval_example_fails_together_but_passes_alone():
    A, b, bounds = interval_example()
    assert feasible(A[:1], b[:1], bounds)
    assert feasible(A[1:], b[1:], bounds)
    assert not feasible(A, b, bounds)
    assert deletion_filter(A, b, bounds) == [0, 1]       # d + 1 = 2 rows (Helly, d = 1)


def test_tables_reproduce_paper_numbers():
    data = pytest.importorskip("p6bound.common.data")
    rows = {(r["system"], r["lam"]): r for r in data.table_I()}
    r = rows[("PEGASE 2869", 0.8)]
    assert (r["violated"], r["violating_pairs"], r["S_min"], r["search_evals"]) == (1616, 1736, 893, 14922670)
    assert round(r["reduction"]) == 2221
    t2 = {r["system"]: r for r in data.table_II()}
    assert round(t2["ACTIVSg2000"]["reduction"]) == 23680
    assert t2["PEGASE 1354"]["S_min"] == 162
