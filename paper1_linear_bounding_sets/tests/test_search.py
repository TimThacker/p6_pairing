import numpy as np

from p6bound.common.toy import grid_mesh
from p6bound.linear.search import Searcher, best_first, brute_force, pair_sum_stream, setup


def test_pair_sum_stream_is_sorted_and_complete():
    rng = np.random.default_rng(0)
    ws = np.sort(rng.normal(size=12))[::-1]
    out = list(pair_sum_stream(ws))
    sums = [s for _, _, s in out]
    assert len(out) == 12 * 11 // 2
    assert all(a >= b - 1e-15 for a, b in zip(sums, sums[1:]))
    assert len({(a, b) for a, b, _ in out}) == len(out)


def _case(lam_scale=3.0):
    c = grid_mesh(4, 5, seed=7)
    c["f"] = c["f"] * 1.0
    c = setup(c, alpha=1.0)
    return c


def test_dc_search_matches_brute_force_for_every_eps():
    c = _case()
    for lam in (1.0, 1.3):
        bf, _, _ = brute_force(c, lam)
        for eps in (0.01, 0.05, 0.2):
            S = Searcher(c, eps, lam)
            res, _ = S.run()
            for (m, s), (val, k, j, ties) in bf.items():
                if val > c["R"][m] + 1e-12:
                    assert (m, s) in res
                    assert np.isclose(res[(m, s)][0], val)
                    assert res[(m, s)][1] in ties


def test_generic_best_first_agrees_with_searcher():
    c = _case()
    lam, eps = 1.3, 0.05
    S = Searcher(c, eps, lam)
    for m in range(c["nl"]):
        for s in (1, -1):
            E, w = S.scores(m, s)
            sK, sJ, caps = S.strong_caps(m, s)
            skip = lambda p: p in S.strong_set or p in S.island_set
            tr = best_first(dict(zip(E.tolist(), w.tolist())), s * S.f[m],
                            list(zip(sK.tolist(), sJ.tolist())), caps,
                            lambda k, j: s * S.evaluate(m, k, j), c["R"][m], skip=skip)
            L, arg, nw, ns = S.search(m, s)
            assert np.isclose(tr.best, L) or (tr.best == -np.inf and L == -np.inf)
            assert tr.n_weak == nw and tr.n_strong == ns
