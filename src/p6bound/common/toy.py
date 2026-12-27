"""Small hand-built networks used in the notebooks and tests.

These need only NumPy, so the math notebooks run without pandapower.
"""
from __future__ import annotations

import numpy as np

from ..linear.dc import factors, from_branches

__all__ = ["four_bus", "FOUR_BUS_LABELS", "ring_with_chords", "grid_mesh", "random_mesh"]

#: Bus and branch labels of :func:`four_bus` (paper Fig. 1).
FOUR_BUS_LABELS = dict(
    buses=["s", "a", "b", "t"],
    branches=["k", "s-a", "s-b", "j", "b-t", "m"],
)


def four_bus():
    """The four-bus hidden-amplification example of paper Fig. 1.

    Buses ``s, a, b, t`` (indices 0..3). Branches, with susceptance in p.u. on 100 MVA:

    ===  =====  =====
    idx  ends   b
    ===  =====  =====
    0    s-t    4   (element *k*)
    1    s-a    2
    2    s-b    1
    3    a-t    8   (element *j*)
    4    b-t    4
    5    a-b    2   (monitored branch *m*)
    ===  =====  =====

    Injections: s +100 MW, a -26.7 MW, b -20 MW, t -53.3 MW. The values 26.7 and 53.3
    are 80/3 and 160/3 so that branch *j* carries exactly zero base flow.
    Returns a DC case with factors already computed and ``k, j, m`` indices attached.
    """
    fbus = [0, 0, 0, 1, 2, 1]
    tbus = [3, 1, 2, 3, 3, 2]
    b = [4.0, 2.0, 1.0, 8.0, 4.0, 2.0]
    P = np.array([100.0, -80.0 / 3, -20.0, -160.0 / 3]) / 100.0
    c = from_branches(4, fbus, tbus, b, P, ref=0, name="four-bus (Fig. 1)")
    factors(c)
    c.update(k=0, j=3, m=5, labels=FOUR_BUS_LABELS)
    return c


def ring_with_chords(n=12, chords=((0, 6), (3, 9)), b_ring=10.0, b_chord=5.0, seed=0):
    """A ring of ``n`` buses plus chords. Random balanced injections; slack at bus 0."""
    rng = np.random.default_rng(seed)
    fb = list(range(n))
    tb = [(i + 1) % n for i in range(n)]
    b = [b_ring] * n
    for a, z in chords:
        fb.append(a)
        tb.append(z)
        b.append(b_chord)
    P = rng.normal(size=n)
    P -= P.mean()
    c = from_branches(n, fb, tb, b, P, ref=0, name=f"ring{n}")
    return factors(c)


def grid_mesh(rows=4, cols=5, b=10.0, seed=0, jitter=0.5):
    """A rows x cols grid graph (a planar mesh) with jittered susceptances."""
    rng = np.random.default_rng(seed)
    idx = lambda r, q: r * cols + q
    fb, tb = [], []
    for r in range(rows):
        for q in range(cols):
            if q + 1 < cols:
                fb.append(idx(r, q)); tb.append(idx(r, q + 1))
            if r + 1 < rows:
                fb.append(idx(r, q)); tb.append(idx(r + 1, q))
    nl = len(fb)
    bb = b * np.exp(jitter * rng.normal(size=nl))
    n = rows * cols
    P = rng.normal(size=n)
    P -= P.mean()
    c = from_branches(n, fb, tb, bb, P, ref=0, name=f"grid{rows}x{cols}")
    c["xy"] = np.array([(q, -r) for r in range(rows) for q in range(cols)], float)
    return factors(c)


def random_mesh(n=30, extra=20, seed=0, radial_tail=3):
    """A random connected network: spanning tree + ``extra`` chords + a radial tail.

    The radial tail adds bridges, which the notebooks use to show ``Phi_kk = 1``.
    """
    rng = np.random.default_rng(seed)
    fb, tb = [], []
    for i in range(1, n):
        fb.append(int(rng.integers(0, i)))
        tb.append(i)
    edges = set(zip(fb, tb))
    while len(fb) < n - 1 + extra:
        a, z = sorted(rng.choice(n, 2, replace=False).tolist())
        if (a, z) not in edges and (z, a) not in edges:
            edges.add((a, z)); fb.append(a); tb.append(z)
    nt = n + radial_tail
    for i in range(n, nt):
        fb.append(i - 1 if i > n else int(rng.integers(0, n)))
        tb.append(i)
    b = np.exp(rng.normal(size=len(fb))) * 10
    P = rng.normal(size=nt)
    P -= P.mean()
    c = from_branches(nt, fb, tb, b, P, ref=0, name=f"random{n}")
    return factors(c)
