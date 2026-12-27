"""DC network model and the known N-1-1 outage algebra (paper Sec. III-A).

Everything here is *known* algebra that the paper cites rather than proves:

* PTDF / LODF and the compensation pair formula (Guler et al. 2007; Kaiser et al. 2020),
* the transfer-current projector ``Pi = W^1/2 A L^+ A^T W^1/2`` (Lyons 2003),
* the cycle-space form of the pair change (Ronellenfitsch et al. 2017).

A *case* is a plain ``dict`` so that the original study scripts (``paper1_linear_bounding_sets/study``)
and this package share one data layout:

=========  ===========================================================
key        meaning
=========  ===========================================================
``A``      signed incidence matrix, branches x buses (+1 from, -1 to)
``b``      branch susceptances (p.u.), all > 0
``f``      base-case branch flows (p.u., from-end, DC)
``nb``     number of buses
``nl``     number of branches
``ref``    index of the slack (reference) bus
=========  ===========================================================

:func:`factors` adds ``Phi`` (branch-to-branch PTDF), ``D`` (LODF), ``Q`` (cycle-space
projector, ``I - Pi``), ``dPhi`` (diagonal of ``Phi``) and ``bridge`` (bridge mask).
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "from_branches", "load_case", "factors", "transfer_current", "cycle_quantities",
    "single_delta", "pair_delta", "pair_delta_cycle", "solve_flows", "direct_pair_flow",
]


# --------------------------------------------------------------------------- building
def from_branches(nb, fbus, tbus, b, P, ref=0, name="custom"):
    """Build a DC case from a branch list and nodal injections.

    Parameters
    ----------
    nb : int
        Number of buses.
    fbus, tbus : array of int
        From and to bus of every branch.
    b : array of float
        Branch susceptances (p.u.).
    P : array of float
        Net injection at every bus (p.u.); must sum to zero (the slack absorbs any rest).
    ref : int
        Slack bus.
    """
    fbus, tbus = np.asarray(fbus, int), np.asarray(tbus, int)
    b = np.asarray(b, float)
    nl = len(b)
    A = np.zeros((nl, nb))
    A[np.arange(nl), fbus] = 1.0
    A[np.arange(nl), tbus] = -1.0
    c = dict(name=name, A=A, b=b, nb=nb, nl=nl, ref=ref, base=100.0,
             fbus=fbus, tbus=tbus)
    c["f"] = solve_flows(c, P=np.asarray(P, float))
    return c


def load_case(name):
    """Load a pandapower / MATPOWER case and return a DC case dict.

    ``name`` is a pandapower network function (``"case118"``, ``"case_illinois200"``,
    ``"case1354pegase"``, ``"case2869pegase"``) or a path to a MATPOWER ``.m`` file
    (ACTIVSg2000). Out-of-service branches are dropped. The DC base state is
    re-solved from the nodal injections so that phase-shifter angles are folded into
    the injections (identical to ``paper1_linear_bounding_sets/study/dcmodel.py``).
    """
    import pandapower as pp
    import pandapower.networks as pn

    if str(name).endswith(".m"):
        from matpowercaseframes import CaseFrames
        from pandapower.converter.pypower import from_ppc
        cf = CaseFrames(name)
        ppc = dict(version="2", baseMVA=float(cf.baseMVA), bus=cf.bus.values[:, :13].astype(float),
                   gen=cf.gen.values[:, :21].astype(float), branch=cf.branch.values[:, :13].astype(float))
        net = from_ppc(ppc, f_hz=60, validate_conversion=False)
    else:
        net = getattr(pn, name)()
    pp.rundcpp(net)
    ppc = net._ppc
    base = ppc["baseMVA"]
    bus = ppc["bus"]
    br = ppc["branch"]
    on = br[:, 10].real > 0
    br = br[on]
    nb = bus.shape[0]
    fbus = br[:, 0].real.astype(int)
    tbus = br[:, 1].real.astype(int)
    x = br[:, 3].real
    tap = br[:, 8].real.copy()
    tap[tap == 0] = 1.0
    b = 1.0 / (x * tap)
    pf = br[:, 13].real / base
    rate = br[:, 5:8].real / base
    nl = len(b)
    A = np.zeros((nl, nb))
    A[np.arange(nl), fbus] = 1.0
    A[np.arange(nl), tbus] = -1.0
    gen = ppc["gen"]
    gen = gen[gen[:, 7].real > 0]
    ref = int(np.where(bus[:, 1].real == 3)[0][0])
    c = dict(name=str(name), A=A, b=b, nb=nb, nl=nl, base=base, ref=ref, rate=rate,
             fbus=fbus, tbus=tbus,
             gbus=gen[:, 0].real.astype(int), pg=gen[:, 1].real / base,
             pmax=gen[:, 8].real / base, pmin=gen[:, 9].real / base,
             pd=bus[:, 2].real / base)
    c["f"] = solve_flows(c, P=A.T @ pf)
    return c


# --------------------------------------------------------------------------- flows
def _reduced(c, keep_branches=None):
    keep = [i for i in range(c["nb"]) if i != c["ref"]]
    A = c["A"] if keep_branches is None else c["A"][keep_branches]
    b = c["b"] if keep_branches is None else c["b"][keep_branches]
    return A[:, keep], b, keep


def solve_flows(c, out=(), P=None):
    """DC branch flows with the branches in ``out`` removed.

    ``P`` defaults to the injections implied by the case's base flows. Removed branches
    get flow 0. Raises ``numpy.linalg.LinAlgError`` if the outage islands the network.
    """
    if P is None:
        P = c["A"].T @ c["f"]
    kb = np.ones(c["nl"], bool)
    kb[list(out)] = False
    Ar, b, keep = _reduced(c, kb)
    L = Ar.T @ (b[:, None] * Ar)
    th = np.linalg.solve(L, P[keep])
    f = np.zeros(c["nl"])
    f[kb] = b * (Ar @ th)
    return f


def direct_pair_flow(c, k, j, m):
    """Flow on ``m`` after removing ``k`` and ``j`` by re-solving the network (validation)."""
    return solve_flows(c, out=(k, j))[m]


# --------------------------------------------------------------------------- factors
def factors(c):
    """Add PTDF ``Phi``, LODF ``D``, cycle-space projector ``Q`` and bridge mask.

    * ``Phi[m, k] = b_m a_m^T L^+ a_k`` is the branch-to-branch PTDF.
    * ``D[m, k] = Phi[m, k] / (1 - Phi[k, k])`` is the LODF (``nan`` columns for bridges,
      ``D[k, k] = -1``).
    * ``Q = I - Pi`` with ``Pi = W^1/2 A L^+ A^T W^1/2`` the symmetric transfer-current
      projector. ``Q`` projects onto the weighted cycle space.
    * ``bridge[k]`` is True when ``Phi[k, k] = 1``: removing ``k`` splits the network.
    """
    A, b, ref = c["A"], c["b"], c["ref"]
    keep = [i for i in range(c["nb"]) if i != ref]
    Ar = A[:, keep]
    L = Ar.T @ (b[:, None] * Ar)
    Linv = np.linalg.inv(L)
    Hr = (b[:, None] * Ar) @ Linv
    H = np.zeros((c["nl"], c["nb"]))
    H[:, keep] = Hr
    Phi = Hr @ Ar.T
    dPhi = np.clip(np.diag(Phi).copy(), 0, 1)
    bridge = dPhi > 1 - 1e-9
    denom = np.where(bridge, np.nan, 1 - dPhi)
    D = Phi / denom[None, :]
    np.fill_diagonal(D, -1.0)
    sb = np.sqrt(b)
    Pi = Phi * (sb[None, :] / sb[:, None])
    Q = -Pi.copy()
    np.fill_diagonal(Q, 1 - dPhi)
    c.update(Phi=Phi, dPhi=dPhi, bridge=bridge, D=D, Q=Q, H=H)
    return c


def transfer_current(c):
    """The transfer-current matrix ``Pi`` (symmetric orthogonal projector, trace n-1)."""
    if "Q" not in c:
        factors(c)
    return np.eye(c["nl"]) - c["Q"]


def cycle_quantities(c, f=None):
    """Cycle-space cosine matrix, cycle exposures and outage stresses (paper eq. (1)).

    Returns a dict with

    * ``cos``: ``c_kj = Q_kj / sqrt(Q_kk Q_jj)`` (``nan`` on bridges),
    * ``xi``:  ``xi_m = sqrt(b_m Q_mm)``,
    * ``S``:   ``S_k = f_k / sqrt(b_k Q_kk)`` (0 on bridges).
    """
    if "Q" not in c:
        factors(c)
    f = c["f"] if f is None else f
    Q, b = c["Q"], c["b"]
    q = np.clip(np.diag(Q), 0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos = Q / np.sqrt(np.outer(q, q))
        S = np.where(q > 1e-12, f / np.sqrt(b * q), 0.0)
    xi = np.sqrt(b * q)
    return dict(cos=cos, xi=xi, S=S)


# --------------------------------------------------------------------------- pair algebra
def single_delta(D, f, m, k):
    """Change of flow on ``m`` when ``k`` is removed: ``d_mk f_k`` (paper eq. (2))."""
    return D[m, k] * f[k]


def pair_delta(D, f, m, K, J):
    """Exact change of flow on ``m`` after removing ``K[i]`` and ``J[i]`` (paper eq. (3)).

    Vectorized over arrays ``K``, ``J``. Valid when the pair does not island the
    network, i.e. ``kappa = d_kj d_jk < 1``.
    """
    dmk, dmj = D[m, K], D[m, J]
    dkj, djk = D[K, J], D[J, K]
    num = (dmk + dmj * djk) * f[K] + (dmj + dmk * dkj) * f[J]
    return num / (1 - dkj * djk)


def pair_delta_cycle(c, m, k, j, f=None):
    """Pair change in cycle-space form (paper eq. (4)): ``-sqrt(b_m) <q_m, U C^-1 s>``.

    Returns ``(delta, C, s, U)`` so the pieces can be inspected.
    """
    if "Q" not in c:
        factors(c)
    f = c["f"] if f is None else f
    Q, b = c["Q"], c["b"]
    q = cycle_quantities(c, f)
    U = np.column_stack([Q[:, k] / np.sqrt(Q[k, k]), Q[:, j] / np.sqrt(Q[j, j])])
    C = U.T @ U
    s = np.array([q["S"][k], q["S"][j]])
    delta = -np.sqrt(b[m]) * Q[:, m] @ (U @ np.linalg.solve(C, s))
    return delta, C, s, U
