"""DC network model and P6 (N-1-1) pair algebra used in the numerical study."""
import numpy as np
import pandapower as pp
import pandapower.networks as pn


def load_case(name):
    if name.endswith(".m"):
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
    tap = br[:, 8].real
    tap[tap == 0] = 1.0
    b = 1.0 / (x * tap)
    pf = br[:, 13].real / base  # DC flow from-end, p.u.
    rate = br[:, 5:8].real / base   # native RATE_A, RATE_B, RATE_C (p.u.)
    nl = len(b)
    A = np.zeros((nl, nb))
    A[np.arange(nl), fbus] = 1.0
    A[np.arange(nl), tbus] = -1.0
    # generators (for redispatch study)
    gen = ppc["gen"]
    gen = gen[gen[:, 7].real > 0]
    gbus = gen[:, 0].real.astype(int)
    pg = gen[:, 1].real / base
    pmax = gen[:, 8].real / base
    pmin = gen[:, 9].real / base
    ref = int(np.where(bus[:, 1].real == 3)[0][0])
    pd = bus[:, 2].real / base
    # Re-solve a consistent DC base state from the nodal injections implied by
    # the solved case (phase-shifter angles are folded into the injections).
    P = A.T @ pf
    keep = [i for i in range(nb) if i != ref]
    Ar = A[:, keep]
    th = np.linalg.solve(Ar.T @ (b[:, None] * Ar), P[keep])
    pf = b * (Ar @ th)
    return dict(name=name, A=A, b=b, f=pf, nb=nb, nl=nl, base=base,
                gbus=gbus, pg=pg, pmax=pmax, pmin=pmin, ref=ref, rate=rate, pd=pd)


def factors(c):
    """Branch-to-branch PTDF Phi, LODF D, cycle-space Gram Q, bus PTDF H."""
    A, b, ref = c["A"], c["b"], c["ref"]
    keep = [i for i in range(c["nb"]) if i != ref]
    Ar = A[:, keep]
    L = Ar.T @ (b[:, None] * Ar)
    Linv = np.linalg.inv(L)
    Hr = (b[:, None] * Ar) @ Linv            # branch x (bus w/o ref) PTDF
    H = np.zeros((c["nl"], c["nb"]))
    H[:, keep] = Hr
    Phi = Hr @ Ar.T                           # Phi[m,k] = b_m a_m^T L^+ a_k
    dPhi = np.clip(np.diag(Phi).copy(), 0, 1)
    bridge = dPhi > 1 - 1e-9
    denom = np.where(bridge, np.nan, 1 - dPhi)
    D = Phi / denom[None, :]
    np.fill_diagonal(D, -1.0)
    sb = np.sqrt(b)
    Pi = Phi * (sb[None, :] / sb[:, None])  # symmetric projector
    Q = -Pi.copy()
    np.fill_diagonal(Q, 1 - dPhi)
    c.update(Phi=Phi, dPhi=dPhi, bridge=bridge, D=D, Q=Q, H=H)
    return c


def pair_delta(D, f, m, K, J):
    """Exact change of flow on m for simultaneous/sequential outage of K[i],J[i]."""
    dmk, dmj = D[m, K], D[m, J]
    dkj, djk = D[K, J], D[J, K]
    num = (dmk + dmj * djk) * f[K] + (dmj + dmk * dkj) * f[J]
    return num / (1 - dkj * djk)


def direct_pair_flow(c, k, j, m, f):
    """Re-solve the DC network with branches k,j removed (validation only)."""
    A, b = c["A"].copy(), c["b"].copy()
    P = A.T @ f  # nodal injections implied by flows
    keepb = np.ones(c["nl"], bool)
    keepb[[k, j]] = False
    keep = [i for i in range(c["nb"]) if i != c["ref"]]
    Ar = A[keepb][:, keep]
    L = Ar.T @ (b[keepb][:, None] * Ar)
    th = np.linalg.solve(L, P[keep])
    fl = b[keepb] * (Ar @ th)
    idx = np.cumsum(keepb) - 1
    return fl[idx[m]]
