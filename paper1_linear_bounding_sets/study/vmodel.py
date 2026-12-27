"""Linear reactive-power / voltage-magnitude (Q-V) model for P6 voltage pairs.

The model is the voltage counterpart of the DC power flow: voltage-controlled
buses (PV and slack) hold their magnitude, and on the PQ buses
    B'' dV = dQ ,   B'' = -Im(Ybus)[PQ, PQ].
Removing branch o subtracts its stamp P_o G_o P_o^T from B'' (G_o = -Im of the
branch 2x2 admittance, P_o the PQ-terminal selector) and releases the reactive
power q_o = (Q_from, Q_to) that the branch drew from its terminals in the solved
AC base case.  For an outage set O, with Z = B''^{-1} and A_O = P_O^T Z P_O,
    dV = Z P_O x_O ,   x_O = (I - G_O A_O)^{-1} q_O                      (exact)
by the Woodbury identity.  Pairs need 4x4 algebra once the terminal columns of
Z are stored.
"""
import numpy as np
import pandapower as pp
import pandapower.networks as pn


def load_net(name, lam=1.0):
    if name.endswith(".m"):
        from matpowercaseframes import CaseFrames
        from pandapower.converter.pypower import from_ppc
        cf = CaseFrames(name)
        ppc = dict(version="2", baseMVA=float(cf.baseMVA), bus=cf.bus.values[:, :13].astype(float),
                   gen=cf.gen.values[:, :21].astype(float), branch=cf.branch.values[:, :13].astype(float))
        net = from_ppc(ppc, f_hz=60, validate_conversion=False)
    else:
        net = getattr(pn, name)()
    if lam != 1.0:
        net.load["p_mw"] *= lam; net.load["q_mvar"] *= lam
        net.gen["p_mw"] *= lam
        if len(net.sgen): net.sgen["p_mw"] *= lam
    pp.runpp(net, numba=False)
    return net


def branch_stamps(br):
    """2x2 branch admittance blocks (MATPOWER convention) for every branch."""
    r, x, bc = br[:, 2].real, br[:, 3].real, br[:, 4].real
    tap = br[:, 8].real.copy(); tap[tap == 0] = 1.0
    sh = np.deg2rad(br[:, 9].real)
    t = tap * np.exp(1j * sh)
    ys = 1.0 / (r + 1j * x)
    ytt = ys + 1j * bc / 2
    yff = ytt / (t * np.conj(t))
    yft = -ys / np.conj(t)
    ytf = -ys / t
    return yff, yft, ytf, ytt


class QVModel:
    def __init__(self, name, lam=1.0, net=None):
        from pandapower.pypower.makeYbus import makeYbus
        net = load_net(name, lam) if net is None else net
        ppc = net._ppc
        base = ppc["baseMVA"]
        bus, br = ppc["bus"], ppc["branch"]
        on = br[:, 10].real > 0
        self.branch_on = np.where(on)[0]
        br = br[on]
        Y, _, _ = makeYbus(base, bus, br)
        nb = bus.shape[0]
        self.nb, self.nl = nb, br.shape[0]
        self.pq = np.where(bus[:, 1].real == 1)[0]
        pos = -np.ones(nb, int); pos[self.pq] = np.arange(len(self.pq))
        self.pos = pos
        Bpp = -np.asarray(Y.imag.todense())[np.ix_(self.pq, self.pq)]
        self.Bpp = Bpp
        self.Z = np.linalg.inv(Bpp)
        f = br[:, 0].real.astype(int); t = br[:, 1].real.astype(int)
        self.f, self.t = f, t
        yff, yft, ytf, ytt = branch_stamps(br)
        G = -np.stack([np.stack([yff.imag, yft.imag], -1), np.stack([ytf.imag, ytt.imag], -1)], -2)  # nl x 2 x 2
        # terminals that are not PQ are held: zero their rows/columns
        tf = pos[f] >= 0; tt = pos[t] >= 0
        mask = np.stack([tf, tt], -1).astype(float)
        G = G * mask[:, :, None] * mask[:, None, :]
        self.G = G
        self.term = np.stack([np.where(tf, pos[f], 0), np.where(tt, pos[t], 0)], -1)   # PQ index (0 if held)
        self.tmask = mask
        Qf = br[:, 14].real / base; Qt = br[:, 16].real / base    # reactive power drawn into the branch
        self.q = np.stack([Qf, Qt], -1) * mask
        self.V0 = bus[self.pq, 7].real
        # terminal columns of Z: Zt[:, o, s] = Z[:, term[o,s]] * mask
        self.Zt = self.Z[:, self.term] * mask[None, :, :]                         # npq x nl x 2
        # single-outage blocks
        Akk = np.stack([np.stack([self.Zt[self.term[:, 0], np.arange(self.nl), 0], self.Zt[self.term[:, 0], np.arange(self.nl), 1]], -1),
                        np.stack([self.Zt[self.term[:, 1], np.arange(self.nl), 0], self.Zt[self.term[:, 1], np.arange(self.nl), 1]], -1)], -2)
        Akk = Akk * mask[:, :, None]
        self.Akk = Akk
        M = np.eye(2)[None] - np.einsum('oab,obc->oac', G, Akk)
        self.Mdet = np.linalg.det(M)
        self.sing = np.abs(self.Mdet) < 1e-6        # outage isolates PQ buses from voltage support
        Mreg = M.copy(); Mreg[self.sing] = np.eye(2)
        self.Minv = np.linalg.inv(Mreg); self.Minv[self.sing] = 0.0
        self.xs = np.einsum('oab,ob->oa', self.Minv, self.q)          # single-outage x
        self.dVs = np.einsum('ios,os->io', self.Zt, self.xs)          # npq x nl single-outage dV

    def cross(self, k, j):
        """A_kj = P_k^T Z P_j (2x2), vectorized over arrays k, j."""
        Zk = self.Zt[:, k, :]                  # npq x n x 2  (columns of terminals of k)
        tj = self.term[j]; mj = self.tmask[j]
        # rows of Z at terminals of j, columns at terminals of k: A_jk[r,s] = Z[term_j r, term_k s]
        Ajk = np.stack([Zk[tj[:, 0], np.arange(len(k)), :], Zk[tj[:, 1], np.arange(len(k)), :]], 1) * mj[:, :, None]
        return Ajk                             # n x 2 x 2  (rows: terminals of j, cols: terminals of k)

    def pair_x(self, k, j):
        """x_O for pairs (k, j), vectorized; returns xk, xj (n x 2 each) and det(M_O)."""
        n = len(k)
        Akj = self.cross(j, k)    # rows terminals of k, cols terminals of j
        Ajk = self.cross(k, j)
        MO = np.zeros((n, 4, 4))
        MO[:, :2, :2] = np.eye(2) - np.einsum('nab,nbc->nac', self.G[k], self.Akk[k])
        MO[:, 2:, 2:] = np.eye(2) - np.einsum('nab,nbc->nac', self.G[j], self.Akk[j])
        MO[:, :2, 2:] = -np.einsum('nab,nbc->nac', self.G[k], Akj)
        MO[:, 2:, :2] = -np.einsum('nab,nbc->nac', self.G[j], Ajk)
        det = np.linalg.det(MO)
        q = np.concatenate([self.q[k], self.q[j]], 1)
        ok = np.abs(det) > 1e-9
        x = np.zeros((n, 4))
        x[ok] = np.linalg.solve(MO[ok], q[ok][:, :, None])[:, :, 0]
        return x[:, :2], x[:, 2:], det

    def coupling(self, k, j):
        """gamma_kj = ||E|| with E_kj = M_k^{-1} G_k A_kj, E_jk = M_j^{-1} G_j A_jk."""
        Akj = self.cross(j, k); Ajk = self.cross(k, j)
        Ekj = np.einsum('nab,nbc,ncd->nad', self.Minv[k], self.G[k], Akj)
        Ejk = np.einsum('nab,nbc,ncd->nad', self.Minv[j], self.G[j], Ajk)
        s1 = np.linalg.norm(Ekj, ord=2, axis=(1, 2)); s2 = np.linalg.norm(Ejk, ord=2, axis=(1, 2))
        return np.maximum(s1, s2)

    def direct(self, out):
        """Direct solve of the linear model for an outage set (validation only)."""
        B = self.Bpp.copy(); rhs = np.zeros(len(self.pq))
        for o in out:
            ti = self.term[o]; m = self.tmask[o]
            for a in range(2):
                if m[a]: rhs[ti[a]] += self.q[o, a]
                for b in range(2):
                    if m[a] and m[b]: B[ti[a], ti[b]] -= self.G[o, a, b]
        return np.linalg.solve(B, rhs)
