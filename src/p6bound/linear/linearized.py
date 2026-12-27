"""Power-mismatch linearization ("rev3 linearized model") -- kept for comparison.

This is the usual linear AC model: one Newton step on the power-mismatch equations.
Its Jacobian is a non-orthogonal rescaling of the energy Hessian, so it is not
symmetric; its one-sided coupling ``||Gamma||`` exceeds 1 for about a quarter of the
IEEE 118 pairs, so it has no a priori interaction bound (paper Sec. V-B). It is the
model the AC comparison (Table III) calls the power-mismatch linearization.

Original docstring follows.

Linearized AC model for P6 voltage pairs (one Newton step from the base state).

With x the rectangular voltages (slack excluded) and J the base Jacobian, the
post-outage linear prediction for an outage set O is
    J_{-O} dx = q_O ,     J_{-O} = J - R_O G_O C_O^T ,
where G_o = (J - J_{-o})[r_o, c_o] is the Jacobian stamp of branch o on its
terminal rows r_o (P and Q equations) and columns c_o (e and f variables), and
q_o = -F_{-o}(x_b)[r_o] is the complex power the branch drew at its terminals.
By the Woodbury identity
    dx = J^{-1} R_O x_O ,     x_O = (I - G_O A_O)^{-1} q_O ,  A_O = C_O^T J^{-1} R_O,
which is exact for the linear model and needs at most 8x8 algebra for a pair.
The voltage-magnitude change of PQ bus i is the linear functional
dV_i = (e_i de_i + f_i df_i)/|V_i|, so dV = W[:, r_O] x_O with W = C_fun J^{-1}.

The same class, built from the decoupled matrix B'' instead of J, gives the
decoupled Q-V model (see vmodel.py); both share the pair algebra below.
"""
import numpy as np

from ..nonlinear.ac import ACCase


class LinModel:
    """Generic exact low-rank pair algebra for a linear model J dx = R q."""

    def __init__(self, Jinv, W, rows, cols, G, q):
        # rows/cols: nl x 4 index arrays (padded with 0) ; masks embedded in G, q (zeros)
        self.Jinv, self.W = Jinv, W
        self.rows, self.cols, self.G, self.q = rows, cols, G, q
        self.nl = G.shape[0]
        self.Wt = W[:, rows]                                       # nmon x nl x 4
        self.Akk = Jinv[cols[:, :, None], rows[:, None, :]]        # nl x 4 x 4
        M = np.eye(4)[None] - np.einsum('oab,obc->oac', G, self.Akk)
        self.Mdet = np.linalg.det(M)
        self.sing = np.abs(self.Mdet) < 1e-6
        Mr = M.copy(); Mr[self.sing] = np.eye(4)
        self.Minv = np.linalg.inv(Mr); self.Minv[self.sing] = 0.0
        self.xs = np.einsum('oab,ob->oa', self.Minv, q)
        self.dVs = np.einsum('ios,os->io', self.Wt, self.xs)        # nmon x nl

    def cross(self, k, j):
        """A_kj = C_k^T J^{-1} R_j (rows: columns of k, cols: rows of j)."""
        return self.Jinv[self.cols[k][:, :, None], self.rows[j][:, None, :]]

    def pair_x(self, k, j):
        n = len(k)
        MO = np.zeros((n, 8, 8))
        MO[:, :4, :4] = np.eye(4) - np.einsum('nab,nbc->nac', self.G[k], self.Akk[k])
        MO[:, 4:, 4:] = np.eye(4) - np.einsum('nab,nbc->nac', self.G[j], self.Akk[j])
        MO[:, :4, 4:] = -np.einsum('nab,nbc->nac', self.G[k], self.cross(k, j))
        MO[:, 4:, :4] = -np.einsum('nab,nbc->nac', self.G[j], self.cross(j, k))
        det = np.linalg.det(MO)
        q = np.concatenate([self.q[k], self.q[j]], 1)
        ok = np.abs(det) > 1e-9
        x = np.zeros((n, 8))
        if ok.any():
            x[ok] = np.linalg.solve(MO[ok], q[ok][:, :, None])[:, :, 0]
        return x[:, :4], x[:, 4:], det

    def coupling(self, k, j):
        Ekj = np.einsum('nab,nbc,ncd->nad', self.Minv[k], self.G[k], self.cross(k, j))
        Ejk = np.einsum('nab,nbc,ncd->nad', self.Minv[j], self.G[j], self.cross(j, k))
        return np.maximum(np.linalg.norm(Ekj, 2, axis=(1, 2)), np.linalg.norm(Ejk, 2, axis=(1, 2)))

    def pair_dV(self, k, j, x_k, x_j, mon):
        """dV at monitored rows `mon` (array) for pairs: returns len(k) x len(mon)."""
        return (np.einsum('mns,ns->nm', self.Wt[mon][:, k, :], x_k) +
                np.einsum('mns,ns->nm', self.Wt[mon][:, j, :], x_j))


def build_linearized(name="case118", lam=1.0, branches=None):
    """Linearized-AC model of a case: returns (LinModel, ACCase, info)."""
    c = ACCase(lam, name=name)
    xb = c.x_of(c.V0)
    Y0, _, _ = c.ybus(())
    J0s = c.J(Y0, xb).tocsc()
    Jinv = np.linalg.inv(J0s.toarray())
    nv = len(c.vars)
    pos = -np.ones(c.nb, int); pos[c.vars] = np.arange(nv)
    pqpos = -np.ones(c.nb, int); pqpos[c.pq] = np.arange(len(c.pq))
    on = np.where(c.branch[:, 10].real > 0)[0] if branches is None else np.asarray(branches)
    nl = len(on)
    rows = np.zeros((nl, 4), int); cols = np.zeros((nl, 4), int)
    G = np.zeros((nl, 4, 4)); q = np.zeros((nl, 4))
    for n, o in enumerate(on):
        a, b = int(c.f[o]), int(c.t[o])
        r = []; cc = []
        for bus in (a, b):
            if pos[bus] >= 0:
                r.append(pos[bus])                     # P row
                cc += [pos[bus], nv + pos[bus]]       # e, f columns
        for bus in (a, b):
            if pqpos[bus] >= 0:
                r.append(nv + pqpos[bus])              # Q row
        Yk, _, _ = c.ybus((o,))
        Jk = c.J(Yk, xb)
        Fk = c.F(Yk, xb)
        rr = np.array(r[:4]); ccol = np.array(cc[:4])
        D = (J0s - Jk.tocsc())[rr][:, ccol].toarray()
        rows[n, :len(rr)] = rr; cols[n, :len(ccol)] = ccol
        # stamp maps x-columns to rows: J - J_{-o} = R G C^T with G[rows_idx, cols_idx]
        G[n, :len(rr), :len(ccol)] = D
        q[n, :len(rr)] = -Fk[rr]
    # J - J_{-O} = R G C^T  => in the Woodbury algebra above, G must map C^T dx -> rows,
    # i.e. use G' = G (rows x cols) with A = C^T J^{-1} R : x = (I - G A)^{-1} q  requires
    # G (len r) x (len c) and A (len c) x (len r).  Both are padded to 4x4.
    # monitored functional: dV_i = (e_i de_i + f_i df_i)/|V_i| for PQ buses
    V = c.V0
    Cf = np.zeros((len(c.pq), 2 * nv))
    for i, bus in enumerate(c.pq):
        Cf[i, pos[bus]] = V[bus].real / abs(V[bus]); Cf[i, nv + pos[bus]] = V[bus].imag / abs(V[bus])
    W = Cf @ Jinv
    model = LinModel(Jinv, W, rows, cols, G, q)
    return model, c, dict(on=on, Vbase=np.abs(V)[c.pq], pq=c.pq)
