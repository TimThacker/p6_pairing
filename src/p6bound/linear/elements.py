"""Contingency elements that are not branches (plan Part A, ``paper3_ac_screening/notes/part_c_ac_formulation.md``).

The generalized low-rank outage model gives every element ``o`` a branch term
``U_o Sigma_o V_o^T`` (rank ``nu_o >= 0``), a vector ``z_o`` and an *injection change*
``r_o``. After the outage set ``O``

    (H - U_O Sigma_O V_O^T) dz = U_O Sigma_O z_O + r_O .

A branch has ``r_o = 0``; a generator, an HVDC pole or a load loss has ``nu_o = 0``; a
shunt in the energy model is a bus-local term. Theorem A1 (*shift, then remove*): with
``x_r = H^-1 r_O`` and ``K_O = Sigma_O^-1 - V_O^T H^-1 U_O``,

    dz = x_r + H^-1 U_O K_O^-1 (z_O + V_O^T x_r).

The DC part covers generators with participation pickup. Coupling between an injection
and a branch lives in the *cut space*: ``tau_gb = <Pi e_b, y_g> / (|Pi e_b| |y_g|)`` with
``y_g = Delta f^g / sqrt(b)``, and ``sum_b Pi_bb tau_gb^2 = 1`` (Theorem A3).

:class:`MixedSearcher` runs Algorithm 1 over branch-branch, generator-branch and
generator-generator pairs at once, with one stream per family merged by bound.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np

from .bounds import omega_dc
from .lowrank import inertia

__all__ = [
    "GeneralizedModel", "gen_injections", "dc_generator_data",
    "mixed_brute_force", "MixedSearcher", "sorted_sum_stream", "bipartite_sum_stream",
]


# --------------------------------------------------------------------------- dense reference model
@dataclass
class GeneralizedModel:
    """Dense generalized low-rank outage model (Definition A1).

    ``U``, ``Sig``, ``z`` and ``r`` are lists indexed by element. An element with no branch
    term has ``U[o]`` of shape ``(n, 0)``. ``V`` defaults to ``U`` (symmetric models).
    ``Sig[o]`` is a square matrix (or a 1-D diagonal).
    """

    H: np.ndarray
    U: list
    Sig: list
    z: list
    r: list
    V: list | None = None
    Hinv: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.n = self.H.shape[0]
        self.Hinv = np.linalg.inv(self.H)
        self.Sig = [np.diag(s) if np.ndim(s) == 1 else np.asarray(s, float) for s in self.Sig]
        if self.V is None:
            self.V = self.U

    def stack(self, O):
        U = np.hstack([self.U[o] for o in O])
        V = np.hstack([self.V[o] for o in O])
        nu = [self.U[o].shape[1] for o in O]
        S = np.zeros((sum(nu), sum(nu)))
        a = 0
        for o, k in zip(O, nu):
            S[a:a + k, a:a + k] = self.Sig[o]
            a += k
        z = np.concatenate([self.z[o] for o in O])
        r = sum(self.r[o] for o in O)
        return U, S, V, z, r

    def H_minus(self, O):
        U, S, V, _, _ = self.stack(O)
        return self.H - U @ S @ V.T

    def dz_direct(self, O):
        U, S, V, z, r = self.stack(O)
        return np.linalg.solve(self.H - U @ S @ V.T, U @ S @ z + r)

    def K(self, O):
        U, S, V, _, _ = self.stack(O)
        if S.size == 0:
            return S
        return np.linalg.inv(S) - V.T @ self.Hinv @ U

    def dz(self, O):
        """Theorem A1: ``x_r + H^-1 U K^-1 (z + V^T x_r)``."""
        U, S, V, z, r = self.stack(O)
        xr = self.Hinv @ r
        if S.size == 0:
            return xr
        return xr + self.Hinv @ U @ np.linalg.solve(self.K(O), z + V.T @ xr)

    def collapses(self, O):
        """Inertia test of Theorem 4 (symmetric models): unchanged by the injection part."""
        U, S, _, _, _ = self.stack(O)
        if S.size == 0:
            return False
        return inertia(self.K(O)) != inertia(S)

    # ------------------------------------------------------------------ normalized pieces
    def normal(self, o):
        """Two-sided normalization ``D^L K_oo D^R = Omega`` (orthogonal) from the SVD of ``K_oo``."""
        Koo = self.K([o])
        X, lam, Yt = np.linalg.svd(Koo)
        DL = X @ np.diag(lam ** -0.5) @ X.T
        DR = Yt.T @ np.diag(lam ** -0.5) @ Yt
        return DL, DR, X @ Yt

    def pieces(self, k, j, ell):
        """``gamma, s_bar, rho_x, C, Omega`` of the pair ``(k, j)`` for functional ``ell``.

        Assumes both elements have a branch term. Then
        ``ell^T dz^{kj} = ell^T H^-1 (r_k + r_j) + gamma^T C^-1 (s_bar + rho_x)``.
        """
        DL, DR, Om, gam, sb, rho = {}, {}, {}, {}, {}, {}
        for o in (k, j):
            DL[o], DR[o], Om[o] = self.normal(o)
            gam[o] = DR[o] @ self.U[o].T @ self.Hinv.T @ ell
            sb[o] = DL[o] @ (self.z[o] + self.V[o].T @ self.Hinv @ self.r[o])
        rho[k] = DL[k] @ self.V[k].T @ self.Hinv @ self.r[j]
        rho[j] = DL[j] @ self.V[j].T @ self.Hinv @ self.r[k]
        Gkj = -DL[k] @ self.V[k].T @ self.Hinv @ self.U[j] @ DR[j]
        Gjk = -DL[j] @ self.V[j].T @ self.Hinv @ self.U[k] @ DR[k]
        C = np.block([[Om[k], Gkj], [Gjk, Om[j]]])
        Omega = np.block([[Om[k], np.zeros_like(Gkj)], [np.zeros_like(Gjk), Om[j]]])
        c = max(np.linalg.norm(Gkj, 2), np.linalg.norm(Gjk, 2))
        return dict(gamma=np.concatenate([gam[k], gam[j]]), s_bar=np.concatenate([sb[k], sb[j]]),
                    rho_x=np.concatenate([rho[k], rho[j]]), C=C, Omega=Omega, c=c)

    def interaction_check(self, k, j, ell):
        """Exact interaction and the Theorem A2 bound ``|gamma| (c |s_bar| + |rho_x|) / (1 - c)``."""
        val = ell @ self.dz([k, j]) - ell @ self.dz([k]) - ell @ self.dz([j])
        p = self.pieces(k, j, ell)
        g, c = np.linalg.norm(p["gamma"]), p["c"]
        bound = g * (c * np.linalg.norm(p["s_bar"]) + np.linalg.norm(p["rho_x"])) / (1 - c) if c < 1 else np.inf
        return dict(interaction=float(val), bound=float(bound), c=float(c))


# --------------------------------------------------------------------------- DC generators
def _default_alpha(c):
    """Pro-rata participation on base output. (``pmax`` is unusable on cases whose slack
    unit has a placeholder rating, e.g. IEEE 118 in pandapower, where it gives alpha ~ 1.)"""
    pg = np.maximum(c["pg"], 0)
    return pg / pg.sum()


def gen_injections(c, O, alpha=None, pg=None):
    """Injection change ``r_O`` (per bus) for losing the generators ``O``.

    The lost output is picked up by the remaining units in proportion to ``alpha``
    (default: their base output ``pg``, pro rata), renormalized over the units that remain.
    """
    gb = c["gbus"]
    pg = c["pg"] if pg is None else pg
    alpha = _default_alpha(c) if alpha is None else alpha
    O = list(O)
    a = alpha.copy()
    a[O] = 0
    a /= a.sum()
    r = np.zeros(c["nb"])
    np.add.at(r, gb, pg[O].sum() * a)
    np.add.at(r, gb[O], -pg[O])
    return r


def dc_generator_data(c, alpha=None):
    """Single-outage data of every generator for the DC mixed study.

    Adds to ``c``: ``G`` (number of units), ``alpha`` (participation), ``DF`` (G x nl,
    ``Delta f^g``), ``Eg`` (injection energy), ``tau`` (G x nl cut-space cosine),
    ``hgen`` (nl x G, PTDF of the generator buses) and ``halpha`` (``hgen @ alpha``).
    Everything is at ``lam = 1``; scale by ``lam`` (all of it is linear in the injections).
    """
    G = len(c["gbus"])
    alpha = _default_alpha(c) if alpha is None else alpha
    R1 = np.array([gen_injections(c, [g], alpha) for g in range(G)])
    DF = R1 @ c["H"].T
    Y = DF / np.sqrt(c["b"])[None, :]
    Eg = np.linalg.norm(Y, axis=1)
    Pi_d = c["dPhi"]
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = np.where(Pi_d[None, :] > 0, Y / (np.sqrt(Pi_d)[None, :] * Eg[:, None]), 0.0)
    hgen = c["H"][:, c["gbus"]]
    c.update(G=G, alpha=alpha, DF=DF, Eg=Eg, tau=tau, hgen=hgen, halpha=hgen @ alpha)
    return c


def _gg_interaction(c, lam, m, g1, g2):
    """Theorem A4 interaction of generators ``g1, g2`` on branch(es) ``m`` (vectorized over pairs)."""
    a, h, ha = c["alpha"], c["hgen"][m], c["halpha"][m]
    P1, P2 = lam * c["pg"][g1], lam * c["pg"][g2]
    b1, b2 = a[g1], a[g2]
    v1 = (ha - b1 * h[..., g1]) / (1 - b1) - h[..., g2]       # PTDF_m (alpha^(1) - e_2)
    v2 = (ha - b2 * h[..., g2]) / (1 - b2) - h[..., g1]
    return (P1 * b2 * v1 + P2 * b1 * v2) / (1 - b1 - b2)


# --------------------------------------------------------------------------- brute force
def mixed_brute_force(c, lam, families=("BB", "GB", "GG"), criteria=None):
    """Exact worst value of every criterion over all pairs of the chosen families.

    Pairs are labelled ``("BB", k, j)``, ``("GB", g, b)`` and ``("GG", g1, g2)``.
    Returns ``(out, n_evals)`` with ``out[(m, s)] = (value, [tied pairs])``. ``criteria``
    restricts the monitored branches (each criterion is an independent brute force, so a
    sample keeps memory flat on large systems).
    """
    D, nl, E = c["D"], c["nl"], c["E"]
    f = lam * c["f"]
    G = c["G"]
    DF = lam * c["DF"]
    fam = []
    if "BB" in families:
        K, J = c["K"][~c["island"]], c["J"][~c["island"]]
        fam.append(("BB", K, J))
    if "GB" in families:
        gg, bb = np.meshgrid(np.arange(G), E, indexing="ij")
        fam.append(("GB", gg.ravel(), bb.ravel()))
    if "GG" in families:
        iu, ju = np.triu_indices(G, 1)
        fam.append(("GG", iu, ju))
    out = {}
    n_evals = 0
    for m in (range(nl) if criteria is None else criteria):
        m = int(m)
        vals, labels = [], []
        for name, X, Y in fam:
            if name == "BB":
                dmk, dmj, dkj, djk = D[m, X], D[m, Y], D[X, Y], D[Y, X]
                v = f[m] + ((dmk + dmj * djk) * f[X] + (dmj + dmk * dkj) * f[Y]) / (1 - dkj * djk)
                v = np.where((X == m) | (Y == m), np.nan, v)
            elif name == "GB":
                v = f[m] + DF[X, m] + D[m, Y] * (f[Y] + DF[X, Y])
                v = np.where(Y == m, np.nan, v)
            else:
                v = f[m] + DF[X, m] + DF[Y, m] + _gg_interaction(c, lam, m, X, Y)
            vals.append(v)
            labels.append((name, X, Y))
            n_evals += len(X)
        for s in (1, -1):
            best = max(np.nanmax(s * v) for v in vals)
            ties = []
            tol = 1e-9 * max(1.0, abs(best))
            for v, (name, X, Y) in zip(vals, labels):
                w = s * v
                idx = np.where(w >= best - tol)[0]
                ties += [(name, int(X[i]), int(Y[i])) for i in idx]
            out[(m, s)] = (float(best), ties)
    return out, n_evals


# --------------------------------------------------------------------------- streams
def sorted_sum_stream(ws):
    """Pairs ``a < b`` of one decreasing list in non-increasing ``ws[a] + ws[b]``."""
    n = len(ws)
    if n < 2:
        return
    heap = [(-(ws[0] + ws[1]), 0, 1)]
    seen = {(0, 1)}
    while heap:
        neg, a, b = heapq.heappop(heap)
        yield -neg, a, b
        for x, y in ((a, b + 1), (a + 1, b)):
            if x < y < n and (x, y) not in seen:
                seen.add((x, y))
                heapq.heappush(heap, (-(ws[x] + ws[y]), x, y))


def bipartite_sum_stream(wa, wb):
    """Pairs ``(a, b)`` of two decreasing lists in non-increasing ``wa[a] + wb[b]``."""
    na, nb = len(wa), len(wb)
    if na == 0 or nb == 0:
        return
    heap = [(-(wa[0] + wb[0]), 0, 0)]
    seen = {(0, 0)}
    while heap:
        neg, a, b = heapq.heappop(heap)
        yield -neg, a, b
        for x, y in ((a + 1, b), (a, b + 1)):
            if x < na and y < nb and (x, y) not in seen:
                seen.add((x, y))
                heapq.heappush(heap, (-(wa[x] + wb[y]), x, y))


# --------------------------------------------------------------------------- mixed search
class MixedSearcher:
    """Algorithm 1 over branch-branch, generator-branch and generator-generator pairs.

    Bounds per criterion ``(m, s)``, base ``s f_m``:

    * **BB** -- the paper's weak scores and strong caps (Prop. 1).
    * **GB** -- weak (``|tau_gb| <= eps``): the interaction ``d_mb Df^g_b`` is at most
      ``eps E_g g_mb`` with ``g_mb = |d_mb| sqrt(b_b Pi_bb)`` (``= xi_m |c_mb| sqrt(Pi_bb/Q_bb)``),
      split by AM-GM into ``w_g = s Df^g_m + eps E_g^2 / (2t)`` and
      ``w_b = s Df^b_m + eps t g_mb^2 / 2``. Strong GB pairs carry their exact value.
    * **GG** -- ``w_g = s Df^g_m + kappa_m (t P_g^2 + alpha_g^2 / t) / 2`` with
      ``kappa_m = spread_m / (1 - alpha_(1) - alpha_(2))`` (Theorem A4).

    ``search(m, s)`` returns ``(best, pair, n_evals)`` where ``pair`` is a labelled pair.
    """

    def __init__(self, c, eps, lam, families=("BB", "GB", "GG")):
        self.c, self.eps, self.lam, self.families = c, eps, lam, families
        self.f = lam * c["f"]
        self.S = lam * c["S"]
        self.DF = lam * c["DF"]
        self.Eg = lam * c["Eg"]
        self.P = lam * c["pg"]
        self.omega = omega_dc(eps)
        ok = ~c["island"]
        strong = ok & (c["kap"] > eps ** 2)
        self.sK, self.sJ = c["K"][strong], c["J"][strong]
        cs = c["cos"][strong]
        self.scos = cs
        Sk, Sj = self.S[self.sK], self.S[self.sJ]
        self.sE = np.sqrt(np.maximum((Sk ** 2 + Sj ** 2 - 2 * cs * Sk * Sj) / (1 - cs ** 2), 0))
        self.bb_skip = set(zip(self.sK.tolist(), self.sJ.tolist())) | \
            set(zip(c["K"][c["island"]].tolist(), c["J"][c["island"]].tolist()))
        E = c["E"]
        tauE = np.abs(c["tau"][:, E])
        self.gb_strong = np.argwhere(tauE > eps)               # (g, index into E)
        self.gb_strong_set = {(int(g), int(E[i])) for g, i in self.gb_strong}
        a = np.sort(c["alpha"])[::-1]
        self.alpha_den = 1 - a[0] - a[1]

    # ---------------------------------------------------------------- exact values
    def value(self, m, pair):
        name, x, y = pair
        D, f, DF = self.c["D"], self.f, self.DF
        if name == "BB":
            dmk, dmj, dkj, djk = D[m, x], D[m, y], D[x, y], D[y, x]
            return f[m] + ((dmk + dmj * djk) * f[x] + (dmj + dmk * dkj) * f[y]) / (1 - dkj * djk)
        if name == "GB":
            return f[m] + DF[x, m] + D[m, y] * (f[y] + DF[x, y])
        return f[m] + DF[x, m] + DF[y, m] + float(_gg_interaction(self.c, self.lam, m, x, y))

    # ---------------------------------------------------------------- streams for one criterion
    def _streams(self, m, s):
        c, D, f, eps = self.c, self.c["D"], self.f, self.eps
        E = c["E"][c["E"] != m]
        xi = c["xi"][m]
        base = s * f[m]
        streams = []
        if "BB" in self.families:
            w = s * D[m, E] * f[E] + self.omega * xi * np.abs(self.S[E])
            o = np.argsort(-w)
            ws, Es = w[o], E[o]

            def bb_weak():
                for bnd, a, b in sorted_sum_stream(ws):
                    k, j = int(Es[a]), int(Es[b])
                    key = (min(k, j), max(k, j))
                    yield base + bnd, ("BB",) + key, key in self.bb_skip
            streams.append(bb_weak())
            mask = (self.sK != m) & (self.sJ != m)
            sK0, sJ0 = self.sK[mask], self.sJ[mask]
            ac = np.abs(self.scos[mask])
            sep = (s * D[m, sK0] * f[sK0] + s * D[m, sJ0] * f[sJ0]
                   + ac / np.sqrt(1 - ac) * xi * np.hypot(self.S[sK0], self.S[sJ0]))
            caps = base + np.minimum(xi * self.sE[mask], sep)
            so = np.argsort(-caps)
            streams.append(((float(caps[i]), ("BB", int(sK0[i]), int(sJ0[i])), False) for i in so))
        if "GB" in self.families:
            # xi_m beta_mb = |d_mb| sqrt(b_b Pi_bb): finite also on near-bridge branches
            gam = np.abs(D[m, E]) * np.sqrt(c["b"][E] * c["dPhi"][E])
            t = (self.Eg.max() / gam.max()) if gam.max() > 0 else 1.0     # balances E^2/t = t g^2
            wg = s * self.DF[:, m] + eps * self.Eg ** 2 / (2 * t)
            wb = s * D[m, E] * f[E] + eps * t * gam ** 2 / 2
            og, ob = np.argsort(-wg), np.argsort(-wb)

            def gb_weak():
                for bnd, a, b in bipartite_sum_stream(wg[og], wb[ob]):
                    g, br = int(og[a]), int(E[ob[b]])
                    yield base + bnd, ("GB", g, br), (g, br) in self.gb_strong_set
            streams.append(gb_weak())
            st = [(int(g), int(c["E"][i])) for g, i in self.gb_strong if c["E"][i] != m]
            vals = [s * self.value(m, ("GB", g, br)) for g, br in st]
            so = np.argsort(-np.asarray(vals)) if vals else []
            streams.append(((float(vals[i]), ("GB",) + st[i], False) for i in so))
        if "GG" in self.families:
            h = c["hgen"][m]
            kappa = (h.max() - h.min()) / self.alpha_den
            al = c["alpha"]
            t = al.max() / max(self.P.max(), 1e-12)
            wgg = s * self.DF[:, m] + 0.5 * kappa * (t * self.P ** 2 + al ** 2 / t)
            o = np.argsort(-wgg)

            def gg():
                for bnd, a, b in sorted_sum_stream(wgg[o]):
                    g1, g2 = sorted((int(o[a]), int(o[b])))
                    yield base + bnd, ("GG", g1, g2), False
            streams.append(gg())
        return streams

    def search(self, m, s, rating=None, collect_ties=False):
        """Best-first merge of all streams for criterion ``(m, s)``.

        With ``collect_ties`` the search continues while the next bound is ``>= best`` and
        returns every tied maximizer.
        """
        R = self.c["R"][m] if rating is None else rating
        streams = self._streams(m, s)
        heap = []
        for i, st in enumerate(streams):
            nxt = next(st, None)
            if nxt is not None:
                heapq.heappush(heap, (-nxt[0], i, nxt[1], nxt[2]))
        best, arg, ties, n_evals = -np.inf, None, [], 0
        while heap:
            top = -heap[0][0]
            tol = 1e-9 * max(1.0, abs(best))
            if (top < best - tol if collect_ties else top <= best) or top <= R:
                break
            _, i, pair, skip = heapq.heappop(heap)
            nxt = next(streams[i], None)
            if nxt is not None:
                heapq.heappush(heap, (-nxt[0], i, nxt[1], nxt[2]))
            if skip:
                continue
            v = s * self.value(m, pair)
            n_evals += 1
            if v > best + 1e-9 * max(1.0, abs(best)):
                best, arg, ties = v, pair, [pair]
            elif v >= best - 1e-9 * max(1.0, abs(best)):
                ties.append(pair)
                best = max(best, v)
        return best, arg, n_evals, ties
