"""The new bounds of the paper (Sec. III-B to III-D, IV-B, V-A).

DC (cycle-space) results
------------------------
* :func:`interaction_dc` and :func:`interaction_bound_dc` -- Proposition 1,
  ``|Delta^x| <= |c|/sqrt(1-|c|) * xi_m * ||s||``, plus the energy cap
  ``|Delta^{kj}| <= xi_m sqrt(s^T C^-1 s)``.
* :func:`tightness_constants` and :func:`extremal_configuration` -- Theorem 1.
* :func:`coupling_budget` and :func:`strong_count_bound` -- Theorem 2.
* :func:`principal_cosine` -- multi-branch elements (Sec. III-D).

Low-rank outage models (Sec. V-A)
---------------------------------
* :func:`lowrank_constants` -- Theorem 5, ``c/(1-c)`` and ``1/(1-c)``.
* :func:`amgm_split` -- the separable form ``||g|| ||s|| <= 1/2 sum(t g_o^2 + s_o^2/t)``.

Search constants (Sec. IV)
--------------------------
* :func:`omega_dc` and :func:`omega_lowrank` -- the weak-score multipliers.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "omega_dc", "omega_lowrank", "interaction_bound_dc", "entrywise_constant",
    "energy_cap", "interaction_dc", "tightness_constants", "extremal_configuration",
    "coupling_budget", "strong_count_bound", "principal_cosine", "lowrank_constants",
    "amgm_split", "gram_eigs",
]


# --------------------------------------------------------------------------- constants
def omega_dc(eps):
    """Weak-score constant of the DC search, ``eps / sqrt(1 - eps)`` (paper eq. (7))."""
    return eps / np.sqrt(1 - eps)


def omega_lowrank(eps):
    """Weak-score constant of the low-rank (voltage) search, ``eps / (1 - eps)``."""
    return eps / (1 - eps)


def interaction_bound_dc(c):
    """Proposition 1 constant ``|c| / sqrt(1 - |c|)`` (bound on the interaction / (xi ||s||))."""
    c = np.abs(c)
    return c / np.sqrt(1 - c)


def entrywise_constant(c):
    """The weaker constant ``|c|/(1-|c|)`` one gets from the entrywise form of eq. (3)."""
    c = np.abs(c)
    return c / (1 - c)


def gram_eigs(c):
    """Eigenvalues ``1 - |c|, 1 + |c|`` of ``C = [[1, c], [c, 1]]``."""
    c = abs(c)
    return 1 - c, 1 + c


def energy_cap(Sk, Sj, c):
    """``sqrt(s^T C^-1 s)`` with ``s = (S_k, S_j)``: ``|Delta^{kj}_m| <= xi_m * energy_cap``."""
    return np.sqrt(np.maximum((Sk ** 2 + Sj ** 2 - 2 * c * Sk * Sj) / (1 - c ** 2), 0))


def interaction_dc(c, m, k, j, f=None):
    """Exact interaction term and both forms of the Proposition 1 bound for one triple.

    Uses a case dict with factors (see :mod:`p6bound.linear.dc`). Returns a dict with the
    interaction ``Delta^kj - Delta^k - Delta^j``, the l2 bound, the separable bound,
    the cosine and the energy cap.
    """
    from .dc import cycle_quantities, pair_delta

    f = c["f"] if f is None else f
    q = cycle_quantities(c, f)
    D = c["D"]
    pair = float(pair_delta(D, f, m, np.array([k]), np.array([j]))[0])
    inter = pair - D[m, k] * f[k] - D[m, j] * f[j]
    cc = q["cos"][k, j]
    Sk, Sj = q["S"][k], q["S"][j]
    xi = q["xi"][m]
    return dict(pair=pair, interaction=inter, cos=cc,
                bound_l2=interaction_bound_dc(cc) * xi * np.hypot(Sk, Sj),
                bound_sep=interaction_bound_dc(cc) * xi * (abs(Sk) + abs(Sj)),
                cap=xi * energy_cap(Sk, Sj, cc), xi=xi, Sk=Sk, Sj=Sj)


# --------------------------------------------------------------------------- tightness
def tightness_constants(eps):
    """Theorem 1: ``C2* = eps/sqrt(1-eps)`` and ``eps/sqrt(1-eps^2) <= C1* <= eps/sqrt(1-eps)``."""
    eps = np.asarray(eps, float)
    return dict(C2=eps / np.sqrt(1 - eps), C1_low=eps / np.sqrt(1 - eps ** 2),
                C1_high=eps / np.sqrt(1 - eps))


def extremal_configuration(eps):
    """Unit vectors attaining ``C2*`` in Theorem 1.

    Returns ``(u_k, u_j, q_hat, s)`` in R^3 with ``<u_k, u_j> = eps``, ``s = (1,-1)/sqrt 2``
    and ``q_hat = U s / ||U s||``. For these, ``<q_hat, U (C^-1 - I) s> = eps / sqrt(1-eps)``.
    The proof takes ``c = eps`` with ``s`` the eigenvector of ``C`` for ``1 - c``.
    """
    th = np.arccos(eps)
    uk = np.array([1.0, 0.0, 0.0])
    uj = np.array([np.cos(th), np.sin(th), 0.0])
    U = np.column_stack([uk, uj])
    s = np.array([1.0, -1.0]) / np.sqrt(2)
    us = U @ s
    q = us / np.linalg.norm(us)
    return uk, uj, q, s


# --------------------------------------------------------------------------- budget
def coupling_budget(c):
    """Theorem 2 identity ``sum_j kappa_kj (1 - Phi_jj) = Phi_kk`` for every non-bridge k.

    Returns ``(lhs, rhs)`` arrays over the non-bridge branches (with ``kappa = c^2``).
    """
    from .dc import factors

    if "Q" not in c:
        factors(c)
    Q, dPhi, br = c["Q"], c["dPhi"], c["bridge"]
    E = np.where(~br)[0]
    q = np.diag(Q)[E]
    cos2 = Q[np.ix_(E, E)] ** 2 / np.outer(q, q)
    np.fill_diagonal(cos2, 0.0)
    lhs = cos2 @ (1 - dPhi[E])
    return lhs, dPhi[E]


def strong_count_bound(n, eps, delta):
    """Theorem 2 count: ``|{(k,j): kappa > eps^2, 1-Phi_jj >= delta}| < (n-1)/(eps^2 delta)``."""
    return (n - 1) / (eps ** 2 * delta)


def principal_cosine(Q, K, J):
    """Cosine of the smallest principal angle between two multi-branch elements.

    ``K`` and ``J`` are disjoint branch index lists. ``U_k = Q[:, K] Q_KK^-1/2``
    and ``c_kj = ||U_k^T U_j||_2`` (paper Sec. III-D).
    """
    def half_inv(M):
        w, v = np.linalg.eigh(M)
        return v @ np.diag(1 / np.sqrt(w)) @ v.T
    Uk = Q[:, K] @ half_inv(Q[np.ix_(K, K)])
    Uj = Q[:, J] @ half_inv(Q[np.ix_(J, J)])
    return float(np.linalg.norm(Uk.T @ Uj, 2)), Uk, Uj


# --------------------------------------------------------------------------- low-rank
def lowrank_constants(c):
    """Theorem 5: interaction constant ``c/(1-c)`` and pair constant ``1/(1-c)`` (inf if c >= 1)."""
    c = np.asarray(c, float)
    with np.errstate(divide="ignore"):
        inter = np.where(c < 1, c / (1 - c), np.inf)
        pair = np.where(c < 1, 1 / (1 - c), np.inf)
    return inter, pair


def amgm_split(g_k, g_j, s_k, s_j, t=1.0):
    """Separable upper bound of ``||(g_k, g_j)|| * ||(s_k, s_j)||``.

    Returns ``(per_k, per_j)`` with ``per_o = 1/2 (t g_o^2 + s_o^2 / t)``; their sum is at
    least the product for every ``t > 0``, with equality at ``t = ||s|| / ||g||``.
    """
    per_k = 0.5 * (t * g_k ** 2 + s_k ** 2 / t)
    per_j = 0.5 * (t * g_j ** 2 + s_j ** 2 / t)
    return per_k, per_j
