"""Part F: the AC-exact N-1-1 minimum bounding set for voltage criteria (paper3_ac_screening/notes/part_f_ac_exact_search.md).

Algorithm 1 with AC keys. For a PQ bus ``m`` and direction ``s`` (+1 high, -1 low) every pair's
AC voltage is bounded by

    s v^AC_p,m <= s v_m + s dv^k_m + s dv^j_m + derr_k,m + derr_j,m          (singles, linear)
                  + hypot(zeta_k, zeta_j)_m pibar_p                         (linear interaction)
                  + rho_k,m + rho_j,m + theta_p (zeta_k,m + zeta_j,m)       (AC remainder, C4)

when the a priori test (Theorem C4) passes for ``p``. Three streams:

* **weak**: C4 passes, ``c_p <= eps`` and ``theta_p <= theta_cap``. With
  ``pibar_p <= (pihat_k + pihat_j) / (1 - eps)`` and ``hypot <= sum`` the key separates into
  ``s v_m + W_k + W_j`` with
  ``W_o = s dv^o_m + derr_o,m + rho_o,m + zeta_o,m (theta_cap + (pihat_o + pihat_max) / (1 - eps))``,
  and the pair-sum heap enumerates them in key order without listing them.
* **capped**: C4 passes but the pair is not weak. The key above with the pair's own scalars.
* **uncapped**: C4 fails. No key below +inf, so these pairs are evaluated up front (one shared
  batch for every criterion).

An *evaluation* is the tiered AC enclosure (:meth:`CIM.enclose_tiers`): a rigorous interval
for every bus voltage of the pair, cached and shared by all criteria. A criterion stops when
the top key is at or below ``max(L, R)``, with ``L`` the best guaranteed lower value and ``R`` the
limit. Evaluated pairs whose upper value reaches ``L`` form the tie set. Pairs the tiers cannot
enclose (typically no AC solution: voltage collapse) keep the interval ``(-inf, +inf)``. With
``uncertified="flag"`` (default) they are listed in :attr:`flagged`, belong to the bounding set
as pairs the planner must study, and are left out of the per-criterion decisions. With
``"tie"`` they tie every criterion (conservative; one such pair then hits every tie set).

The per-pair scalars (``c``, ``theta``, ``pibar``) cost O(pairs) in total, as the couplings of
the DC search do. The work the search saves is in pair evaluations.

The direct pipeline (H.12, ``pipeline="direct"``, the default without reactive limits) is the end-to-end
benchmark's (H.9): the dense direct pair test (difference form) runs once on every pair, and a pair it proves has a
rigorous interval for every PQ voltage, whose upper end is its key (the weak stream is empty). An evaluation is a
sparse Newton solve followed by the post-solve proof (H.3, :meth:`APriori.pair_post`), a box of residual size around
the solution; only the pairs where Newton or the proof fails go to the CIM (its Newton tier, then every tier), built
on first use. That is ``evaluation="proof"``. With ``evaluation="newton"`` (the default) an evaluated pair takes the
value of its Newton solve as it stands, the standard brute force itself uses, and a pair where Newton fails is
flagged (tier -1), as brute force would study it. Either way, every pair the search does not evaluate is excluded by
a rigorous bound; the modes differ only in how the pairs it does evaluate are solved. Tiers: 5 Newton, 4 Newton and
the post-solve proof, 0-3 the CIM tiers.
``pipeline="partf"`` is the Part F pipeline above (scan tiers, every evaluation by the CIM tiers).

Thermal criteria (H.13, ``thermal=True``, direct pipeline with Newton evaluations): one criterion per branch,
``max(|S_from|, |S_to|) <= R_m`` with ``R_m`` the AC MVA rating (:func:`acadjust.ac_ratings`). The direct test's box
bounds every edge coordinate, so the end magnitudes and the angle difference of each branch lie in proved intervals,
and :meth:`ACVoltageSearch._flow_keys` turns them into an upper bound on its flow, the key. A branch in the
outage carries no flow. The search over each branch is the voltage search with these keys.

Sections (N2.3): with ``elements=`` (a list of branch sets, e.g. :func:`p6bound.common.zones.tapped_sections`) every
element is a breaker-to-breaker section, removed as a whole; ``K``, ``J`` are then section ids (default: every valid
section pair, :class:`p6bound.common.zones.Sections`). The buses a contingency isolates are held at their base values in
both the a priori tests and the enclosures (their load is lost), so their voltage criteria are never violated by it;
:attr:`ACVoltageSearch.dead` lists them per pair.
"""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .apriori import APriori
from .cim import CIM
from .polar import Polar
from .rounding import UNIT, gamma, up

__all__ = ["ACVoltageSearch", "CriterionResult", "brute_force_voltage"]


@dataclass
class CriterionResult:
    bus: int
    s: int
    limit: float
    status: str                 # "violated" | "secure" | "undecided"
    lower: float                # best guaranteed lower value of s v
    upper: float                # largest upper value over evaluated or unpopped pairs
    argbest: tuple | None
    ties: list = field(default_factory=list)
    kind: str = "voltage"         # "voltage" (bus = the PQ bus) | "flow" (bus = the branch, s = +1)
    n_weak: int = 0             # weak pairs popped (each one evaluation, cached across criteria)
    n_capped: int = 0


def _pair_sum(ws):
    """``(a, b, ws[a] + ws[b])`` for ``a < b`` in non-increasing order (``ws`` sorted decreasing)."""
    n = len(ws)
    if n < 2:
        return
    heap = [(-(ws[0] + ws[1]), 0, 1)]
    seen = {(0, 1)}
    while heap:
        neg, a, b = heapq.heappop(heap)
        yield a, b, -neg
        for x, y in ((a, b + 1), (a + 1, b)):
            if x < y < n and (x, y) not in seen:
                seen.add((x, y))
                heapq.heappush(heap, (-(ws[x] + ws[y]), x, y))


class ACVoltageSearch:
    """AC-exact minimum bounding set for the PQ-bus voltage criteria of one case and load level.

    Parameters
    ----------
    K, J : pair element indices (branches). Default: every non-islanding branch pair of
        ``p6bound.linear.search.setup`` (the DC study's pair set).
    eps : coupling threshold of the weak stream.
    theta_q : ``theta_cap`` is this quantile of ``theta`` over the C4 pairs with ``c <= eps``.
    vlo, vhi : per-bus limits (default: the N-1-calibrated band of :func:`acadjust.ac_vband`).
    apriori : keyword arguments of :class:`APriori` (default :attr:`APRIORI`).
    """

    # C4 tests (paper3_ac_screening/notes/part_f_ac_exact_search.md, F.9-F.11). The first supplies the separable F1
    # screening test of the weak stream and must use a PSD majorant; every screened-out pair takes the smallest
    # key over all of them. The second and third are the exact expansion (alpha = 1, no PSD shift, per-element
    # boxes) in the terminal and difference forms, with the dense direct pair test (F.16).
    APRIORI = [dict(cap_th=0.3, cap_v=0.1, alphas=(0.15, 0.25, 0.35, 0.49, 0.7, 0.85, 0.95), gain="shaped"),
               dict(cap_th=0.3, cap_v=0.1, alphas=(1.0,), gain="shaped", split="exact", shift="none",
                    boxes="element", dense=True),
               # the same in the difference form: better on every held-out network of the G.6 sweep, worse
               # on IEEE 118; each pair takes the better of the two (paper3_ac_screening/notes/part_g_nonlinearity_index.md, G.6)
               dict(cap_th=0.3, cap_v=0.1, alphas=(1.0,), gain="shaped", split="exact", shift="none",
                    boxes="element", form="vdiff", dense=True)]

    def __init__(self, lam=1.0, name="case118", K=None, J=None, eps=0.1, theta_q=0.9, vlo=None, vhi=None,
                 apriori=None, rigorous=True, uncertified="flag", qlim=False, qswitch=True, qswitch_min=50,
                 elements=None, pipeline=None, evaluation="newton", thermal=False, ratings=None, custom=None):
        """``qlim``: generator reactive limits (notes G.9, F.14). The base is re-solved with limits; a pair keeps
        an a priori key only when the direct test screens out it and :class:`p6bound.nonlinear.qlim.QCheck` shows no
        generator changes type; every evaluation is Newton with switching plus an enclosure of the switched
        model (:func:`p6bound.nonlinear.qlim.evaluate_limited`). F.15: the Q check is directional
        (:meth:`p6bound.nonlinear.qlim.QCheck.directional`), and with ``qswitch`` the pairs that fail it are grouped by
        predicted switch set; for each set with at least ``qswitch_min`` pairs the direct test on the switched base
        (:func:`p6bound.nonlinear.qlim.screen_switched`) encloses their voltages without Newton (``prescreened``)."""
        assert uncertified in ("flag", "tie")
        # H.14: pairs whose event is not the outage of their two elements (bus splits, isolated injections, extra
        # branches; :mod:`p6bound.common.breakers`). ``custom`` maps a pair index to a solver returning
        # ``(ok, vm (every bus), flows (every branch))``; these pairs have no key and are always evaluated.
        self.custom = dict(custom or {})
        assert not self.custom or (pipeline in (None, "direct") and evaluation == "newton")
        self.qlim = bool(qlim)
        self.uncertified = uncertified
        assert not (qlim and elements is not None), "reactive limits with sections are not implemented"
        pipeline = ("partf" if qlim or apriori is not None else "direct") if pipeline is None else pipeline
        assert pipeline in ("direct", "partf") and not (qlim and pipeline == "direct")
        self.pipeline = pipeline
        self.rigorous = rigorous
        assert evaluation in ("newton", "proof")
        self.evaluation = evaluation if pipeline == "direct" else "proof"
        assert not thermal or (pipeline == "direct" and self.evaluation == "newton"), \
            "thermal criteria: direct pipeline with Newton evaluations"
        self.thermal = bool(thermal)
        if pipeline == "direct":
            self._init_direct(lam, name, K, J, vlo, vhi, rigorous, elements, ratings)
            return
        t0 = time.time()
        self.lam, self.name, self.eps = lam, name, eps
        if qlim:
            from .ac import ACCase
            self.case = ACCase(lam, name=name, qlim=True)
            self.p = Polar(c=self.case, rigorous=rigorous)
            self.cm = CIM(c=self.case, rigorous=rigorous)
        elif elements is not None:
            from .ac import ACCase
            self.case = ACCase(lam, name=name)
            self.p = Polar(c=self.case, rigorous=rigorous, elements=elements)
            self.cm = CIM(c=self.case, rigorous=rigorous, elements=elements)
        else:
            self.p = Polar(lam, name=name, rigorous=rigorous)
            self.cm = CIM(lam, name=name, rigorous=rigorous)
        apl = apriori or self.APRIORI
        apl = [apl] if isinstance(apl, dict) else list(apl)
        self.aps = [APriori(self.p, **a) for a in apl]
        self.ap = self.aps[0]
        assert self.ap.shift != "none", "the first certificate feeds the separable weak stream: PSD majorant"
        if K is None and elements is not None:
            from ..common.zones import Sections
            K, J = Sections(self.case, elements).pairs()
        elif K is None:
            from ..linear.search import setup
            c = setup(name)
            K, J = c["K"][~c["island"]], c["J"][~c["island"]]
        self.K, self.J = np.asarray(K, int), np.asarray(J, int)
        self.dead = {}                                                 # pair -> isolated buses (sections)
        if elements is not None:
            for i, (k, j) in enumerate(zip(self.K, self.J)):
                d = self.cm.outage((int(k), int(j)))[1]
                if d:
                    self.dead[i] = d
        if vlo is None:
            from .acadjust import ac_vband
            vlo, vhi = ac_vband(name)
        self.vlo, self.vhi = np.asarray(vlo, float), np.asarray(vhi, float)
        self.t_setup = time.time() - t0

        # ---- per-element tables (voltage slots, PQ order)
        p, ap = self.p, self.ap
        nth = p.nth
        self.pq = p.pq
        self.v0 = p.vm[p.pq]
        self.dv = ap.delta[:, nth:]                                   # [element, PQ bus]
        self.derr = ap.derr[:, nth:]
        self.zeta = ap.zeta[:, p.vsl]
        self.rho = ap.rho_light[:, p.vsl]
        self.light = (ap.light_el if ap.boxes == "element" else ap.light).any(0)
        # ---- per-pair scalars, O(pairs)
        t0 = time.time()
        self.c = ap.coupling(self.K, self.J)
        # separable F1 test (profile zeta_k + zeta_j) of the first screening test: the weak stream
        ok, theta, pib = (ap.pair_theta_f1 if ap.gain == "shaped" else ap.pair_theta)(self.K, self.J, self.c)
        self.ok, self.theta, self.pib = ok, theta, pib
        # per-pair tests for the keys: (ok, theta, profile at PQ buses, single radii at PQ buses)
        self.certs = []
        for a in self.aps:
            if a.gain != "shaped":
                continue
            o2, t2, _ = a.pair_theta(self.K, self.J, self.c)
            self.certs.append((o2, t2, a.last_prof, a.rho_light[:, p.vsl]))
        self.ok2 = np.any([cc[0] for cc in self.certs], 0) if self.certs else np.zeros(len(self.K), bool)
        # F.13: the direct pair test (exact family) on the pairs no scan screens out; its bound enters the keys
        # as profile with theta = 1 and no single radii
        self.n_direct = 0
        for a in self.aps:
            miss = np.flatnonzero(~(ok | self.ok2))
            if not (a.gain == "shaped" and a.split == "exact" and a.direct) or not len(miss):
                continue
            okd, bd = a.pair_direct(self.K[miss], self.J[miss], self.c[miss])
            o3 = np.zeros(len(self.K), bool)
            o3[miss[okd]] = True
            prof = np.full((len(self.K), p.npq), np.nan)
            prof[miss[okd]] = bd[okd]
            self.certs.append((o3, np.ones(len(self.K)), prof, np.zeros((p.ne, p.npq))))
            self.ok2 |= o3
            self.n_direct += int(okd.sum())
        if self.qlim:                                    # G1 gate: only Q-consistent pairs keep a key
            from .qlim import QCheck
            ia = next(n for n, x in enumerate(self.aps) if x.split == "exact")
            a = self.aps[ia]
            okd, bd, T, B, Rr, YH, IO = a.pair_direct(self.K, self.J, self.c, full=True)
            qc = QCheck(a)
            qok, qlo_, qhi_ = qc.check(self.K, self.J, T, B, Rr, YH, IO, directional=True)
            qok &= okd
            self.n_qok = int(qok.sum())
            self._pre, self.qswitch_info = ({}, {}), []
            if qswitch:
                from .qlim import predicted_switch, screen_switched
                t1 = time.time()
                Wp = predicted_switch(qc, qlo_, qhi_)
                vlo_, vhi_, self.qswitch_info = screen_switched(self.case, apl[ia], self.K, self.J,
                                                                np.flatnonzero(okd & ~qok), Wp, qswitch_min)
                self._pre = (vlo_, vhi_)
                self.t_qswitch = time.time() - t1
            ok = ok & qok
            self.ok = ok
            self.certs = [(o2 & qok, t2, prof, rho) for o2, t2, prof, rho in self.certs]
            prof = np.full((len(self.K), p.npq), np.nan)
            prof[qok] = bd[qok]
            self.certs.append((qok, np.ones(len(self.K)), prof, np.zeros((p.ne, p.npq))))
            self.ok2 = np.any([cc[0] for cc in self.certs], 0)
        # pihat_o: the largest cross term pi[o, x] over the C4 pairs containing o (entries of pi for
        # partners outside the pair set, e.g. bridges, are NaN and never needed)
        pk, pj = ap.pos[self.K[ok]], ap.pos[self.J[ok]]
        self.pihat = np.zeros(p.ne)
        np.maximum.at(self.pihat, self.K[ok], ap.pi[pk, pj])
        np.maximum.at(self.pihat, self.J[ok], ap.pi[pj, pk])
        assert np.isfinite(self.pihat).all(), "a C4 pair has a non-finite cross term"
        self.pihat_max = float(self.pihat.max())
        cand = ok & (self.c <= eps)
        self.theta_cap = float(np.quantile(theta[cand], theta_q)) if cand.any() else 0.0
        self.weak = cand & (theta <= self.theta_cap)
        self.capped = (ok | self.ok2) & ~self.weak
        self.uncapped = ~(ok | self.ok2)
        self.t_pairs = time.time() - t0

        self.index = {(int(k), int(j)): i for i, (k, j) in enumerate(zip(self.K, self.J))}
        self.lo = np.full((len(self.K), len(self.pq)), np.nan)        # enclosed |V| interval (PQ order)
        self.hi = np.full((len(self.K), len(self.pq)), np.nan)
        self.evaluated = np.zeros(len(self.K), bool)
        self.tier = np.full(len(self.K), -2)                           # -2 not evaluated, -1 not enclosed
        self.t_eval = 0.0
        self._cim_pq = np.array([int(np.flatnonzero(self.cm.nsb == b)[0]) for b in self.pq])
        self.pre = np.zeros(len(self.K), bool)                         # F.15: enclosed a priori (switched base)
        for i, lo_ in getattr(self, "_pre", ({}, {}))[0].items():
            self.lo[i], self.hi[i] = lo_[self.pq], self._pre[1][i][self.pq]
            self.evaluated[i] = self.pre[i] = True
            self.tier[i] = 2

    # ------------------------------------------------------------------ the direct pipeline (H.12)
    DIRECT = dict(APRIORI[1], form="vdiff")

    def _init_direct(self, lam, name, K, J, vlo, vhi, rigorous, elements, ratings=None):
        from .ac import ACCase
        t0 = time.time()
        self.qlim, self.lam, self.name, self.eps = False, lam, name, 0.0
        self.case = ACCase(lam, name=name)
        self._elements = elements
        self.p = Polar(c=self.case, rigorous=rigorous, elements=elements)
        self._cm = None
        self.ap = APriori(self.p, **self.DIRECT)
        self.aps = [self.ap]
        if K is None and elements is not None:
            from ..common.zones import Sections
            K, J = Sections(self.case, elements).pairs()
        elif K is None:
            from ..linear.search import setup
            c = setup(name)
            K, J = c["K"][~c["island"]], c["J"][~c["island"]]
        self.K, self.J = np.asarray(K, int), np.asarray(J, int)
        self.dead = {}
        if elements is not None:
            for i, (k, j) in enumerate(zip(self.K, self.J)):
                d = self.p.outage([int(k), int(j)])[1]
                if d:
                    self.dead[i] = d
        if vlo is None:
            from .acadjust import ac_vband
            vlo, vhi = ac_vband(name)
        self.vlo, self.vhi = np.asarray(vlo, float), np.asarray(vhi, float)
        p = self.p
        self.pq = p.pq
        self.v0 = p.vm[p.pq]
        self.t_setup = time.time() - t0
        # keys: the direct test's interval for every PQ voltage (and branch flow) of every proved pair
        t0 = time.time()
        n, nq = len(self.K), len(self.pq)
        if self.thermal:
            self._flow_setup(name, ratings)
        ncol = nq + (self.case.nl if self.thermal else 0)
        self.key_hi, self.key_lo = np.empty((n, ncol)), np.empty((n, nq))
        ok = np.zeros(n, bool)
        for a in range(0, n, 4000):                     # chunks: the full output is n x nc per array
            s_ = slice(a, min(n, a + 4000))
            o, bound, _, _, Rb, YH, IO = self.ap.pair_direct(self.K[s_], self.J[s_], full=True)
            cen = self.v0[None] + YH[:, p.vsl]
            rad = np.where(o[:, None], IO[:, p.vsl] + bound, np.inf)
            self.key_hi[s_, :nq], self.key_lo[s_] = up(cen + rad, 1), -up(-(cen - rad), 1)
            if self.thermal:
                fk = self._flow_keys(self.K[s_], self.J[s_], YH, IO + Rb)
                self.key_hi[s_, nq:] = np.where(o[:, None], fk, np.inf)
            ok[s_] = o
        if self.custom:                                 # H.14: no key for a pair the zone bounds do not model
            cu = np.array(sorted(self.custom), int)
            ok[cu] = False
            self.key_hi[cu], self.key_lo[cu] = np.inf, -np.inf
            for i in cu:
                self.dead.pop(int(i), None)
        self.n_direct = int(ok.sum())
        self.weak = np.zeros(n, bool)
        self.capped = ok.copy()
        self.uncapped = ~ok
        self.theta_cap = 0.0
        self.t_pairs = time.time() - t0
        self.lo = np.full((n, ncol), np.nan)
        self.hi = np.full((n, ncol), np.nan)
        self.evaluated = np.zeros(n, bool)
        self.tier = np.full(n, -2)
        self.pre = np.zeros(n, bool)
        self.t_eval = 0.0
        self.t_newton = self.t_post = self.t_fallback = 0.0
        self.n_newton = self.n_fallback = 0


    # ------------------------------------------------------------------ thermal criteria (H.13)
    def _flow_setup(self, name, ratings):
        from .acadjust import ac_ratings
        c, p = self.case, self.p
        self.ratings = ac_ratings(name) if ratings is None else np.asarray(ratings, float)
        _, Yf, Yt = c.ybus(())
        self._Yf, self._Yt = sp.csr_matrix(Yf), sp.csr_matrix(Yt)
        f, t = np.asarray(c.f), np.asarray(c.t)
        b = np.arange(c.nl)
        g = lambda M, col: np.asarray(M[b, col]).ravel()  # noqa: E731
        self._yff, self._yft, self._ytf, self._ytt = g(Yf, f), g(Yf, t), g(Yt, f), g(Yt, t)
        self._f, self._t = f, t
        self._pqpos = -np.ones(c.nb, int)
        self._pqpos[p.pq] = np.arange(len(p.pq))
        self._th0, self._vm0 = p.th.copy(), p.vm.copy()

    def _out_branches(self, K, J):
        return [self.p.outage([int(k), int(j)])[0] for k, j in zip(K, J)]

    def _flow_keys(self, K, J, YH, RY):
        """Upper bounds on ``max(|S_from|, |S_to|)`` of every branch, given ``|y - YH| <= RY`` on the edge
        coordinates (angle differences, PQ magnitudes, magnitude differences); Proposition F of the J3 paper.

        Branch ``f -> t`` with model stamps ``y_ff, y_ft, y_tf, y_tt`` (the doubles of ``Yf``, ``Yt``, exact model
        data, :func:`rounding.model_stamps`), ``a = |V_f|``, ``b = |V_t|``, ``delta = theta_f - theta_t``, ``d = a - b``:
        ``|S_f| = a |z_f|`` with ``z_f = y_ff a + y_ft b e^{-j delta}``. Around floating-point centres ``a^, b^,
        delta^`` with radii ``r_a, r_b, r_delta`` (rounding of the centres included) and ``e^ = e^{-j delta^}``,
        ``|e^{-j delta} - e^| <= m = min(r_delta, 2)`` and

            |z_f| <= |y_ff a^ + y_ft b^ e^| + min(D1, D2),
            D1 = |y_ff| r_a + |y_ft| (r_b + b^ m),
            D2 = |y_ff + y_ft e^| r_a + |y_ft| (m (a^ + r_a) + r_d + |a^ - b^| m),

        with ``r_d`` a bound on ``|d - (a^ - b^)|``. ``D2`` writes ``z_f = (y_ff + y_ft e^{-j delta}) a - y_ft
        e^{-j delta} d`` and keeps the cancellation ``y_ff ~ -y_ft`` that ``D1`` loses. ``S_t`` alike with the roles of
        the ends exchanged. Rounding: the two moduli, which are computed with cancellation, get an absolute
        error term (cos and sin within ``8u`` of the exact values, as in :func:`polar._max_abs_trig`; complex
        products and sums within ``gamma_8`` of the sum of the absolute terms); every other quantity is a sum of
        products of nonnegative numbers and is inflated by :func:`rounding.up`. A branch in the outage carries
        no flow (key 0)."""
        u = UNIT
        g = gamma
        nl = self.case.nl
        p = self.p
        f, t = self._f, self._t
        th0f, th0t = self._th0[f][None], self._th0[t][None]
        yd = YH[:, :nl]
        dc = (th0f - th0t) + yd                                      # centre delta^, a double
        rdel = up(RY[:, :nl] + g(2) * (np.abs(th0f) + np.abs(th0t) + np.abs(yd)), 4)
        m = np.minimum(rdel, 2.0)

        def mag(bus):
            pos = self._pqpos[bus]
            has = (pos >= 0)[None]
            v0 = self._vm0[bus][None]
            yv = np.where(has, YH[:, nl + np.maximum(pos, 0)], 0.0)
            vc = v0 + yv                                             # exact (= v0) at PV and reference buses
            rv = np.where(has, up(RY[:, nl + np.maximum(pos, 0)] + g(1) * (np.abs(v0) + np.abs(yv)), 3), 0.0)
            return vc, rv
        a, ra = mag(f)
        b, rb = mag(t)
        # |d - (a^ - b^)| <= RY_d + |d0 + YH_d - a^ + b^| (the coordinate is d - d0, d0 = vm0_f - vm0_t), or ra + rb
        v0f, v0t = self._vm0[f][None], self._vm0[t][None]
        ydd = YH[:, p.dsl]
        w = (((v0f - v0t) + ydd) - a) + b
        werr = g(4) * (np.abs(v0f) + np.abs(v0t) + np.abs(ydd) + np.abs(a) + np.abs(b))
        rdd = np.minimum(up(RY[:, p.dsl] + np.abs(w) + werr, 4), up(ra + rb, 1))
        dab = np.abs(a - b) * (1 + u)                                # |a^ - b^| rounded up
        ef, et = np.cos(dc) - 1j * np.sin(dc), np.cos(dc) + 1j * np.sin(dc)
        E = 12 * u                                                   # |e^ - fl(e^)| <= sqrt(2) 8u

        def modulus(z, absterms):
            """Upper bound on the exact modulus of a value computed as ``z`` from terms of absolute size ``absterms``."""
            return np.abs(z) * (1 + g(2)) + absterms

        Ayff, Ayft, Aytf, Aytt = (np.abs(v) for v in (self._yff, self._yft, self._ytf, self._ytt))
        zf = modulus(self._yff * a + self._yft * b * ef, g(8) * (Ayff * a + Ayft * b) + E * Ayft * b)
        zt = modulus(self._ytt * b + self._ytf * a * et, g(8) * (Aytt * b + Aytf * a) + E * Aytf * a)
        cf = modulus(self._yff + self._yft * ef, g(8) * (Ayff + Ayft) + E * Ayft)
        ct = modulus(self._ytt + self._ytf * et, g(8) * (Aytt + Aytf) + E * Aytf)
        sep_f = Ayff * ra + Ayft * (rb + b * m)
        sep_t = Aytt * rb + Aytf * (ra + a * m)
        dif_f = cf * ra + Ayft * (m * (a + ra) + rdd + dab * m)
        dif_t = ct * rb + Aytf * (m * (b + rb) + rdd + dab * m)
        Sf = (a + ra) * (zf + np.minimum(sep_f, dif_f))
        St = (b + rb) * (zt + np.minimum(sep_t, dif_t))
        key = up(np.maximum(Sf, St), 16)
        for i, br in enumerate(self._out_branches(K, J)):
            key[i, list(br)] = 0.0
        return key

    def flows(self, x, out=()):
        """``max(|S_from|, |S_to|)`` per branch at the Polar state ``x`` (0 on the branches ``out``)."""
        th, vm = self.p.full(x)
        V = vm * np.exp(1j * th)
        F = np.maximum(np.abs(V[self._f] * np.conj(self._Yf @ V)), np.abs(V[self._t] * np.conj(self._Yt @ V)))
        F[list(out)] = 0.0
        return F

    @property
    def cm(self):
        """The current-injection model of the fallback tiers (built on first use in the direct pipeline)."""
        if self.pipeline == "partf":
            return self._cm
        if self._cm is None:
            self._cm = CIM(c=self.case, rigorous=self.rigorous, elements=self._elements)
            self._cim_pq = np.array([int(np.flatnonzero(self._cm.nsb == b)[0]) for b in self.pq])
        return self._cm

    @cm.setter
    def cm(self, v):
        self._cm = v

    def _evaluate_direct(self, idx):
        """Newton, then the post-solve proof; the CIM for the pairs where either fails."""
        p = self.p
        if self.custom:                                 # H.14: their own Newton (the brute-force standard)
            cu = np.array([i for i in idx if int(i) in self.custom], int)
            idx = np.array([i for i in idx if int(i) not in self.custom], int)
            t0 = time.time()
            for i in cu:
                ok, vm, fl = self.custom[int(i)]()
                row = vm[self.pq] if not self.thermal else np.r_[vm[self.pq], fl]
                self.lo[i] = row if ok else -np.inf
                self.hi[i] = row if ok else np.inf
                self.tier[i] = 5 if ok else -1
                self.evaluated[i] = True
            self.t_newton += time.time() - t0
            self.n_newton += len(cu)
            if not len(idx):
                return
        X = np.empty((len(idx), p.nvar))
        conv = np.zeros(len(idx), bool)
        t0 = time.time()
        for q, i in enumerate(idx):
            X[q], conv[q], _ = p.newton_outage([int(self.K[i]), int(self.J[i])], tol=1e-11)
        self.t_newton += time.time() - t0
        self.n_newton += len(idx)
        if self.evaluation == "newton":                 # the brute-force standard: Newton's value as it stands
            vm = np.stack([p.full(x)[1][p.pq] for x in X])
            if self.thermal:
                outs = self._out_branches(self.K[idx], self.J[idx])
                vm = np.concatenate([vm, np.stack([self.flows(x, o) for x, o in zip(X, outs)])], 1)
            self.lo[idx] = np.where(conv[:, None], vm, -np.inf)
            self.hi[idx] = np.where(conv[:, None], vm, np.inf)
            self.tier[idx] = np.where(conv, 5, -1)
            self.evaluated[idx] = True
            return
        okp = np.zeros(len(idx), bool)
        t0 = time.time()
        if conv.any():
            c_ = np.flatnonzero(conv)
            o, rho = self.ap.pair_post(self.K[idx[c_]], self.J[idx[c_]], X[c_])
            okp[c_[o]] = True
            vm = np.stack([p.full(x)[1][p.pq] for x in X[c_[o]]]) if o.any() else np.zeros((0, len(self.pq)))
            ii = idx[c_[o]]
            self.lo[ii] = -up(-(vm - rho[o]), 1)
            self.hi[ii] = up(vm + rho[o], 1)
            self.tier[ii] = 4
            self.evaluated[ii] = True
        self.t_post += time.time() - t0
        rest = idx[~okp]
        self.n_fallback += len(rest)
        t0 = time.time()
        if len(rest):
            # fallback: the CIM's Newton tier (Theorem C2' at its own Newton solution, one dense factorization), then
            # every CIM tier for what it leaves
            cm = self.cm
            ok, Xc, rho = cm.enclose_newton(self.K[rest], self.J[rest])
            tier = np.full(len(rest), 3)
            if not ok.all():
                m = np.flatnonzero(~ok)
                o2, t2, X2, r2, _ = cm.enclose_tiers(self.K[rest[m]], self.J[rest[m]])
                ok[m], tier[m], Xc[m], rho[m] = o2, t2, X2, r2
            vm = np.stack([cm.vm(x) for x in Xc])[:, cm.nsb][:, self._cim_pq]
            r = rho[:, :cm.nv][:, self._cim_pq]
            lo, hi = vm - r, vm + r
            lo[~ok], hi[~ok] = -np.inf, np.inf
            self.lo[rest], self.hi[rest] = lo, hi
            self.tier[rest] = np.where(ok, tier, -1)
            self.evaluated[rest] = True
        self.t_fallback += time.time() - t0

    # ------------------------------------------------------------------ evaluations
    def evaluate(self, idx):
        """Enclosed voltage intervals for the pairs ``idx`` (tiered enclosure, cached)."""
        idx = np.asarray([i for i in np.atleast_1d(idx) if not self.evaluated[i]], int)
        if not len(idx):
            return
        t0 = time.time()
        if self.pipeline == "direct":
            self._evaluate_direct(idx)
            self.t_eval += time.time() - t0
            return
        if self.qlim:
            from .qlim import evaluate_limited
            x0 = self.case.x_of(self.case.V0)
            for i in idx:
                r = evaluate_limited(self.case, (int(self.K[i]), int(self.J[i])), x0)
                if r["ok"]:
                    self.lo[i] = r["vm"][self.pq] - r["rad"][self.pq]
                    self.hi[i] = r["vm"][self.pq] + r["rad"][self.pq]
                    self.tier[i] = 0
                else:
                    self.lo[i], self.hi[i] = -np.inf, np.inf
                    self.tier[i] = -1
                self.evaluated[i] = True
            self.t_eval += time.time() - t0
            return
        ok, tier, X, rho, _ = self.cm.enclose_tiers(self.K[idx], self.J[idx])
        vm = np.stack([self.cm.vm(x) for x in X])[:, self.cm.nsb][:, self._cim_pq]
        r = rho[:, :self.cm.nv][:, self._cim_pq]
        lo, hi = vm - r, vm + r
        lo[~ok], hi[~ok] = -np.inf, np.inf
        self.lo[idx], self.hi[idx] = lo, hi
        self.tier[idx] = np.where(ok, tier, -1)
        self.evaluated[idx] = True
        self.t_eval += time.time() - t0

    def keys_capped(self, i_bus, s, idx):
        """Per-pair keys (upper bounds on ``s v^AC``) for C4 pairs ``idx`` at PQ bus ``i_bus``."""
        if self.pipeline == "direct":
            return self.key_hi[idx, i_bus] if s > 0 else -self.key_lo[idx, i_bus]
        k, j = self.K[idx], self.J[idx]
        zk, zj = self.zeta[k, i_bus], self.zeta[j, i_bus]
        base = (s * self.v0[i_bus] + s * (self.dv[k, i_bus] + self.dv[j, i_bus])
                + self.derr[k, i_bus] + self.derr[j, i_bus] + np.hypot(zk, zj) * self.pib[idx])
        key = np.where(self.ok[idx], base + self.rho[k, i_bus] + self.rho[j, i_bus] + self.theta[idx] * (zk + zj),
                       np.inf)
        for o2, t2, prof, rho in self.certs:             # per-pair tests: theta d at this bus
            k2 = np.where(o2[idx], base + rho[k, i_bus] + rho[j, i_bus] + t2[idx] * prof[idx, i_bus], np.inf)
            key = np.minimum(key, k2)
        return key

    def scores(self, i_bus, s):
        """Weak scores ``W_o`` of the self-screening elements at PQ bus ``i_bus``."""
        if self.pipeline == "direct":
            return np.zeros(0, int), np.zeros(0)
        el = np.flatnonzero(self.light)
        W = (s * self.dv[el, i_bus] + self.derr[el, i_bus] + self.rho[el, i_bus]
             + self.zeta[el, i_bus] * (self.theta_cap + (self.pihat[el] + self.pihat_max) / (1 - self.eps)))
        return el, W

    # ------------------------------------------------------------------ one criterion
    def search(self, i_bus, s, batch=32, tie_tol=0.0):
        """One criterion. ``tie_tol``: pairs within this of the best value count as ties (and the
        search continues until no unevaluated pair can be one). 0 is exact."""
        nq = len(self.pq)
        if i_bus < nq:
            bus = int(self.pq[i_bus])
            R = s * (self.vhi[bus] if s > 0 else self.vlo[bus])
        else:                                           # thermal criterion of branch i_bus - nq (H.13)
            assert s == 1
            bus = i_bus - nq
            R = float(self.ratings[bus])
        val_lo = lambda i: s * (self.hi[i, i_bus] if s < 0 else self.lo[i, i_bus])  # noqa: E731
        val_hi = lambda i: s * (self.lo[i, i_bus] if s < 0 else self.hi[i, i_bus])  # noqa: E731

        unc = np.flatnonzero(self.uncapped)
        self.evaluate(unc)                              # no-op once run() has evaluated them
        L = -np.inf
        arg = None
        if len(unc):
            vl = np.array([val_lo(i) for i in unc])
            assert not np.isnan(vl).any()
            b = int(np.argmax(vl))
            L, arg = float(vl[b]), int(unc[b])
        cap = np.flatnonzero(self.capped)
        ck = self.keys_capped(i_bus, s, cap)
        o = np.argsort(-ck)
        cap, ck = cap[o], ck[o]
        el, W = self.scores(i_bus, s)
        o = np.argsort(-W)
        el, W = el[o], W[o]
        base = s * self.v0[i_bus] if i_bus < nq else 0.0
        weak = _pair_sum(W)
        nxt = next(weak, None)
        ci = 0
        res = CriterionResult(bus=bus, s=s, limit=R, status="", lower=L, upper=-np.inf, argbest=None,
                              kind="voltage" if i_bus < nq else "flow")
        pending: list[int] = []
        while True:
            wb = base + nxt[2] if nxt is not None else -np.inf
            sb = ck[ci] if ci < len(ck) else -np.inf
            top = max(wb, sb)
            if top <= max(L - tie_tol, R):
                res.upper = top
                break
            if sb >= wb:
                i = int(cap[ci])
                ci += 1
                res.n_capped += 1
            else:
                a, b_, _ = nxt
                nxt = next(weak, None)
                k, j = int(el[a]), int(el[b_])
                i = self.index.get((min(k, j), max(k, j)))
                if i is None or not self.weak[i]:
                    continue
                res.n_weak += 1
            if not self.evaluated[i]:
                pending.append(i)
                if len(pending) < batch and (nxt is not None or ci < len(ck)):
                    continue                    # batch evaluations; L only grows, so this is safe
                self.evaluate(pending)
                for q in pending:
                    v = val_lo(q)
                    if v > L:
                        L, arg = v, q
                pending = []
            else:
                v = val_lo(i)
                if v > L:
                    L, arg = v, i
        if pending:
            self.evaluate(pending)
            for q in pending:
                v = val_lo(q)
                if v > L:
                    L, arg = v, q
        res.lower = L
        ev = np.flatnonzero(self.evaluated & ((self.tier >= 0) | (self.uncertified == "tie")))
        his = np.array([val_hi(i) for i in ev])
        res.upper = max(res.upper, float(his.max()) if len(his) else -np.inf)
        res.argbest = (int(self.K[arg]), int(self.J[arg])) if arg is not None else None
        if L > R:
            res.status = "violated"
            res.ties = [(int(self.K[i]), int(self.J[i])) for i in ev[his >= L - tie_tol]]
        elif res.upper <= R:
            res.status = "secure"
        else:
            res.status = "undecided"
        return res

    def run(self, buses=None, tie_tol=0.0):
        """Every PQ-bus criterion (both directions). The uncapped pairs are evaluated first."""
        self.evaluate(np.flatnonzero(self.uncapped))
        out = {}
        for i in range(len(self.pq)) if buses is None else buses:
            for s in (1, -1):
                out[(int(self.pq[i]), s)] = self.search(i, s, tie_tol=tie_tol)
        if getattr(self, "thermal", False):              # H.13: one criterion per branch, keyed ("flow", branch)
            nq = len(self.pq)
            for m in range(self.case.nl):
                out[("flow", m)] = self.search(nq + m, 1, tie_tol=tie_tol)
        return out

    @property
    def flagged(self):
        """Evaluated pairs without an enclosed AC solution."""
        return [(int(self.K[i]), int(self.J[i])) for i in np.flatnonzero(self.tier == -1)]

    def counts(self):
        tiers = {int(t): int((self.tier == t).sum()) for t in np.unique(self.tier[self.evaluated])}
        extra = dict(pipeline=self.pipeline)
        if self.pipeline == "direct":
            extra.update(evaluation=self.evaluation, direct_proved=self.n_direct, newton_solves=self.n_newton,
                         newton_seconds=round(self.t_newton, 2), post_seconds=round(self.t_post, 2),
                         fallback_pairs=self.n_fallback, fallback_seconds=round(self.t_fallback, 2))
        return dict(extra, pairs=len(self.K), weak=int(self.weak.sum()), capped=int(self.capped.sum()),
                    uncapped=int(self.uncapped.sum()), evaluated=int((self.evaluated & ~self.pre).sum()),
                    prescreened=int(self.pre.sum()),
                    tiers=tiers, theta_cap=self.theta_cap, eps=self.eps,
                    seconds=dict(setup=round(self.t_setup, 2), pairs=round(self.t_pairs, 2),
                                 evaluations=round(self.t_eval, 2)))


def brute_force_voltage(Vm, K, J, pq, vlo, vhi, tol=1e-6):
    """Reference from stored AC solutions ``Vm[pair, bus]`` (NaN: no solution).

    Returns ``{(bus, s): (value, argbest, ties)}`` for the violated criteria, the pairs without
    a solution, and the *borderline* criteria whose worst value is within ``tol`` of the limit
    (the stored solutions are float32, so these cannot be decided from the reference).
    """
    has = ~np.isnan(Vm).any(1)
    out, border = {}, set()
    for b in pq:
        for s in (1, -1):
            v = s * Vm[has, b]
            R = s * (vhi[b] if s > 0 else vlo[b])
            i = int(np.argmax(v))
            if abs(v[i] - R) <= tol:
                border.add((int(b), s))
            if v[i] > R:
                ties = np.flatnonzero(v >= v[i] - tol)
                idx = np.flatnonzero(has)
                out[(int(b), s)] = (float(v[i]), (int(K[idx[i]]), int(J[idx[i]])),
                                    [(int(K[idx[t]]), int(J[idx[t]])) for t in ties])
    return out, [(int(k), int(j)) for k, j in zip(K[~has], J[~has])], border
