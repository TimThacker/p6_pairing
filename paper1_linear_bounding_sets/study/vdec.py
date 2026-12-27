"""Decoupled linear voltage model for P6 voltage pairs (Section V-A of the paper)
and its a priori interaction bound (Proposition 'Voltage pairs').

Model: B'' is the symmetric part of -Im(Ybus) on the PQ buses, Z = B''^{-1}.
Branch o contributes w_o a_o a_o^T with w_o = -Im(1/z_o), a_o = e_f/tau_o - e_t
(restricted to PQ buses).  Its outage removes this series term (line charging and
shunts are retained) and injects g_o = Q^f_o/V_f e_f + Q^t_o/V_t e_t, the base
reactive power drawn by the branch:
    dV^O = (B'' - V_O V_O^T)^{-1} sum_{o in O} g_o ,   v_o = sqrt(w_o) a_o.
Limits are absolute (V_min = 0.95, V_max = 1.05 p.u.); criteria violated in the
base case are excluded.  Usage: python3 vdec.py <case> <lams> [eps_list]
"""
import heapq, json, sys, time
import numpy as np
from vmodel import load_net
from study import setup
from run_all_lib import min_hitting_set


class VModel:
    def __init__(self, name, lam, E):
        from pandapower.pypower.makeYbus import makeYbus
        net = load_net(name, lam)
        ppc = net._ppc; base = ppc["baseMVA"]
        bus, br = ppc["bus"], ppc["branch"]
        br = br[br[:, 10].real > 0]
        Y, _, _ = makeYbus(base, bus, br)
        nb = bus.shape[0]
        self.pq = np.where(bus[:, 1].real == 1)[0]
        pos = -np.ones(nb, int); pos[self.pq] = np.arange(len(self.pq))
        Bm = -np.asarray(Y.imag.todense())[np.ix_(self.pq, self.pq)]
        Bpp = 0.5 * (Bm + Bm.T)
        Z = np.linalg.inv(Bpp)
        self.E = np.asarray(E)
        f = br[:, 0].real.astype(int); t = br[:, 1].real.astype(int)
        r, x = br[:, 2].real, br[:, 3].real
        tap = br[:, 8].real.copy(); tap[tap == 0] = 1.0
        w = x / (r ** 2 + x ** 2)
        Vm = bus[:, 7].real
        self.V0 = Vm[self.pq]
        npq = len(self.pq); nl = br.shape[0]; nE = len(self.E)
        # downdate vectors v_o and injections g_o for every in-service branch
        Vfull = np.zeros((npq, nl)); Gfull = np.zeros((npq, nl))
        for o in range(nl):
            sw = np.sqrt(max(w[o], 0.0))
            if pos[f[o]] >= 0:
                Vfull[pos[f[o]], o] += sw / tap[o]
                Gfull[pos[f[o]], o] += br[o, 14].real / base / Vm[f[o]]
            if pos[t[o]] >= 0:
                Vfull[pos[t[o]], o] -= sw
                Gfull[pos[t[o]], o] += br[o, 16].real / base / Vm[t[o]]
        Vmat, G = Vfull[:, self.E], Gfull[:, self.E]
        self.Bpp, self.Z, self.Vmat, self.G_E = Bpp, Z, Vmat, G
        # full-branch arrays (used by v_coupling_test.py)
        self.net, self.nl, self.nb, self.f, self.t = net, nl, nb, f, t
        self.B, self.Vm, self.G = Bpp, Vfull, Gfull
        self.ZV = Z @ Vmat                      # npq x nE
        self.ZG = Z @ G                         # npq x nE
        self.QV = np.eye(nE) - Vmat.T @ self.ZV  # Q^V
        self.HV = Vmat.T @ self.ZG              # HV[o', o] = v_o'^T Z g_o
        q = np.diag(self.QV)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.single = self.ZG + self.ZV * (np.diag(self.HV) / q)[None, :]

    def direct(self, O):
        idx = [int(np.where(self.E == o)[0][0]) for o in O]
        Vo = self.Vmat[:, idx]
        return np.linalg.solve(self.Bpp - Vo @ Vo.T, self.G_E[:, idx].sum(1))


class VSetup:
    def __init__(self, m, tol=1e-6, island=None):
        self.m = m; nE = len(m.E)
        QV, HV = m.QV, m.HV
        q = np.diag(QV).copy(); self.q = q
        sq = np.sqrt(np.maximum(q, 1e-300))
        self.gam = m.ZV / sq[None, :]                 # gamma_io
        self.gbar = np.abs(self.gam).max(axis=1)
        self.eta = HV / sq[:, None]                    # eta_{o'o}
        self.etabar = np.abs(self.eta).max(axis=0)
        iu, ju = np.triu_indices(nE, 1)
        a, b, c_ = q[iu], QV[iu, ju], q[ju]
        det = a * c_ - b * b
        self.collapse = (det <= tol) | (a <= tol) | (c_ <= tol)
        self.island = np.zeros(len(iu), bool) if island is None else np.asarray(island, bool)
        self.collapse &= ~self.island
        ok = ~self.collapse & ~self.island
        self.ok = ok
        self.iu, self.ju = iu, ju
        self.K, self.J = iu[ok], ju[ok]                # indices into E
        K, J = self.K, self.J
        a, b, c_ = q[K], QV[K, J], q[J]
        self.cos = b / np.sqrt(a * c_)
        # x_O = (Q^V_OO)^{-1} V_O^T Z g_O
        h1 = HV[K, K] + HV[K, J]; h2 = HV[J, K] + HV[J, J]
        det = a * c_ - b * b
        self.x1 = (c_ * h1 - b * h2) / det
        self.x2 = (a * h2 - b * h1) / det
        ekj = self.eta[K, J]; ejk = self.eta[J, K]
        n1 = np.hypot(self.eta[K, K] + ekj, self.eta[J, J] + ejk)
        ac = np.abs(self.cos)
        self.Kp = np.sqrt(2) * ac / (1 - ac) * n1 + np.abs(ekj) + np.abs(ejk)
        self.ekj, self.ejk, self.ac = ekj, ejk, ac

    def pair_dV(self, i):
        m, K, J = self.m, self.K, self.J
        return m.ZG[i, K] + m.ZG[i, J] + m.ZV[i, K] * self.x1 + m.ZV[i, J] * self.x2


def brute(vs, lims=(0.95, 1.05)):
    m = vs.m; out = {}; viol_pairs = np.zeros(len(vs.K), bool)
    for i in range(len(m.pq)):
        dv = vs.pair_dV(i)
        for s, T in ((-1, m.V0[i] - lims[0]), (1, lims[1] - m.V0[i])):
            v = s * dv; k = int(np.argmax(v)); vmax = float(v[k])
            ties = np.where(v >= vmax - 1e-9 * max(1.0, abs(vmax)))[0][:20000]
            out[(i, s)] = (vmax, T, [(int(vs.K[t]), int(vs.J[t])) for t in ties])
            if T >= 0: viol_pairs |= v > T + 1e-12
    return out, int(viol_pairs.sum())


class VSearcher:
    def __init__(self, vs, eps):
        self.vs, self.eps = vs, eps
        self.rho = np.sqrt(2) * np.sqrt(1 + eps ** 2) * eps / (1 - eps) + eps
        eb = vs.etabar
        weak = (vs.ac <= eps) & (np.abs(vs.ejk) <= eps * eb[vs.K]) & (np.abs(vs.ekj) <= eps * eb[vs.J])
        self.sidx = np.where(~weak)[0]
        self.strong_set = set(zip(vs.K[self.sidx].tolist(), vs.J[self.sidx].tolist()))
        nE = len(vs.m.E)
        cK, cJ = vs.iu, vs.ju
        cm = vs.collapse | vs.island
        self.collapse_set = set(zip(cK[cm].tolist(), cJ[cm].tolist()))
        self.pidx = {p: n for n, p in enumerate(zip(vs.K.tolist(), vs.J.tolist()))}
        self.n_strong = len(self.sidx); self.bound_work = 0

    def value(self, i, n):
        vs, m = self.vs, self.vs.m
        k, j = vs.K[n], vs.J[n]
        return m.ZG[i, k] + m.ZG[i, j] + m.ZV[i, k] * vs.x1[n] + m.ZV[i, j] * vs.x2[n]

    def search(self, i, s, T):
        vs, m = self.vs, self.vs.m
        nE = len(m.E)
        single = s * m.single[i]
        w = single + vs.gbar[i] * self.rho * vs.etabar
        order = np.argsort(-w); ws = w[order]
        sid = self.sidx
        caps = s * (m.single[i, vs.K[sid]] + m.single[i, vs.J[sid]]) + vs.gbar[i] * vs.Kp[sid]
        so = np.argsort(-caps); caps = caps[so]; sid = sid[so]
        self.bound_work += nE + len(caps)
        heap = [(-(ws[0] + ws[1]), 0, 1)]; seen = {(0, 1)}
        L, arg = -np.inf, None; nw = ns = 0; si = 0
        while True:
            wb = -heap[0][0] if heap else -np.inf
            sb = caps[si] if si < len(caps) else -np.inf
            if max(wb, sb) <= max(L, T):
                break
            if sb >= wb:
                n = int(sid[si]); si += 1; ns += 1
            else:
                _, a, b = heapq.heappop(heap)
                for (x, y) in ((a, b + 1), (a + 1, b)):
                    if x < y < nE and (x, y) not in seen:
                        seen.add((x, y)); heapq.heappush(heap, (-(ws[x] + ws[y]), x, y))
                k, j = sorted((int(order[a]), int(order[b])))
                if (k, j) in self.strong_set or (k, j) in self.collapse_set:
                    continue
                n = self.pidx[(k, j)]; nw += 1
            v = s * self.value(i, n)
            if v > L:
                L, arg = v, (int(vs.K[n]), int(vs.J[n]))
        return L, arg, nw, ns


if __name__ == "__main__":
    name = sys.argv[1]; lams = [float(x) for x in sys.argv[2].split(",")]
    epss = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.02]
    tag = name.split("/")[-1].replace(".m", "")
    d = setup(name, native=0 if name.endswith(".m") else None)
    res = dict(name=tag, runs=[])
    for lam in lams:
        t0 = time.time(); m = VModel(name, lam, E=d["E"]); vs = VSetup(m, island=d["island"]); tpre = time.time() - t0
        # check the pair formula and the interaction bound
        rng = np.random.default_rng(0); worst = -np.inf
        for i in rng.choice(len(m.pq), size=min(30, len(m.pq)), replace=False):
            dv = vs.pair_dV(i)
            inter = np.abs(dv - m.single[i, vs.K] - m.single[i, vs.J])
            worst = max(worst, float(np.max(inter - vs.gbar[i] * vs.Kp)))
        n = int(rng.integers(len(vs.K)))
        derr = float(np.abs(m.direct((m.E[vs.K[n]], m.E[vs.J[n]])) -
                            np.array([vs.pair_dV(i)[n] for i in range(len(m.pq))])).max())
        tb = time.time(); bf, nviol = brute(vs); tb = time.time() - tb
        nbase = sum(1 for v in bf.values() if v[1] < 0)
        bf = {k: v for k, v in bf.items() if v[1] >= 0}
        vk = [k for k, v in bf.items() if v[0] > v[1] + 1e-12]
        smin = min_hitting_set([bf[k][2] for k in vk]) if vk else 0
        for eps in epss:
            S = VSearcher(vs, eps); ts = time.time(); out = {}; nw = ns = 0
            for (i, s), (val, T, ties) in bf.items():
                L, arg, a, b = S.search(i, s, T); nw += a; ns += b; out[(i, s)] = (L, arg)
            ts = time.time() - ts
            bad = 0
            for key, (val, T, ties) in bf.items():
                L = out[key][0]
                if val > T + 1e-12:
                    if abs(L - val) > 1e-9: bad += 1
                elif L > T + 1e-12: bad += 1
            row = dict(lam=lam, eps=eps, pq=len(m.pq), E=len(m.E), pairs=len(vs.K), collapse=int(vs.collapse.sum()),
                       island=int(vs.island.sum()), base_viol=int(np.sum(m.V0 < 0.95) + np.sum(m.V0 > 1.05)),
                       criteria=len(bf), base_violated_criteria=nbase, violated=len(vk), viol_pairs=nviol, S_min=smin,
                       S_search=len({out[k][1] for k in vk}), evals=nw + ns, evals_weak=nw, evals_strong=ns,
                       n_strong=S.n_strong, bound_work=S.bound_work, bf_evals=len(vs.K) * len(m.pq),
                       t_search=ts, t_brute=tb, t_pre=tpre, mismatches=bad, bound_violation=worst, direct_err=derr)
            print(tag, row, flush=True); res["runs"].append(row)
    json.dump(res, open(f"vres_dec_{tag}.json", "w"), indent=1)
