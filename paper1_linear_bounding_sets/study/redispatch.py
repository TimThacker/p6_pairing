"""SCRD-style redispatch between the first and second contingency (DC, case118).

For each first contingency k, solve
    min sum|u|  s.t.  u in U (ramp and unit limits, sum u = 0)
                      post-k and post-(k,j) thermal rows for every j
by constraint generation, and record the second contingencies that decide it:
the binding rows at the optimum (feasible k) or an irreducible infeasible
subsystem found by a deletion filter (infeasible k).
"""
import json, sys, time
import numpy as np
from scipy.optimize import linprog
from study import setup


def run(name="case118", lam=0.8, ramp=0.1, shed=False, shed_cost=1000.0):
    c = setup(name)
    D, H, R = c["D"], c["H"], c["R"]
    f0 = lam * c["f"]
    E = c["E"]
    nl = c["nl"]
    gb = c["gbus"]
    pg, pmax, pmin = lam * c["pg"], c["pmax"], c["pmin"]
    G = len(gb)
    lo = np.maximum(pmin - pg, -ramp * pmax)
    hi = np.minimum(pmax - pg, ramp * pmax)
    lb = np.where(c["pd"] > 0)[0] if shed else np.array([], int)
    L = len(lb)
    pdl = lam * c["pd"][lb]
    Hg = H[:, np.r_[gb, lb].astype(int)]
    NU = G + L
    out = []
    for k in E:
        fk = f0 + D[:, k] * f0[k]
        fk[k] = 0.0
        Hk = Hg + np.outer(D[:, k], Hg[k])
        Hk[k] = 0.0
        Js = np.array([j for j in E if j != k and 1 - D[k, j] * D[j, k] > 1e-9])
        den = 1 - D[k, Js] * D[Js, k]
        # post-(k,j) LODF of j on every m:  (d_mj + d_mk d_kj)/(1-kappa)
        Dk = (D[:, Js] + np.outer(D[:, k], D[k, Js])) / den[None, :]
        Dk[k, :] = 0.0
        Dk[Js, np.arange(len(Js))] = -1.0   # outaged j itself goes to zero

        def rows_at(u):
            g = fk + Hk @ u                       # post-k flows
            F = g[:, None] + Dk * g[Js][None, :]  # post-(k,j) flows, m x j
            F[Js, np.arange(len(Js))] = 0.0
            return g, F

        def row_coeff(m, jj, s):
            """coefficient vector and rhs of row s*(flow_m after k,u,Js[jj]) <= R_m"""
            if jj < 0:
                a = s * Hk[m]; b0 = s * fk[m]
            else:
                j = Js[jj]
                a = s * (Hk[m] + Dk[m, jj] * Hk[j]); b0 = s * (fk[m] + Dk[m, jj] * fk[j])
            return a, R[m] - b0

        def solve(W, phase1=False):
            if not W:
                return np.zeros(NU), True, None
            Aub = np.array([row_coeff(*w)[0] for w in W])
            bub = np.array([row_coeff(*w)[1] for w in W])
            nW = len(W)
            if not phase1:
                # variables u+ , u-
                cvec = np.r_[np.ones(2 * G), shed_cost * np.ones(L)]
                Ag, As = Aub[:, :G], Aub[:, G:]
                A = np.hstack([Ag, -Ag, As])
                Aeq = np.r_[np.ones(G), -np.ones(G), np.ones(L)][None, :]
                bnds = ([(0, max(h, 0)) for h in hi] + [(0, max(-l, 0)) for l in lo]
                        + [(0, p) for p in pdl])
                r = linprog(cvec, A_ub=A, b_ub=bub, A_eq=Aeq, b_eq=[0], bounds=bnds, method="highs")
                if r.status != 0:
                    return None, False, None
                u = np.r_[r.x[:G] - r.x[G:2 * G], r.x[2 * G:]]
                return u, True, r.ineqlin.marginals
            return None

        def feasible(W):
            u, ok, _ = solve(W)
            return ok

        def pair_feasible(jj):
            """Per-pair reading: does some u secure k followed by Js[jj] alone?"""
            Wp, u = [], np.zeros(NU)
            while True:
                g, F = rows_at(u)
                viol = []
                for s in (1, -1):
                    vg = s * g - R; vg[k] = -1
                    m = int(np.argmax(vg))
                    if vg[m] > 1e-9: viol.append((m, -1, s))
                    V = s * F[:, jj] - R; V[k] = -1; V[Js[jj]] = -1
                    m = int(np.argmax(V))
                    if V[m] > 1e-9: viol.append((m, jj, s))
                new = [w for w in viol if w not in Wp]
                if not viol:
                    return True
                if not new:
                    return False
                Wp += new
                u2, ok, _ = solve(Wp)
                if not ok:
                    return False
                u = u2

        # constraint generation
        W = []
        g, F = rows_at(np.zeros(NU))
        status = "pass0"
        u = np.zeros(NU)
        it = 0
        while True:
            g, F = rows_at(u)
            viol = []
            for s in (1, -1):
                vg = s * g - R
                vg[k] = -1
                m = int(np.argmax(vg))
                if vg[m] > 1e-9:
                    viol.append((vg[m], (m, -1, s)))
                V = s * F - R[:, None]
                V[k, :] = -1
                idx = np.argmax(V)
                m, jj = np.unravel_index(idx, V.shape)
                if V[m, jj] > 1e-9:
                    viol.append((V[m, jj], (int(m), int(jj), s)))
            if not viol:
                break
            if it == 0:
                status = "pass_rd"
            for _, w in viol:
                if w not in W:
                    W.append(w)
            it += 1
            u_new, ok, duals = solve(W)
            if not ok:
                status = "fail"
                break
            u = u_new
        rec = dict(k=int(k), status=status, rows=len(W), iters=it)
        if status == "pass_rd":
            _, _, duals = solve(W)
            tight = [W[i] for i in range(len(W)) if abs(duals[i]) > 1e-8]
            rec["witness_j"] = len({w[1] for w in tight if w[1] >= 0})
            rec["witness_rows"] = len(tight)
            rec["redispatch"] = float(np.sum(np.abs(u[:G])))
            rec["shed"] = float(np.sum(u[G:])) * c["base"]
        elif status == "fail":
            # deletion filter -> irreducible infeasible subsystem
            I = list(W)
            for w in list(I):
                trial = [x for x in I if x != w]
                if not feasible(trial):
                    I = trial
            rec["witness_j"] = len({w[1] for w in I if w[1] >= 0})
            rec["witness_rows"] = len(I)
            rec["iis_has_postk_row"] = any(w[1] < 0 for w in I)
            # per-pair test: is any single second contingency infeasible alone?
            js = sorted({w[1] for w in I if w[1] >= 0})
            single = []
            for jj in js:
                single.append(not pair_feasible(jj))
            rec["some_single_j_infeasible"] = bool(any(single)) if js else None
        out.append(rec)
    return dict(G=G, L=L, d=NU - 1, shed=shed, lam=lam, ramp=ramp, E=len(E), results=out)


if __name__ == "__main__":
    lam = float(sys.argv[1]) if len(sys.argv) > 1 else 0.8
    shed = len(sys.argv) > 2 and sys.argv[2] == "shed"
    t = time.time()
    res = run(lam=lam, shed=shed)
    res["time"] = time.time() - t
    json.dump(res, open(f"redispatch_{lam}{'_shed' if shed else ''}.json", "w"))
    from collections import Counter
    print(Counter(r["status"] for r in res["results"]))
    for st in ("pass_rd", "fail"):
        w = [r["witness_j"] for r in res["results"] if r["status"] == st]
        if w:
            print(st, "witness j dist", Counter(w), "max", max(w), "d+1 =", res["d"] + 1)
    print("time", res["time"])
