"""Certified AC worst cases without full solves: start from the per-pair
certificates of ac_study.py and refine (one more Newton step + recertify) only
the pairs that keep a criterion's candidate set ambiguous."""
import json, sys
import numpy as np
import scipy.sparse.linalg as spl
from acmodel import ACCase, FastOmega, cert_fast, hessian_fast

LAM = sys.argv[1] if len(sys.argv) > 1 else "0.8"
recs = json.load(open(f"/home/user/study/ac_{LAM}_0.json")) + json.load(open(f"/home/user/study/ac_{LAM}_1.json"))
flag = [(r["k"], r["j"]) for r in recs if not r["cert"]]
recs = [r for r in recs if r["cert"] and r["ok"]]
n1 = json.load(open("/home/user/study/ac_n1.json"))
R = np.array(n1["R"]); pq = np.array(n1[LAM]["pq"])
c = ACCase(float(LAM)); xb = c.x_of(c.V0)
P = [(r["k"], r["j"]) for r in recs]
lo = np.array([r["Slo"] for r in recs]) / R; hi = np.array([r["Shi"] for r in recs]) / R
Vr = np.array([r["Vr"] for r in recs]); rad = np.array([r["r"] for r in recs])
for i, (k, j) in enumerate(P):
    lo[i, [k, j]] = 0; hi[i, [k, j]] = 0
level = np.array([r["stage"] + 1 for r in recs])   # Newton steps behind the current interval


def refine(i, extra):
    """Recompute pair i's interval after `extra` more Newton steps than before."""
    k, j = P[i]
    Y, Yf, Yt = c.ybus((k, j))
    fo = FastOmega(hessian_fast(c, Y), 2 * len(c.vars))
    x = xb + spl.spsolve(c.J(Y, xb), -c.F(Y, xb))
    n = 0
    h, t, eta, om, step = cert_fast(c, Y, x, fo)
    while h > 0.5 or n < level[i] - 1 + extra:
        x = x + step; n += 1
        h, t, eta, om, step = cert_fast(c, Y, x, fo)
    xr, r = x + step, max(t - eta, 0.0)
    l_, h_ = c.mva_interval(Yf, Yt, c.V_of(xr), r, scale=1.0)
    l_ /= R; h_ /= R; l_[[k, j]] = 0; h_[[k, j]] = 0
    lo[i], hi[i] = l_, h_
    Vr[i] = np.abs(c.V_of(xr)); rad[i] = r; level[i] = n + 1


def candidates(tol=0.0):
    th = {}
    for m in np.where(hi.max(axis=0) > 1)[0]:
        th[("T", int(m))] = np.where(hi[:, m] >= lo[:, m].max() - tol)[0]
    Vlo, Vhi = Vr - rad[:, None], Vr + rad[:, None]
    for b in pq[Vlo[:, pq].min(axis=0) < 0.95]:
        th[("V", int(b))] = np.where(Vlo[:, b] <= Vhi[:, b].min() + tol)[0]
    return th


refined = set()
hist = []
for rnd in range(12):
    C = candidates()
    amb = {key: v for key, v in C.items() if len(v) > 1 and np.ptp(rad[v]) + rad[v].max() > 1e-12}
    for key in C:
        if key[0] == "T" and lo[:, key[1]].max() <= 1 < hi[:, key[1]].max():
            amb[key] = np.where(hi[:, key[1]] > 1)[0]
    U = set(int(i) for v in amb.values() for i in v)
    hist.append(dict(round=rnd, ambiguous=len(amb), union=len(U),
                     cand_max=int(max((len(v) for v in C.values()), default=0))))
    print(hist[-1], flush=True)
    if not amb:
        break
    # refine the widest pairs in the ambiguous candidate sets
    U = sorted(U, key=lambda i: -rad[i])
    take = U[:max(1, len(U) // 4)] if rnd < 10 else U
    for i in take:
        refine(i, 1)
        refined.add(i)

C = candidates()
out = dict(lam=float(LAM), flagged=flag, rounds=hist, refined=len(refined), refine_frac=len(refined) / len(P))
T = {key: v for key, v in C.items() if key[0] == "T"}
V = {key: v for key, v in C.items() if key[0] == "V"}
out["T_possibly"] = len(T); out["T_certainly"] = int(sum(lo[:, m].max() > 1 for _, m in T))
out["V_possibly"] = len(V)
out["T_amb_left"] = int(sum(len(v) > 1 for v in T.values())); out["V_amb_left"] = int(sum(len(v) > 1 for v in V.values()))
# compare with the exact AC worst pairs from full solves
S = np.array([r["S"] for r in recs]) / R
for i, (k, j) in enumerate(P):
    S[i, [k, j]] = 0
Vm = np.array([r["Vm"] for r in recs])
agree_T = sum(1 for key, v in T.items() if S[:, key[1]].max() > 1 and S[v, key[1]].max() >= S[:, key[1]].max() - 1e-10)
agree_V = sum(1 for key, v in V.items() if Vm[:, key[1]].min() < 0.95 and Vm[v, key[1]].min() <= Vm[:, key[1]].min() + 1e-10)
out["T_true_viol"] = int((S.max(axis=0) > 1).sum()); out["T_agree"] = agree_T
out["V_true_viol"] = int((Vm[:, pq].min(axis=0) < 0.95).sum()); out["V_agree"] = agree_V
SET_T = {P[int(v[0])] for key, v in T.items() if lo[:, key[1]].max() > 1}
SET_V = {P[int(v[0])] for key, v in V.items() if (Vr[:, key[1]] - rad).min() < 0.95}
out["S_T_cert"] = len(SET_T); out["S_V_cert"] = len(SET_V); out["S_TV_overlap"] = len(SET_T & SET_V)
json.dump(out, open(f"/home/user/study/ac_refine_{LAM}.json", "w"), indent=1)
print(out)
from run_all_lib import min_hitting_set
C9 = candidates(1e-9); T = {k: v for k, v in C9.items() if k[0] == "T"}; V = {k: v for k, v in C9.items() if k[0] == "V"}
out["S_T_cert_min"] = min_hitting_set([[P[i] for i in v] for key, v in T.items() if lo[:, key[1]].max() > 1])
out["S_V_cert_min"] = min_hitting_set([[P[i] for i in v] for key, v in V.items() if (Vr[:, key[1]] - rad).min() < 0.95])
amb = [(key[1], len(v), float(np.ptp(Vm[v, key[1]])), float(rad[v].max())) for key, v in V.items() if len(v) > 1]
out["V_amb_detail"] = amb
json.dump(out, open(f"/home/user/study/ac_refine_{LAM}.json", "w"), indent=1)
print({k: v for k, v in out.items() if k != "rounds"})
