"""Check the sharpened residual bound |E| <= c/sqrt(1-c) * xi_m * ||(S_k,S_j)||_2,
for single branches and for rank-2 (two-branch) contingency elements."""
import sys, numpy as np
from study import setup
name = sys.argv[1]
c = setup(name); Q, b, f, nl = c["Q"], c["b"], c["f"], c["nl"]
rng = np.random.default_rng(0)
E = c["E"]
# --- scalar check over all random triples ---
ok = ~c["island"]; K, J = c["K"][ok], c["J"][ok]; D = c["D"]
idx = rng.choice(len(K), size=min(200000, len(K)), replace=True)
m = rng.integers(nl, size=len(idx))
k, j = K[idx], J[idx]
sel = (m != k) & (m != j) & (c["xi"][m] > 0)
k, j, m = k[sel], j[sel], m[sel]
dkj, djk = D[k, j], D[j, k]
full = ((D[m, k] + D[m, j]*djk)*f[k] + (D[m, j] + D[m, k]*dkj)*f[j]) / (1 - dkj*djk)
res = np.abs(full - D[m, k]*f[k] - D[m, j]*f[j])
cc = np.abs(Q[k, j] / np.sqrt(Q[k, k]*Q[j, j]))
S = c["S"]
b_new = cc/np.sqrt(1-cc) * c["xi"][m] * np.hypot(S[k], S[j])
b_old = cc/(1-cc) * c["xi"][m] * (np.abs(S[k]) + np.abs(S[j]))
print(name, "scalar: max excess", float(np.max(res-b_new)), "max ratio (bound>1e-8)", float(np.max((res/b_new)[b_new>1e-8])), " median new/old", float(np.median(b_new/np.maximum(b_old,1e-300))))
# --- rank-2 elements: random disjoint groups of two branches ---
def resp(O, fl):
    """normalized redistribution vector for outage set O (branch space)"""
    QOO = Q[np.ix_(O, O)]
    phi = fl[O] / np.sqrt(b[O])
    return Q[:, O] @ np.linalg.solve(QOO, phi)
worst = 0; n = 0
sb = np.sqrt(b)
for t in range(4000):
    br = rng.choice(E, size=4, replace=False)
    Kg, Jg = list(br[:2]), list(br[2:])
    O = Kg + Jg
    QOO = Q[np.ix_(O, O)]
    if np.linalg.eigvalsh(QOO).min() < 1e-6 or np.linalg.eigvalsh(Q[np.ix_(Kg,Kg)]).min()<1e-6 or np.linalg.eigvalsh(Q[np.ix_(Jg,Jg)]).min()<1e-6:
        continue
    def U(G):
        w, V = np.linalg.eigh(Q[np.ix_(G, G)])
        return Q[:, G] @ (V @ np.diag(w**-0.5) @ V.T)
    Uk, Uj = U(Kg), U(Jg)
    cmax = np.linalg.svd(Uk.T @ Uj, compute_uv=False).max()
    def s(G):
        w, V = np.linalg.eigh(Q[np.ix_(G, G)])
        return (V @ np.diag(w**-0.5) @ V.T) @ (f[G]/sb[G])
    Sk, Sj = np.linalg.norm(s(Kg)), np.linalg.norm(s(Jg))
    r = sb * (resp(O, f) - resp(Kg, f) - resp(Jg, f))
    mm = np.setdiff1d(np.arange(nl), O)
    bound = cmax/np.sqrt(1-cmax) * c["xi"][mm] * np.hypot(Sk, Sj)
    rat = np.where(bound>1e-8, np.abs(r[mm])/np.maximum(bound,1e-300), 0); assert np.all(np.abs(r[mm]) <= bound + 1e-9)
    worst = max(worst, rat.max()); n += 1
print(name, "rank-2 groups:", n, "max res/bound", worst)
