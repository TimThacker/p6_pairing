import warnings

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.linear.elements import GeneralizedModel
from p6bound.linear.energy import EModel

em = EModel(lam=1.0)
c = em.c; nb = c.nb
Y, _, _ = c.ybus(()); Y = Y.toarray()
bs = np.diag(Y.imag) - (-(Y.imag - np.diag(np.diag(Y.imag)))).sum(1)  # crude; use bus table instead
Bs = c.bus[:, 5].real / c.base                                        # MATPOWER BS column (MVAr at 1 pu)
pq = list(c.pq)
sh_buses = [i for i in pq if abs(Bs[i]) > 1e-9]
print("PQ buses with shunts:", len(sh_buses), "values", np.round(Bs[sh_buses], 3))
x = em.xfull; e, f = x[:nb], x[nb:]
U, Sig, z, r = list(em.U), list(em.Sig), list(em.z), [np.zeros(em.A.shape[0]) for _ in em.U]
nbr = len(U)
# shunt elements: Hessian of w_sh = -1/2 b |V_i|^2 on (e_i, f_i) is -b I_2
for i in sh_buses:
    Uf = np.zeros((2 * nb, 2)); Uf[i, 0] = 1; Uf[nb + i, 1] = 1
    U.append(em.P.T @ Uf); Sig.append(np.array([-Bs[i], -Bs[i]])); z.append(Uf.T @ x); r.append(np.zeros(em.A.shape[0]))
nsh = len(sh_buses)
# HVDC-pole-like injection element: lose 1.0 pu transfer from bus a to bus b (both PQ)
a, b = pq[5], pq[40]
def dP_grad(i, dP):
    g = np.zeros(2 * nb); V2 = e[i] ** 2 + f[i] ** 2
    g[i] = -f[i] / V2 * dP; g[nb + i] = e[i] / V2 * dP
    return g
rv = em.P.T @ (dP_grad(a, -1.0) + dP_grad(b, +1.0))   # rectifier stops withdrawing at a? sign convention only
U.append(np.zeros((em.A.shape[0], 0))); Sig.append(np.zeros(0)); z.append(np.zeros(0)); r.append(rv)
gm = GeneralizedModel(em.A, U, Sig, z, r)
hv = len(U) - 1
rng = np.random.default_rng(1)
ell_rows = em.Lv            # PQ voltage functionals in z-coordinates
errs, worst, viol = 0, 0, 0
tests = []
for _ in range(60):
    tests.append((rng.integers(nbr), nbr + rng.integers(nsh)))       # branch + shunt
for _ in range(30):
    tests.append((nbr + rng.integers(nsh), hv))                      # shunt + HVDC
    tests.append((rng.integers(nbr), hv))                            # branch + HVDC
for _ in range(30):
    i, j = rng.choice(nsh, 2, replace=False); tests.append((nbr + i, nbr + j))
n_ok = 0
for k, j in tests:
    if gm.collapses([k, j]) if (gm.U[k].shape[1] and gm.U[j].shape[1]) else False:
        continue
    try:
        d1, d2 = gm.dz([k, j]), gm.dz_direct([k, j])
    except np.linalg.LinAlgError:
        continue
    errs = max(errs, np.abs(d1 - d2).max())
    n_ok += 1
    if gm.U[k].shape[1] and gm.U[j].shape[1]:
        for row in ell_rows[::4]:
            chk = gm.interaction_check(k, j, row)
            if np.isfinite(chk["bound"]):
                if chk["bound"] > 1e-9: worst = max(worst, abs(chk["interaction"]) / chk["bound"])
                viol += abs(chk["interaction"]) > chk["bound"] * (1 + 1e-9) + 1e-13
    else:
        o = j if gm.U[j].shape[1] else k
        g = hv
        for row in ell_rows[::4]:
            inter = row @ gm.dz([o, g]) - row @ gm.dz([o]) - row @ gm.dz([g])
            DL, DR, Om = gm.normal(o)
            gam = DR @ gm.U[o].T @ gm.Hinv.T @ row
            rho = DL @ gm.V[o].T @ gm.Hinv @ gm.r[g]
            exact = gam @ Om.T @ rho
            errs = max(errs, abs(inter - exact))
print("pairs tested", n_ok, "Theorem A1 max |formula - direct|", errs)
print("Theorem A2 bound violations", viol, "worst ratio", worst)
