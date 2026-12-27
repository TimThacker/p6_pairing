"""Does adding the reactive losses of redistributed active power improve the linear voltage model?"""
import numpy as np
from vdec import VModel
from study import setup
d = setup("case118")
for lam in (0.8, 1.0):
    m = VModel("case118", lam, E=d["E"])
    z = np.load(f"ac_loads_{lam}.npz"); K, J, Vac = z["K"], z["J"], z["Vm"].astype(float)
    pos = -np.ones(m.nl, int); pos[m.E] = np.arange(len(m.E))
    ka, ja = pos[K], pos[J]
    QV, HV = m.QV, m.HV
    a, b, c_, c2 = QV[ka, ka], QV[ka, ja], QV[ja, ja], QV[ja, ka]
    det = a * c_ - b * c2
    D, f = d["D"], lam * d["f"]
    # reactive loss injections: branch m loss X_m f_m^2 split to its PQ ends (withdrawal)
    br = m.net._ppc["branch"]; X = br[:, 3].real
    npq = len(m.pq); posb = -np.ones(m.nb, int); posb[m.pq] = np.arange(npq)
    Umat = np.zeros((npq, m.nl))
    for k in range(m.nl):
        for bb in (m.f[k], m.t[k]):
            if posb[bb] >= 0: Umat[posb[bb], k] = 0.5
    ok = ~np.isnan(Vac).any(axis=1)
    acmin = np.where(ok[:, None], Vac[:, m.pq], np.inf).min(axis=0)
    viol = np.where(acmin < 0.95)[0]
    res = {}
    for variant in ("A", "B", "C"):
        dV = np.zeros((len(K), npq))
        for p in range(len(K)):
            k, j = K[p], J[p]; o1, o2 = ka[p], ja[p]
            g = m.G[:, k] + m.G[:, j]
            if variant != "A":
                den = 1 - D[k, j] * D[j, k]
                df = ((D[:, k] + D[:, j] * D[j, k]) * f[k] + (D[:, j] + D[:, k] * D[k, j]) * f[j]) / den
                df[k] = -f[k]; df[j] = -f[j]
                dl = X * (2 * f * df) if variant == "B" else X * ((f + df) ** 2 - f ** 2)
                dl[k] = 0; dl[j] = 0   # outaged branches: their own losses already in G (Qf+Qt)
                g = g - Umat @ dl
            Bm = m.B - np.outer(m.Vm[:, k], m.Vm[:, k]) - np.outer(m.Vm[:, j], m.Vm[:, j])
            dV[p] = np.linalg.solve(Bm, g)
        dVac = Vac[:, m.pq] - m.V0[None, :]
        e = np.abs(dV - dVac)[ok]
        Vl = m.V0[None, :] + dV
        lviol = np.where(Vl.min(axis=0) < 0.95)[0]
        agree = sum(int(np.argmin(Vl[:, i]) in set(np.where(Vac[:, m.pq][:, i] <= acmin[i] + 1e-9)[0])) for i in viol)
        res[variant] = (round(float(np.median(e)), 6), round(float(np.percentile(e, 99)), 4), round(float(e.max()), 3),
                        len(viol), len(lviol), len(set(viol) & set(lviol)), agree)
    print(lam, res, flush=True)
