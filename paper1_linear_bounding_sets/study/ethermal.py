"""Thermal criteria (max-end MVA) in the symmetric energy model vs AC and DC, IEEE 118."""
import json, numpy as np
from emodel import EModel
from estudy import analyze
from acmodel import ACCase
from study import setup
from run_all_lib import min_hitting_set

d = setup("case118")
R = np.array(json.load(open("ac_n1.json"))["R"])
out = {}
for lam in (0.8, 1.0):
    zz = np.load(f"ac_loads_{lam}.npz")
    Sac, K, J = zz["S"].astype(float), zz["K"], zz["J"]
    conv = ~np.isnan(Sac).any(axis=1)
    c = ACCase(lam); nb, nl = c.nb, c.nl
    _, Yf, Yt = c.ybus(()); Yf, Yt = Yf.toarray(), Yt.toarray()
    V = c.V0
    rows, S0 = [], []
    for Yx, ends in ((Yf, c.f), (Yt, c.t)):
        I = Yx @ V
        for m in range(nl):
            a = ends[m]; Sm = V[a] * np.conj(I[m])
            de = V[a] * np.conj(Yx[m]); df = -1j * V[a] * np.conj(Yx[m])
            de[a] += np.conj(I[m]); df[a] += 1j * np.conj(I[m])
            rows.append(np.concatenate([de.real, df.real])); rows.append(np.concatenate([de.imag, df.imag]))
            S0 += [Sm.real, Sm.imag]
    Lt = np.array(rows); S0 = np.array(S0)
    res = {}
    for tag, ch in (("E_series", False), ("E_charging", True)):
        mdl = EModel(lam, c=c, charging=ch)
        mdl.Psi = (Lt @ mdl.P) @ mdl.Ainv
        r = analyze(mdl, K, J)
        PQ = S0[None, :] + r["dV"]                         # n x 4nl : (P,Q) per end
        mag = np.hypot(PQ[:, 0::2], PQ[:, 1::2])
        Lm = np.maximum(mag[:, :nl], mag[:, nl:])
        Lm[np.arange(len(K)), K] = 0; Lm[np.arange(len(K)), J] = 0
        ok = r["pd_ok"]
        viol_b = np.abs(r["inter"]) > r["bound"] * (1 + 1e-9) + 1e-12
        res[tag] = dict(bound_violations=int(viol_b[ok & (r["cG"] < 1)].sum()),
                        max_ratio=float(np.nanmax(np.where(r["bound"] > 1e-9, np.abs(r["inter"]) / r["bound"], 0))),
                        L=Lm)
    # DC ordering
    D, f = d["D"], lam * d["f"]
    den = 1 - D[K, J] * D[J, K]
    Ldc = np.abs(f[None, :] + ((D[:, K] + D[:, J] * D[J, K]) * f[K] + (D[:, J] + D[:, K] * D[K, J]) * f[J]).T / den[:, None])
    Ldc[np.arange(len(K)), K] = 0; Ldc[np.arange(len(K)), J] = 0
    LAC = np.where(conv[:, None], Sac / R[None, :], -np.inf)
    wAC = LAC.max(0); viol = np.where(wAC > 1)[0]
    row = dict(AC_violated=len(viol),
               AC_S=min_hitting_set([[(int(K[i]), int(J[i])) for i in np.where(LAC[:, m] >= wAC[m] - 1e-9)[0]] for m in viol]))
    for tag, Lmod in (("DC", Ldc), ("E_series", res["E_series"]["L"]), ("E_charging", res["E_charging"]["L"])):
        ranks, ratio = [], []
        for m in viol:
            v = np.where(conv, Lmod[:, m], -np.inf)
            order = np.argsort(-v, kind="stable"); rk = np.empty(len(v), int); rk[order] = np.arange(1, len(v) + 1)
            best = np.where(LAC[:, m] >= wAC[m] - 1e-9)[0]
            ranks.append(int(rk[best].min())); ratio.append(LAC[order[0], m] / wAC[m])
        ranks = np.array(ranks)
        e = dict(rank1=int((ranks <= 1).sum()), rank5=int((ranks <= 5).sum()), rank_max=int(ranks.max()),
                 AC_ratio_min=float(min(ratio)))
        if tag != "DC":
            Lr = np.where(conv[:, None], Lmod / R[None, :], -np.inf); wm = Lr.max(0); vm = set(np.where(wm > 1)[0])
            e.update(violated=len(vm), missed=len(set(viol) - vm), false=len(vm - set(viol)),
                     corr=float(np.corrcoef(Lmod[conv].ravel(), np.nan_to_num(Sac[conv]).ravel())[0, 1]),
                     bound_violations=res[tag]["bound_violations"], bound_max_ratio=res[tag]["max_ratio"])
        row[tag] = e
    out[str(lam)] = row
    print(lam, json.dumps(row, indent=0), flush=True)
json.dump(out, open("ethermal_118.json", "w"), indent=1)
