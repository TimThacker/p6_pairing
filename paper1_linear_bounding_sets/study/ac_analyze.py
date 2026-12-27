"""Analyse the AC P6 study on IEEE 118."""
import json, sys
import numpy as np
from study import setup, brute_force
from run_all_lib import min_hitting_set

LAM = sys.argv[1] if len(sys.argv) > 1 else "0.8"
recs = json.load(open(f"/home/user/study/ac_{LAM}_0.json")) + json.load(open(f"/home/user/study/ac_{LAM}_1.json"))
n1 = json.load(open("/home/user/study/ac_n1.json"))
R = np.array(n1["R"])
pq = np.array(n1[LAM]["pq"])
Vb = np.array(n1[LAM]["Vbase"])
d = setup("case118")
nl = d["nl"]
out = dict(lam=float(LAM), pairs=len(recs))

ok = [r for r in recs if r["ok"]]
out["converged"] = len(ok)
out["nonconv"] = [(r["k"], r["j"]) for r in recs if not r["ok"]]
st = np.array([r["stage"] for r in recs])
cf = np.array([r["cert"] for r in recs])
out["cert_by_steps"] = [int(((st == s) & cf).sum()) for s in range(5)]; out["uncert"] = int((~cf).sum())
h0 = np.array([r["h"] for r in recs])
# tightness of the radius: t* vs actual distance from the certified point
tt = np.array([(r["t"], r["errc"]) for r in recs if r["ok"] and r["cert"]])
out["t_over_err_median"] = float(np.median(tt[:, 0] / np.maximum(tt[:, 1], 1e-300)))
out["t_over_err_max"] = float(np.max(tt[:, 0] / np.maximum(tt[:, 1], 1e-300)))
out["t_max"] = float(tt[:, 0].max()); out["t_median"] = float(np.median(tt[:, 0]))
out["err_ge_t"] = int(np.sum(tt[:, 1] > tt[:, 0] * (1 + 1e-9) + 1e-12))   # must be 0
rr = np.array([(r["r"], r["errr"]) for r in recs if r["ok"] and r["cert"]])
out["err_ge_r"] = int(np.sum(rr[:, 1] > rr[:, 0] * (1 + 1e-9) + 1e-14))
out["r_max"] = float(rr[:, 0].max()); out["r_median"] = float(np.median(rr[:, 0]))
out["om_range"] = [float(min(r["om"] for r in recs)), float(max(r["om"] for r in recs))]

# ---------- exact AC thermal envelope ----------
S = np.array([r["S"] for r in ok])                 # pairs x branches (p.u.)
P = [(r["k"], r["j"]) for r in ok]
for i, (k, j) in enumerate(P):                     # outaged branches carry nothing
    S[i, k] = 0; S[i, j] = 0
L = S / R[None, :]
worst = L.max(axis=0)
viol = np.where(worst > 1)[0]
out["viol_pairs"] = int((L > 1).any(axis=1).sum())
out["violated_branches"] = len(viol)
ties = [[P[i] for i in np.where(L[:, m] >= worst[m] - 1e-9)[0]] for m in viol]
out["S_AC"] = min_hitting_set(ties)
SAC = {P[int(np.argmax(L[:, m]))] for m in viol}

# ---------- certified envelope from certificates only (no full solve) ----------
cert = [r for r in recs if r["cert"]]
lo = np.array([r["Slo"] for r in cert]); hi = np.array([r["Shi"] for r in cert])
Pc = [(r["k"], r["j"]) for r in cert]
for i, (k, j) in enumerate(Pc):
    lo[i, k] = hi[i, k] = lo[i, j] = hi[i, j] = 0
Llo, Lhi = lo / R, hi / R
pos_viol = np.where(Lhi.max(axis=0) > 1)[0]          # possibly violated
cert_viol = np.where(Llo.max(axis=0) > 1)[0]         # certainly violated
out["cert_possibly_violated"] = len(pos_viol); out["cert_certainly_violated"] = len(cert_viol)
cand = {}
contains = 0
for m in pos_viol:
    best_lo = Llo[:, m].max()
    C = [Pc[i] for i in np.where(Lhi[:, m] >= best_lo)[0]]
    cand[int(m)] = C
    if m in viol:
        contains += int(set(ties[list(viol).index(m)]) & set(C) != set())
out["cert_contains_true_worst"] = contains
sizes = [len(v) for v in cand.values()]
out["cert_cand_size_max"] = max(sizes) if sizes else 0
out["cert_cand_size_mean"] = float(np.mean(sizes)) if sizes else 0
out["cert_union"] = len(set().union(*cand.values())) if cand else 0
out["cert_S_upper"] = min_hitting_set(list(cand.values())) if cand else 0
safe = (Lhi < 1).all(axis=1)
out["cert_secure_pairs"] = int(safe.sum())
out["cert_interval_width_max"] = float((Lhi - Llo).max())
out["cert_interval_width_median"] = float(np.median((Lhi - Llo).max(axis=1)))

# ---------- DC versus AC ----------
bf, _, _ = brute_force(d, float(LAM))
idx = {p: i for i, p in enumerate(P)}
agree, ratios, miss_list = 0, [], []
for m in viol:
    dc_pairs = {bf[(m, s)][1:3] for s in (1, -1)}
    dc_best = max(L[idx[p], m] for p in dc_pairs if p in idx)
    ratios.append(dc_best / worst[m])
    if any(p in ties[list(viol).index(m)] for p in dc_pairs):
        agree += 1
    else:
        miss_list.append(dc_best)
out["dc_agree"] = agree
out["dc_ratio_min"] = float(min(ratios)) if ratios else 1
out["dc_missed_still_viol"] = int(sum(v > 1 for v in miss_list))
# DC minimum set and how many AC-violated branches it fails to flag at all
Rdc = d["R"]
dc_viol = [key for key, v in bf.items() if v[0] > Rdc[key[0]] + 1e-12]
SDC = {bf[key][1:3] for key in dc_viol}
out["S_DC"] = len(SDC)
out["S_overlap"] = len(SDC & SAC)
covered = sum(1 for m in viol if L[[idx[p] for p in SDC if p in idx], m].max() > 1)
out["ac_viol_flagged_by_SDC"] = covered
out["ac_worst_attained_by_SDC"] = int(sum(1 for m in viol
                                          if L[[idx[p] for p in SDC if p in idx], m].max() >= worst[m] - 1e-9))

# ---------- voltage ----------
Vm = np.array([r["Vm"] for r in ok])
vmin = Vm[:, pq].min(axis=0)
dev = (Vb[pq][None, :] - Vm[:, pq]).max(axis=0)
out["Vmin_overall"] = float(vmin.min())
out["low_090"] = int((vmin < 0.90).sum()); out["low_095"] = int((vmin < 0.95).sum())
out["dev_005"] = int((dev > 0.05).sum())
vt = [[P[i] for i in np.where(Vm[:, b] <= vmin[n] + 1e-9)[0]] for n, b in enumerate(pq) if vmin[n] < 0.95]
out["S_V_095"] = min_hitting_set(vt) if vt else 0
dt = [[P[i] for i in np.where(Vb[b] - Vm[:, b] >= dev[n] - 1e-9)[0]] for n, b in enumerate(pq) if dev[n] > 0.05]
out["S_V_dev"] = min_hitting_set(dt) if dt else 0
out["S_T_and_V_overlap"] = len(SAC & {p for T in dt for p in T[:1]}) if dt else 0
# certified voltage intervals: |V| within sqrt(2) t
tc = np.array([r["r"] for r in cert])
out["V_cert_halfwidth_max"] = float(tc.max())
# certified voltage envelope for the 0.95 p.u. criterion
Vr = np.array([r["Vr"] for r in cert])
Vlo, Vhi = Vr - tc[:, None], Vr + tc[:, None]
vpos = [b for b in pq if Vlo[:, b].min() < 0.95]
vc = [[Pc[i] for i in np.where(Vlo[:, b] <= Vhi[:, b].min())[0]] for b in vpos]
out["V_cert_possibly"] = len(vpos)
out["V_cert_cand_max"] = max(len(x) for x in vc) if vc else 0
out["V_cert_S_upper"] = min_hitting_set(vc) if vc else 0
out["V_cert_contains"] = int(sum(1 for b, C in zip(vpos, vc)
                                 if b in pq[vmin < 0.95] and any(P[i] in C for i in np.where(Vm[:, b] <= Vm[:, b].min() + 1e-9)[0])))
# figure data
out["fig_t_err"] = tt[::5].tolist()
out["fig_viol"] = [[int(m), float(worst[m]), float(r_)] for m, r_ in zip(viol, ratios)]
json.dump(out, open(f"/home/user/study/ac_summary_{LAM}.json", "w"), indent=1)
for k, v in out.items():
    if not k.startswith("fig") and (k != "nonconv" or len(v) < 20): print(k, v)
