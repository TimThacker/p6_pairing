"""IEEE 118: does the AC-minus-energy-model voltage error grow with the pair quantities
(coupling c_kj, eigenvalue margin of C = D K_O D, outage stress ||s||, predicted step)?"""
import json, numpy as np
from scipy.stats import spearmanr
from acmodel import ACCase
import esearch as es

R = 4
out = {}
for lam in (0.8, 1.0):
    z = np.load(f"ac_loads_{lam}.npz"); K, J, Vm = z["K"], z["J"], z["Vm"].astype(float)
    c = ACCase(lam); m = es.build(c, True)
    pq = c.pq; V0 = np.abs(c.V0)[pq]
    dAC = Vm[:, pq] - V0[None, :]
    conv = ~np.isnan(dAC).any(1)
    # pair solve and model dV
    X, ok = es.pair_solve(m, K, J)
    P = m["PsiU"]
    dV = np.einsum('ins,ns->ni', P[:, K, :], X[:, :R]) + np.einsum('ins,ns->ni', P[:, J, :], X[:, R:])
    # normalized pair matrix C and its eigenvalue margin
    Xc = es.Xcross(m, K, J)
    Mh = m["Mh"]
    n = len(K); C = np.zeros((n, 2 * R, 2 * R))
    Js = lambda o: np.einsum('oab,obc,ocd->oad', Mh[o], m["Moo"][o], Mh[o])
    C[:, :R, :R] = Js(K); C[:, R:, R:] = Js(J)
    G = -np.einsum('nab,nbc,ncd->nad', Mh[K], Xc, Mh[J])
    C[:, :R, R:] = G; C[:, R:, :R] = G.transpose(0, 2, 1)
    # padded coordinates have Moo = 1 -> Js = 1; fine (decoupled unit blocks)
    eigC = np.min(np.abs(np.linalg.eigvalsh(C)), axis=1)
    cG = np.linalg.norm(G, 2, axis=(1, 2))
    s = np.sqrt(m["sn"][K] ** 2 + m["sn"][J] ** 2)
    # predicted step: max |dV| over buses (linear prediction) and a priori proxy ||s||/margin
    step = np.abs(dV).max(1)
    proxy = s / eigC
    g = conv & ok
    err = np.abs(dAC - dV).max(1)                       # worst-bus AC-minus-model error per pair
    ind = dict(coupling_c=cG, inv_margin=1 / eigC, stress=s, proxy_s_over_margin=proxy,
               proxy_sq=proxy ** 2, step=step, step_sq=step ** 2)
    row = dict(pairs=int(g.sum()), err_median=float(np.median(err[g])), err_p99=float(np.percentile(err[g], 99)),
               err_max=float(err[g].max()))
    row["spearman"] = {k: float(spearmanr(v[g], err[g]).correlation) for k, v in ind.items()}
    # how concentrated are large errors in the top of each indicator?
    big = g & (err > 0.01)
    row["n_err_gt_0.01"] = int(big.sum())
    cap = {}
    for k in ("coupling_c", "inv_margin", "proxy_sq", "step_sq"):
        v = np.where(g, ind[k], -np.inf); order = np.argsort(-v)
        top = np.zeros(len(v), bool); top[order[: int(0.05 * g.sum())]] = True
        cap[k] = dict(top5pct_captures=int((big & top).sum()))
    row["large_errors_in_top_5pct"] = cap
    # empirical envelope err <= a * proxy^2 : smallest a covering all pairs, and fit quality
    a = float(np.max(err[g] / np.maximum(ind["proxy_sq"][g], 1e-300)))
    row["envelope_a_proxy_sq"] = a
    row["envelope_ratio_median"] = float(np.median(err[g] / (a * ind["proxy_sq"][g])))
    # binned medians of error by proxy decile
    qs = np.quantile(ind["proxy_sq"][g], np.linspace(0, 1, 11))
    b = np.digitize(ind["proxy_sq"][g], qs[1:-1])
    row["err_median_by_proxy_decile"] = [float(np.median(err[g][b == i])) for i in range(10)]
    row["err_max_by_proxy_decile"] = [float(np.max(err[g][b == i])) for i in range(10)]
    # the near-collapse pair
    kk = [o for o in range(c.nl) if {c.f[o], c.t[o]} == {44, 45}][0]; jj = [o for o in range(c.nl) if {c.f[o], c.t[o]} == {44, 48}][0]
    nn = np.where((K == min(kk, jj)) & (J == max(kk, jj)))[0][0]
    row["pair_45"] = dict(c=float(cG[nn]), margin=float(eigC[nn]), proxy_rank=int((ind["proxy_sq"][g] > ind["proxy_sq"][nn]).sum()) + 1,
                          err=float(err[nn]) if g[nn] else None)
    out[str(lam)] = row
    print(lam, json.dumps(row, indent=1), flush=True)
json.dump(out, open("remainder_check_118.json", "w"), indent=1)
