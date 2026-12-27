"""AC P6 study on IEEE 118: exact AC brute force over all non-islanding pairs,
with per-pair affine-covariant Newton-Kantorovich certificates (2-norm)."""
import sys, json, time
import numpy as np
import scipy.sparse.linalg as spl
from acmodel import ACCase, FastOmega, cert_fast, hessian_fast
from study import setup


def pair_record(c, k, j, xb):
    Y, Yf, Yt = c.ybus((k, j))
    # linear prediction: one Newton step from the base state on the post-outage network
    x0 = xb + spl.spsolve(c.J(Y, xb), -c.F(Y, xb))
    fo = FastOmega(hessian_fast(c, Y), 2 * len(c.vars))
    stage, xc = 0, x0
    h, t, eta, om, step = cert_fast(c, Y, x0, fo)
    while h > 0.5 and stage < 4:     # further Newton steps, then recertify
        xc = xc + step
        stage += 1
        h, t, eta, om, step = cert_fast(c, Y, xc, fo)
    certified = h <= 0.5
    if certified:
        # Kantorovich majorant: the next Newton iterate is within t* - eta of x*
        xr, r = xc + step, max(t - eta, 0.0)
    xs, ok, it = c.newton(Y, xb.copy())
    rec = dict(k=int(k), j=int(j), ok=bool(ok), it=int(it), stage=stage, cert=bool(certified),
               h=float(h), t=float(t) if np.isfinite(t) else None, om=float(om), eta=float(eta))
    if ok:
        V = c.V_of(xs)
        rec["err0"] = float(np.linalg.norm(xs - x0))
        rec["errc"] = float(np.linalg.norm(xs - xc))
        rec["S"] = c.mva(Yf, Yt, V).tolist()
        rec["Vm"] = np.abs(V).tolist()
    if certified:
        rec["r"] = float(r)
        if ok:
            rec["errr"] = float(np.linalg.norm(xs - xr))
        Vr = c.V_of(xr)
        lo, hi = c.mva_interval(Yf, Yt, Vr, r, scale=1.0)
        rec["Slo"] = lo.tolist(); rec["Shi"] = hi.tolist()
        rec["Vr"] = np.abs(Vr).tolist()        # |V_i| within +- r
    return rec


def main(part, nparts, lam, limit=None):
    d = setup("case118")
    c = ACCase(lam)
    assert c.nl == d["nl"]
    ok = ~d["island"]
    K, J = d["K"][ok], d["J"][ok]
    idx = np.arange(len(K))[part::nparts]
    if limit: idx = idx[:limit]
    xb = c.x_of(c.V0)
    out, t0 = [], time.time()
    for n, i in enumerate(idx):
        out.append(pair_record(c, K[i], J[i], xb))
        if n % 500 == 0:
            print(part, n, len(idx), round(time.time() - t0, 1), flush=True)
    json.dump(out, open(f"/home/user/study/ac_{lam}_{part}.json", "w"))
    print("done", part, time.time() - t0)


if __name__ == "__main__":
    a = sys.argv
    main(int(a[1]), int(a[2]), float(a[3]), int(a[4]) if len(a) > 4 else None)
