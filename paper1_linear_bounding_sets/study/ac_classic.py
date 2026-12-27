import json, numpy as np, scipy.sparse.linalg as spl
from acmodel import ACCase
from study import setup
d = setup("case118"); c = ACCase(0.8); xb = c.x_of(c.V0)
ok = ~d["island"]; K, J = d["K"][ok], d["J"][ok]
rng = np.random.default_rng(3); idx = rng.choice(len(K), 200, replace=False)
hs = []
for i in idx:
    Y, _, _ = c.ybus((K[i], J[i]))
    x0 = xb + spl.spsolve(c.J(Y, xb), -c.F(Y, xb))
    h, t, beta, eta, ell = c.certified_radius(Y, x0)
    hs.append([h, beta, eta, ell])
hs = np.array(hs)
out = dict(n=200, h_min=hs[:,0].min(), h_med=float(np.median(hs[:,0])), frac_cert=float((hs[:,0]<=0.5).mean()),
           ell=float(hs[:,3].max()), beta_med=float(np.median(hs[:,1])))
json.dump(out, open("ac_classic.json","w"), indent=1); print(out)
