"""AC N-1 maxima on IEEE 118 for synthetic MVA ratings (same rule as the DC study)."""
import json
import numpy as np
from acmodel import ACCase
from study import setup

d = setup("case118")
out = {}
for lam in (0.8, 1.0):
    c = ACCase(lam)
    xb = c.x_of(c.V0)
    _, Yf, Yt = c.ybus(())
    S0 = c.mva(Yf, Yt, c.V0)
    n1 = S0.copy()
    Vmin = np.abs(c.V0).copy()
    for k in d["E"]:
        Y, Yf, Yt = c.ybus((k,))
        x, ok, _ = c.newton(Y, xb.copy())
        assert ok, k
        V = c.V_of(x)
        n1 = np.maximum(n1, c.mva(Yf, Yt, V))
        Vmin = np.minimum(Vmin, np.abs(V))
    out[str(lam)] = dict(S0=S0.tolist(), n1max=n1.tolist(), Vbase=np.abs(c.V0).tolist(),
                         Vmin_n1=Vmin.tolist(), pq=c.pq.tolist(), pv=c.pv.tolist(), ref=c.ref)
n1 = np.array(out["1.0"]["n1max"])
out["R"] = (1.25 * np.maximum(n1, np.percentile(n1, 25))).tolist()
json.dump(out, open("/home/user/study/ac_n1.json", "w"))
print("done")
