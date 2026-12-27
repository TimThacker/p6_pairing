"""AC MVA loading and bus voltages of every non-islanding pair (Newton only),
plus the AC N-1 ratings, used for the DC-guided candidate analysis."""
import sys, json, time
import numpy as np
from acmodel import ACCase
from study import setup

lam = float(sys.argv[1])
d = setup("case118")
c = ACCase(lam)
ok = ~d["island"]; K, J = d["K"][ok], d["J"][ok]
xb = c.x_of(c.V0)
S = np.full((len(K), c.nl), np.nan, np.float32)
Vm = np.full((len(K), c.nb), np.nan, np.float32)
t0 = time.time()
for n, (k, j) in enumerate(zip(K, J)):
    Y, Yf, Yt = c.ybus((k, j))
    x, conv, _ = c.newton(Y, xb.copy())
    if conv:
        V = c.V_of(x)
        S[n] = c.mva(Yf, Yt, V); S[n, [k, j]] = 0
        Vm[n] = np.abs(V)
    if n % 2000 == 0:
        print(n, round(time.time() - t0, 1), flush=True)
np.savez_compressed(f"ac_loads_{lam}.npz", S=S, Vm=Vm, K=K, J=J)
print("done", time.time() - t0)
