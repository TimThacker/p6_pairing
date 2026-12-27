"""Random triples: interaction term normalized by xi_m * ||(S_k,S_j)||_2 (middle form of (8))."""
import sys, json
import numpy as np
from study import setup
name = sys.argv[1]
c = setup(name); D, f, nl = c["D"], c["f"], c["nl"]
ok = ~c["island"]; K, J = c["K"][ok], c["J"][ok]
rng = np.random.default_rng(1)
idx = rng.choice(len(K), size=min(20000, len(K)), replace=False)
m = rng.integers(nl, size=len(idx)); k, j = K[idx], J[idx]
sel = (m != k) & (m != j) & (c["xi"][m] > 0); k, j, m = k[sel], j[sel], m[sel]
full = ((D[m, k] + D[m, j]*D[j, k])*f[k] + (D[m, j] + D[m, k]*D[k, j])*f[j]) / (1 - D[k, j]*D[j, k])
res = np.abs(full - D[m, k]*f[k] - D[m, j]*f[j])
cc = np.abs(c["Q"][k, j] / np.sqrt(c["Q"][k, k]*c["Q"][j, j]))
den = c["xi"][m] * np.hypot(c["S"][k], c["S"][j])
g = den > 1e-12
y = res[g] / den[g]; x = cc[g]
bound = x / np.sqrt(1 - x)
ratio = np.where(bound > 1e-6, y / np.maximum(bound, 1e-300), 0)
print(name, "n", int(g.sum()), "max ratio", float(ratio.max()), "max excess", float((y - bound).max()))
json.dump(dict(x=x.tolist(), y=y.tolist(), max_ratio=float(ratio.max())), open(f"resid_l2_{name}.json", "w"))
