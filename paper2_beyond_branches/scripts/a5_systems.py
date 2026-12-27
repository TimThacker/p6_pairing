"""Part A on every system: theory identities, and the mixed search against brute force on sampled criteria.

Usage: python a5_systems.py <case> [n_crit=80] [lam=1.0]

Each criterion's brute force is independent, so a random sample of monitored branches keeps
memory flat on PEGASE (the full brute force needs about 11 GB on PEGASE 1354).
"""
import json
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.linear.dc import solve_flows
from p6bound.linear.elements import MixedSearcher, dc_generator_data, gen_injections, mixed_brute_force
from p6bound.linear.search import setup

name = sys.argv[1]
kw = dict(a.split("=") for a in sys.argv[2:])
ncrit, lam = int(kw.get("n_crit", 80)), float(kw.get("lam", 1.0))
rng = np.random.default_rng(0)
T0 = time.time()
c = dc_generator_data(setup(name))
D, H, f, b, E, G = c["D"], c["H"], c["f"], c["b"], c["E"], c["G"]
P = c["A"].T @ f
print(f"{name}: branches {c['nl']}, non-bridge {len(E)}, generators {G} ({time.time() - T0:.0f}s)", flush=True)
out = dict(case=name, nl=int(c["nl"]), E=len(E), G=int(G))

# Theorem A1 (generator-branch pair formula) against direct solves
err = 0.0
for _ in range(40):
    g, bb = rng.integers(G), rng.choice(E)
    direct = solve_flows(c, out=(int(bb),), P=P + gen_injections(c, [g], c["alpha"]))
    formula = f + c["DF"][g] + D[:, bb] * (f[bb] + c["DF"][g, bb])
    formula[bb] = 0
    err = max(err, np.abs(direct - formula).max() / max(1, np.abs(direct).max()))
# Theorem A4 (generator pair interaction) against direct solves
err4 = 0.0
from p6bound.linear.elements import _gg_interaction  # noqa: E402

for _ in range(40):
    g1, g2 = rng.choice(G, 2, replace=False)
    direct = solve_flows(c, out=(), P=P + gen_injections(c, [g1, g2], c["alpha"]))
    m = np.arange(c["nl"])
    formula = f + c["DF"][g1] + c["DF"][g2] + _gg_interaction(c, 1.0, m, g1, g2)
    err4 = max(err4, np.abs(direct - formula).max() / max(1, np.abs(direct).max()))
# Theorem A3 (cut-space budget)
Pi = c["dPhi"]
ok = c["Eg"] > 0
budget = (Pi[None, :] * c["tau"] ** 2).sum(1)
err3 = float(np.abs(budget[ok] - 1).max())
print(f"  A1 rel err {err:.1e}; A4 rel err {err4:.1e}; A3 budget |sum - 1| {err3:.1e}", flush=True)
out.update(A1=float(err), A4=float(err4), A3=float(err3))

# mixed search against brute force on sampled criteria
crit = np.sort(rng.choice(c["nl"], min(ncrit, c["nl"]), replace=False))
t = time.time()
bf, nbf = mixed_brute_force(c, lam, criteria=crit)
tb = time.time() - t
R = c["R"]
ms = MixedSearcher(c, 0.02, lam)
t = time.time()
ne, mism, nviol = 0, 0, 0
fam = {}
for (m, s), (val, ties) in bf.items():
    best, arg, n, found = ms.search(m, s, collect_ties=True)
    ne += n
    if val > R[m] + 1e-12:
        nviol += 1
        mism += not (abs(best - val) <= 1e-9 * max(1, abs(val)) and set(found) == set(ties))
        for p in ties:
            fam[p[0]] = fam.get(p[0], 0) + 1
    else:
        mism += best > R[m] + 1e-12
ts = time.time() - t
print(f"  mixed search, {len(crit)} criteria at lam={lam}: violated {nviol}, worst-pair families {fam}, mismatches {mism}; "
      f"brute evals {nbf:.2e}, search evals {ne:.2e}, reduction {nbf / max(ne, 1):.0f}x; t_bf {tb:.0f}s t_search {ts:.0f}s",
      flush=True)
out.update(n_crit=len(crit), lam=lam, violated=int(nviol), families=fam, mismatches=int(mism), bf_evals=int(nbf), evals=int(ne))
json.dump(out, open(f"paper2_beyond_branches/results/a5_{name}.json", "w"), indent=1)
