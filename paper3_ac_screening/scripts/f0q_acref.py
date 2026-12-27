"""Brute-force AC reference with generator reactive limits (Part F with limits).

    uv run python paper3_ac_screening/scripts/f0q_acref.py 1.0 [case=case118]

Every pair of the fixed-PV reference (``paper1_linear_bounding_sets/results/ac_loads_<lam>.npz`` for IEEE 118, else
``paper3_ac_screening/results/ac_ref_<case>_<lam>.npz``) solved from the limited base (``ACCase(qlim=True)``) by Newton with
PV -> PQ switching (:func:`p6bound.nonlinear.qlim.newton_qlim`). Writes ``paper3_ac_screening/results/ac_ref_qlim_<case>_<lam>.npz`` with
``K``, ``J``, ``Vm`` (float64, NaN without a solution) and ``switched`` (type changes per pair).
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.nonlinear.ac import ACCase  # noqa: E402
from p6bound.nonlinear.qlim import newton_qlim  # noqa: E402

lam = float(sys.argv[1])
opt = dict(a.split("=") for a in sys.argv[2:])
case = opt.get("case", "case118")
ROOT = Path(__file__).resolve().parents[2]
src = ROOT / "paper1_linear_bounding_sets" / "results" / f"ac_loads_{lam}.npz" if case == "case118" else \
    ROOT / "paper3_ac_screening" / "results" / f"ac_ref_{case}_{lam}.npz"
d = np.load(src)
K, J = d["K"].astype(int), d["J"].astype(int)
c = ACCase(lam, name=case, qlim=True)
x0 = c.x_of(c.V0)
Vm = np.full((len(K), c.nb), np.nan)
sw = np.zeros(len(K), int)
t0 = time.time()
for i, (k, j) in enumerate(zip(K, J)):
    Y = c.ybus((int(k), int(j)))[0]
    x, conv, pv, _, n = newton_qlim(c, Y, x0, tol=1e-11)
    if conv:
        V = c.V_of(x)
        if 0.5 <= np.abs(V).min() and np.abs(V).max() <= 1.5:
            Vm[i] = np.abs(V)
    sw[i] = n
    if i % 2000 == 0:
        print(f"[{time.time() - t0:6.0f}s] {i}/{len(K)}", flush=True)
out = ROOT / "paper3_ac_screening" / "results" / f"ac_ref_qlim_{case}_{lam}.npz"
np.savez_compressed(out, K=K, J=J, Vm=Vm, switched=sw)
print("wrote", out, "no solution", int(np.isnan(Vm).any(1).sum()), "switched", int((sw > 0).sum()),
      f"{time.time() - t0:.0f}s")
