"""Brute-force AC reference for Part F: bus voltage magnitudes of every non-islanding N-1-1 pair.

    uv run python paper3_ac_screening/scripts/f0_acref.py case_illinois200 [lam] [zones=tapped]

Pairs: the non-islanding pairs of ``p6bound.linear.search.setup`` (the pair set of ``ACVoltageSearch``).
Each pair is a float64 sparse Newton solve from the base point (tolerance 1e-11 on the mismatch);
``Vm`` is NaN where Newton does not converge (typically no AC solution near the base point), and
``step`` holds the size of the last Newton step (an error estimate). Writes
``paper3_ac_screening/results/ac_ref_<case>_<lam>.npz`` with ``K``, ``J``, ``Vm`` (pairs x buses), ``step``.

``zones=tapped`` (N2.3): the pairs are every valid pair of breaker-to-breaker sections (:mod:`p6bound.common.zones`), each
solved by :meth:`Polar.newton_outage` (the isolated buses' equations replaced by ``x_i = x_b,i``; their load is
lost). Writes ``ac_ref_<case>_<lam>_zones.npz`` with ``dead`` (isolated buses per pair, ``-1`` padded) as well.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.linear.search import setup  # noqa: E402
from p6bound.nonlinear.polar import Polar  # noqa: E402

args = [a for a in sys.argv[1:] if "=" not in a]
kw = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
case = args[0]
lam = float(args[1]) if len(args) > 1 else 1.0
zones = kw.get("zones", "none")
ROOT = Path(__file__).resolve().parents[2]
t0 = time.time()
if zones == "none":
    cs = setup(case)
    K, J = cs["K"][~cs["island"]].astype(int), cs["J"][~cs["island"]].astype(int)
    p = Polar(lam, name=case, rigorous=False)
else:
    from p6bound.common.zones import Sections  # noqa: E402
    from p6bound.nonlinear.ac import ACCase  # noqa: E402
    sec = Sections(ACCase(lam, name=case))
    K, J = sec.pairs()
    p = Polar(c=sec.c, rigorous=False, elements=sec.secs)
c = p.c
dead = -np.ones((len(K), 64), int)
Vm = np.full((len(K), c.nb), np.nan)
step = np.full(len(K), np.nan)
x0 = p.xb()
for i, (k, j) in enumerate(zip(K, J)):
    if zones == "none":
        Y = c.ybus((int(k), int(j)))[0]
        x, last, ok = p.newton_step(x0, Y, tol=1e-11)
    else:
        x, ok, d = p.newton_outage([int(k), int(j)], tol=1e-11)
        dead[i, :len(d)] = d
        last = 0.0 if ok else np.nan
    if ok:
        th, vm = p.full(x)
        Vm[i] = vm
        step[i] = last
    if i % 2000 == 0:
        print(f"[{time.time() - t0:6.0f}s] {i}/{len(K)}", flush=True)
conv = np.isfinite(Vm).all(1)
out = ROOT / "paper3_ac_screening" / "results" / f"ac_ref_{case}_{lam}{'_zones' if zones != 'none' else ''}.npz"
np.savez_compressed(out, K=K, J=J, Vm=Vm, step=step, dead=dead)
print(f"{case} lam={lam}: pairs {len(K)}, converged {conv.sum()}, last step median {np.nanmedian(step):.1e} "
      f"max {np.nanmax(step):.1e}; {time.time() - t0:.0f}s; wrote {out}")
