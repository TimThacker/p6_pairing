"""Part E study: corrective SC-OPF (DC) over every first contingency, swept over kappa.

    uv run python paper2_beyond_branches/scripts/e1_scopf.py case118 1.0
    uv run python paper2_beyond_branches/scripts/e1_scopf.py case_illinois200 1.0 kappas=1.0,1.2

Writes paper2_beyond_branches/results/e1_<case>_<lam>.json: one record per (kappa, k) plus a summary.
Options (key=value): kappas, ramp, ramp2, rho, shed_cost, step (every step-th first
contingency; for large cases). ``name`` may be a MATPOWER .m path (needs the activsg2000 extra).
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

from p6bound.linear.scopf import CorrectiveSCOPF
from p6bound.linear.search import setup

name, lam = sys.argv[1], float(sys.argv[2])
opt = dict(a.split("=") for a in sys.argv[3:])
kappas = [float(x) for x in opt.get("kappas", "1.0,1.1,1.2,1.3").split(",")]
kw = dict(ramp=float(opt.get("ramp", 0.1)), ramp2=float(opt.get("ramp2", 0.1)),
          rho=float(opt.get("rho", 1e-3)), shed_cost=float(opt.get("shed_cost", 1000.0)))

c = setup(name)
step = int(opt.get("step", 1))
ks = c["E"][::step]
stem = Path(name).stem
out = dict(case=stem, lam=lam, options=dict(kw, step=step), n_first=len(ks), runs=[])
for kappa in kappas:
    t = time.time()
    res = CorrectiveSCOPF(c=c, lam=lam, kappa=kappa, **kw).run(ks)
    t = time.time() - t
    recs = [r.summary() for r in res]
    summ = dict(kappa=kappa, seconds=round(t, 2), per_first=round(t / max(len(res), 1), 3),
                statuses=dict(Counter(r.status for r in res)),
                total_cost=float(sum(r.cost or 0.0 for r in res)),
                max_residual=max(r.max_residual for r in res))
    print(summ)
    out["runs"].append(dict(summary=summ, records=recs))

suffix = "" if step == 1 else f"_step{step}"
p = Path(__file__).resolve().parents[2] / "paper2_beyond_branches" / "results" / f"e1_{stem}_{lam}{suffix}.json"
p.write_text(json.dumps(out, indent=1))
print("wrote", p)
