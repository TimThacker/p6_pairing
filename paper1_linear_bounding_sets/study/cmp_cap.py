"""Run the search with and without the first-contingency cap; check identical worst values."""
import sys, json, time
import numpy as np
from study import setup, Searcher
from search_cap import CapSearcher
from search_lazy import LazySearcher
name = sys.argv[1]; lams = [float(x) for x in sys.argv[2].split(",")]
native = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else None
c = setup(name, native=native)
R = c["R"]; out = []
for lam in lams:
    t = time.time(); A = Searcher(c, 0.02, lam); ra, _ = A.run(); ta = time.time() - t
    t = time.time(); Bs = (LazySearcher if "lazy" in sys.argv else CapSearcher)(c, 0.02, lam); rb, nimm = Bs.run(); tb = time.time() - t
    va = {k: v[0] for k, v in ra.items() if v[0] > R[k[0]] + 1e-12}
    vb = {k: v[0] for k, v in rb.items() if v[0] > R[k[0]] + 1e-12}
    bad = sum(1 for k in set(va) | set(vb) if k not in va or k not in vb or abs(va[k] - vb[k]) > 1e-8)
    row = dict(lam=lam, evals_base=int(sum(v[2] + v[3] for v in ra.values())),
               evals_cap=int(sum(v[2] + v[3] for v in rb.values())), t_base=ta, t_cap=tb, t_caps=getattr(Bs, "t_caps", 0.0), bound_work=getattr(Bs, "bound_work", None),
               violated=len(va), mismatch=bad, searched_cap=len(rb))
    print(name, row, flush=True); out.append(row)
json.dump(out, open(f"cap_{name.split('/')[-1].replace('.m','')}{'_native' if native is not None else ''}.json", "w"))
