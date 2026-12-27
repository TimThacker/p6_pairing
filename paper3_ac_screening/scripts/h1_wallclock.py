"""Wall clock: the screening test against brute-force Newton, per phase, per pair.

    uv run python paper3_ac_screening/scripts/h1_wallclock.py case118 [lams=0.8,1.0,1.2] [n_el=60] [n_pairs=600]
        [n_newton=150] [form=vdiff] [solvers=iter]

Per cell (load scaling ``lam``), on ``n_el`` sampled non-bridge elements and up to ``n_pairs`` of their
non-islanding pairs (the scheme of ``g6_soundness.py``), with the frozen parameters ``ACVoltageSearch.APRIORI[1]``:

* ``setup``: building :class:`APriori` (single-element inverses and boxes), per element;
* ``scan``: :meth:`APriori.pair_theta` (the pair scan, F.9-F.12), per pair;
* ``direct``: :meth:`APriori.pair_direct` (F.13 / F.16) on the pairs the scan misses, per such pair, split into
  forming the dense pair operator (``_gdense``) and the box iteration (``_direct_fixed`` and the box
  coefficients);
* ``newton``: a float64 sparse Newton solve of the pair outage from the base point (mismatch below 1e-8,
  ``Polar.newton_step``) on ``n_newton`` sampled pairs, per pair; ``newton_lu`` is its sparse-LU part only
  (factor and solve of each Newton Jacobian), a floor for any Newton code that factors the Jacobian;
* ``cheap``: the scalar element scan (``gain="element"``, global boxes; C.7), whose per-pair work is a few
  scalar operations on per-element tables: setup per element, scan per pair and coverage;
* ``post_factored`` / ``post_dense``: Newton first, then the proof (:meth:`APriori.pair_post`, H.4) on the
  ``n_newton`` Newton solutions: per pair (without the Newton solve) and the share proved;
* ``c3``: the rigorous pair enclosure from the linear prediction (Theorem C3, :meth:`Polar.enclose`), per pair:
  the cost of a proof per pair without screening.

``solvers``: the box solvers of the direct test to time (``APriori(direct_solver=...)``): ``iter`` (Picard
iteration, the default), ``ray`` (closed-form box, H.2) and ``hybrid`` (ray, then iteration where it misses).

Writes ``paper3_ac_screening/results/h1_wallclock_<case>.json``. Times are wall clock on this machine, single process.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spl

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from g6_soundness_lib import sample_pairs  # noqa: E402

from p6bound.nonlinear.ac import ACCase  # noqa: E402
from p6bound.nonlinear.acsearch import ACVoltageSearch  # noqa: E402
from p6bound.nonlinear.apriori import APriori  # noqa: E402
from p6bound.nonlinear.polar import Polar  # noqa: E402

case = sys.argv[1]
kw = dict(a.split("=") for a in sys.argv[2:])
lams = [float(x) for x in kw.get("lams", "0.8,1.0,1.2").split(",")]
n_el, n_pairs, n_newton = int(kw.get("n_el", 60)), int(kw.get("n_pairs", 600)), int(kw.get("n_newton", 150))
form = kw.get("form", "vdiff")
solvers = kw.get("solvers", "iter").split(",")
TAG = Path(case).stem if case.endswith(".m") else case
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper3_ac_screening" / "results" / f"h1_wallclock_{TAG}{'' if solvers == ['iter'] else '_' + '_'.join(solvers)}.json"
T0 = time.time()
CHEAP = dict(cap_th=0.3, cap_v=0.1, gain="element", form=form)


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


class Timer:
    """Accumulates the wall time of wrapped methods of one object."""

    def __init__(self, obj, names):
        self.t = dict.fromkeys(names, 0.0)
        for nm in names:
            f = getattr(obj, nm)

            def wrap(*a, _f=f, _nm=nm, **k):
                s = time.perf_counter()
                try:
                    return _f(*a, **k)
                finally:
                    self.t[_nm] += time.perf_counter() - s
            setattr(obj, nm, wrap)


def newton_times(c, p, K, J):
    pn = Polar(c=c, rigorous=False)
    x0 = pn.xb()
    tn, tlu, its, conv, X, cv = [], [], [], 0, [], []
    for k, j in zip(K, J):
        Y = c.ybus((int(k), int(j)))[0].tocsr()
        s = time.perf_counter()
        x, n_it, lu, ok = x0.copy(), 0, 0.0, False
        for _ in range(30):
            F = pn.mismatch(x, Y)
            if np.abs(F).max() < 1e-8:
                ok = True
                break
            Jc = pn.jac(x, Y, sparse=True).tocsc()
            s2 = time.perf_counter()
            dx = spl.splu(Jc).solve(F)
            lu += time.perf_counter() - s2
            n_it += 1
            if not np.all(np.isfinite(dx)) or np.abs(dx).max() > 10:
                break
            x = x - dx
        tn.append(time.perf_counter() - s)
        tlu.append(lu)
        its.append(n_it)
        conv += ok
        X.append(x)
        cv.append(ok)
    return (dict(newton=float(np.mean(tn)), newton_lu=float(np.mean(tlu)), newton_iters=float(np.mean(its)),
                 newton_converged=conv / max(1, len(K))), np.array(X), np.array(cv))


def run_direct(ap, K, J, m):
    tm = Timer(ap, ["_gdense", "_direct_fixed", "term_coef"])
    s = time.perf_counter()
    okd = ap.pair_direct(K[m], J[m])[0] if len(m) else np.zeros(0, bool)
    t = time.perf_counter() - s
    n = max(1, len(m))
    return okd, dict(direct=t / n, direct_operator=tm.t["_gdense"] / n, direct_iteration=tm.t["_direct_fixed"] / n,
                     direct_box_coef=tm.t["term_coef"] / n)


rng = np.random.default_rng(0)
rows = []
el = K = J = None
for lam in lams:
    row = dict(lam=lam)
    try:
        c = ACCase(lam, name=case)
        p = Polar(c=c, rigorous=True)
        if el is None:
            el, K, J = sample_pairs(c, rng, n_el, n_pairs)
            sel = np.sort(rng.choice(len(K), min(n_newton, len(K)), replace=False))
            log(TAG, "nb", c.nb, "branches", c.nl, "elements", len(el), "pairs", len(K))
        row.update(nb=int(c.nb), branches=int(c.nl), elements=len(el), pairs=len(K))
        for name in solvers:
            extra = dict(direct_solver=name)
            s = time.perf_counter()
            ap = APriori(p, **dict(ACVoltageSearch.APRIORI[1], form=form, dense=True, **extra), elements=el)
            t_setup = time.perf_counter() - s
            s = time.perf_counter()
            ok = ap.pair_theta(K, J)[0]
            t_scan = time.perf_counter() - s
            m = np.flatnonzero(~ok)
            s = time.perf_counter()
            ap._direct_tables()
            t_tables = time.perf_counter() - s
            okd, td = run_direct(ap, K, J, m)
            cov = (ok.sum() + okd.sum()) / len(K)
            row[name] = dict(setup_per_element=t_setup / len(el), scan=t_scan / len(K), direct_tables=t_tables,
                             covered_scan=float(ok.mean()), covered=float(cov), n_direct=int(len(m)), **td)
            log(lam, name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row[name].items()})
        # the cheapest tier: the scalar element scan of C.7 / F.9 (per-element tables, O(1) work per pair)
        s = time.perf_counter()
        ap0 = APriori(p, **CHEAP, elements=el)
        t0s = time.perf_counter() - s
        s = time.perf_counter()
        ok0 = ap0.pair_theta(K, J)[0]
        row["cheap"] = dict(setup_per_element=t0s / len(el), scan=(time.perf_counter() - s) / len(K),
                            covered=float(ok0.mean()))
        log(lam, "cheap", {k: round(v, 5) for k, v in row["cheap"].items()})
        s = time.perf_counter()
        p.enclose(K[sel], J[sel])
        row["c3"] = (time.perf_counter() - s) / len(sel)
        nt, X, conv = newton_times(c, p, K[sel], J[sel])
        row.update(nt)
        # Newton first, then the proof (H.4), on the Newton solutions of the sample
        apd = ap if solvers[-1] == "iter" else APriori(p, **dict(ACVoltageSearch.APRIORI[1], form=form, dense=True),
                                                        elements=el)
        for dense in (False, True):
            s = time.perf_counter()
            okp, _ = apd.pair_post(K[sel], J[sel], X, dense=dense)
            okp &= conv
            row["post_dense" if dense else "post_factored"] = dict(post=(time.perf_counter() - s) / len(sel),
                                                                   covered=float(okp.mean()))
        log(lam, {k: (round(row[k], 4) if isinstance(row[k], float) else row[k])
                  for k in ("c3", "newton", "newton_lu", "newton_iters", "newton_converged", "post_factored",
                            "post_dense")})
    except Exception as exc:                             # record, never invent
        row.update(failed=repr(exc))
        log(lam, "FAILED", repr(exc))
    rows.append(row)
    OUT.write_text(json.dumps(dict(case=TAG, form=form, n_el=n_el, n_pairs=n_pairs, n_newton=n_newton, cells=rows),
                              indent=1, default=float))
log("wrote", OUT)
