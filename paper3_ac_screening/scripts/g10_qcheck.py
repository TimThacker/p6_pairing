"""Screened-out pairs under generator reactive limits: the Q-consistency check (Proposition G1) against Newton.

    uv run python paper3_ac_screening/scripts/g10_qcheck.py case118 [form=terminal] [lams=1.0] [n_el=150] [n_pairs=3000]
        [n_check=200] [seed=0]

Per load level, on the base re-solved with limits (``ACCase(qlim=True)``): the direct pair test
(:meth:`APriori.pair_direct`, ``full=True``) on sampled non-islanding pairs, then :class:`p6bound.nonlinear.qlim.QCheck`.
For sampled screened-out pairs (both outcomes of the check):

* the fixed-type Newton solution: its PV reactive injections must lie in the guaranteed Q enclosure, and its
  PQ voltages within the voltage bound;
* the limited Newton solution (:func:`p6bound.nonlinear.qlim.newton_qlim`): for Q-consistent pairs it must switch
  nothing (the claim of G1); for the others, how often it does.

Writes ``paper3_ac_screening/results/g10_qcheck_<case>[_<form>].json``.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.nonlinear.ac import ACCase  # noqa: E402
from p6bound.nonlinear.acsearch import ACVoltageSearch  # noqa: E402
from p6bound.nonlinear.apriori import APriori  # noqa: E402
from p6bound.nonlinear.polar import Polar  # noqa: E402
from p6bound.nonlinear.qlim import QCheck, newton_qlim, q_inj  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
case = sys.argv[1]
kw = dict(a.split("=") for a in sys.argv[2:])
form = kw.get("form", "terminal")
lams = [float(x) for x in kw.get("lams", "1.0").split(",")]
n_el, n_pairs, n_check = int(kw.get("n_el", 150)), int(kw.get("n_pairs", 3000)), int(kw.get("n_check", 200))
seed = int(kw.get("seed", 0))
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper3_ac_screening" / "results" / f"g10_qcheck_{case}{'' if form == 'terminal' else '_' + form}.json"
T0 = time.time()
CERT = dict(ACVoltageSearch.APRIORI[1], form=form)


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


from g6_soundness_lib import sample_pairs  # noqa: E402

rng = np.random.default_rng(seed)
rows = []
el = K = J = None
for lam in lams:
    t0 = time.time()
    c = ACCase(lam, name=case, qlim=True)
    p = Polar(c=c, rigorous=True)
    if el is None:
        el, K, J = sample_pairs(c, rng, n_el, n_pairs)
        log(case, "elements", len(el), "pairs", len(K))
    ap = APriori(p, **CERT, elements=el)
    ok, bound, T, B, R, YH, IO = ap.pair_direct(K, J, full=True)
    qc = QCheck(ap)
    qok, qlo_, qhi_ = qc.check(K, J, T, B, R, YH, IO)
    qok &= ok
    row = dict(lam=lam, held_in_base=len(c.held), pairs=len(K), certified=float(ok.mean()),
               q_consistent=float(qok.mean()), q_consistent_of_certified=float(qok[ok].mean()) if ok.any() else 0.0,
               t_cert=round(time.time() - t0, 1))
    cert = np.flatnonzero(ok)
    sel = cert[np.sort(rng.choice(len(cert), min(n_check, len(cert)), replace=False))] if len(cert) else cert
    _, dL, _, _, _ = p.enclose(K[sel], J[sel])
    x0 = c.x_of(c.V0)
    viol_v, viol_q, sw_claimed, sw_other, n_other, nonconv = [], [], [], 0, 0, 0
    for q, i in enumerate(sel):
        k, j = int(K[i]), int(J[i])
        Y = c.ybus((k, j))[0]
        x, conv, _ = c.newton(Y, x0, tol=1e-11)
        if not conv:
            nonconv += 1
            continue
        V = c.V_of(x)
        dv = np.abs(np.abs(V[p.pq]) - p.vm[p.pq] - dL[q, p.nth:])
        if np.any(dv > bound[i] + 1e-9):
            viol_v.append([k, j])
        Q = q_inj(c, Y, V)[qc.pvb]
        if np.any((Q < qlo_[i] - 1e-9) | (Q > qhi_[i] + 1e-9)):
            viol_q.append([k, j])
        _, convl, _, _, nsw = newton_qlim(c, Y, x, tol=1e-10)
        if qok[i]:
            if nsw:
                sw_claimed.append([k, j])
        else:
            n_other += 1
            sw_other += int(nsw > 0)
    row.update(checked=len(sel), newton_failed=nonconv, voltage_violations=viol_v, q_enclosure_violations=viol_q,
               switched_though_consistent=sw_claimed, checked_inconsistent=n_other,
               inconsistent_that_switch=sw_other, seconds=round(time.time() - t0, 1))
    log(lam, row)
    rows.append(row)
    OUT.write_text(json.dumps(dict(case=case, form=form, cert={k: (list(v) if isinstance(v, tuple) else v)
                                                                for k, v in CERT.items()}, cells=rows), indent=1))
