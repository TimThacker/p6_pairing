"""Part F study: AC-exact minimum bounding set for voltage criteria, against brute-force AC (F-T1, F-T2).

    uv run python paper3_ac_screening/scripts/f1_acsearch.py 1.0                         # IEEE 118
    uv run python paper3_ac_screening/scripts/f1_acsearch.py 0.8 eps=0.1 theta_q=0.9
    uv run python paper3_ac_screening/scripts/f1_acsearch.py 1.0 case=case_illinois200 boxes=element form=vdiff
    uv run python paper3_ac_screening/scripts/f1_acsearch.py 1.0 zones=tapped                 # N2.3: section pairs
    uv run python paper3_ac_screening/scripts/f1_acsearch.py 1.0 zones=tapped pipeline=direct brute=1   # H.12, timed

References:
* IEEE 118: ``paper1_linear_bounding_sets/results/ac_loads_<lam>.npz`` (float32 AC bus voltages of every pair; ``tol`` 1e-6);
* other cases: ``paper3_ac_screening/results/ac_ref_<case>_<lam>.npz`` from ``f0_acref.py`` (float64; ``tol`` 1e-8);
* ``zones=tapped`` (N2.3, breaker-to-breaker sections by the tap rule of :mod:`p6bound.common.zones`):
  ``paper3_ac_screening/results/ac_ref_<case>_<lam>_zones.npz`` from ``f0_acref.py ... zones=tapped`` (float64; ``tol`` 1e-8).

``pipeline=direct`` (H.12): the direct pipeline of ``ACVoltageSearch`` (keys from the dense direct test, evaluations
by Newton, ``evaluation=newton`` (default), or by Newton and the post-solve proof, ``evaluation=proof``); default
``partf``. ``brute=1`` also times Newton on every pair
(``Polar.newton_outage``, the same Newton the direct pipeline uses) in the same process, so the two can be compared;
run it with ``OMP_NUM_THREADS=1`` for the one-core comparison of H.9. Times are process CPU seconds.

``thermal=1`` (H.13; with ``pipeline=direct brute=1``): the branch MVA criteria as well, against the flows of the
brute-force Newton solves of the same run (``acadjust.ac_ratings``; ratings exist for IEEE 118 and ACTIVSg200).

``boxes``, ``form``: the C4 variant (``form`` for every screening test of ``ACVoltageSearch.APRIORI``, ``boxes``
for the first). Writes
``paper3_ac_screening/results/f1_<case>_<lam>[_<boxes>_<form>].json``.
"""
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
from p6bound.linear.hitting import min_hitting_set  # noqa: E402
from p6bound.nonlinear.acsearch import ACVoltageSearch, brute_force_voltage  # noqa: E402

lam = float(sys.argv[1])
opt = dict(a.split("=") for a in sys.argv[2:])
eps, theta_q = float(opt.get("eps", 0.1)), float(opt.get("theta_q", 0.9))
case = opt.get("case", "case118")
qlim = opt.get("qlim", "0") == "1"                  # generator reactive limits (F.14)
zones = opt.get("zones", "none")
ROOT = Path(__file__).resolve().parents[2]
elements = None
if zones != "none":
    from p6bound.common.zones import tapped_sections  # noqa: E402
    from p6bound.nonlinear.ac import ACCase  # noqa: E402
    elements = tapped_sections(ACCase(lam, name=case))
    d = np.load(ROOT / "paper3_ac_screening" / "results" / f"ac_ref_{case}_{lam}_zones.npz")
    tol = 1e-8
elif qlim:
    d = np.load(ROOT / "paper3_ac_screening" / "results" / f"ac_ref_qlim_{case}_{lam}.npz")
    tol = 1e-8
elif case == "case118":
    d = np.load(ROOT / "paper1_linear_bounding_sets" / "results" / f"ac_loads_{lam}.npz")
    tol = 1e-6
else:
    d = np.load(ROOT / "paper3_ac_screening" / "results" / f"ac_ref_{case}_{lam}.npz")
    tol = 1e-8
K, J, Vm = d["K"].astype(int), d["J"].astype(int), d["Vm"].astype(float)
apk = [dict(a) for a in ACVoltageSearch.APRIORI]
tag = ""
if "boxes" in opt or "form" in opt:                 # form: every screening test; boxes: the first one
    for a in apk:
        a["form"] = opt.get("form", "terminal")
    apk[0]["boxes"] = opt.get("boxes", "global")
    tag = f"_{apk[0]['boxes']}_{apk[0]['form']}"

pipeline = opt.get("pipeline", "partf")
t0 = time.time()
c0 = time.process_time()
qswitch = opt.get("qswitch", "1") == "1"            # F.15: directional Q check and switched-base screening
S = ACVoltageSearch(lam, name=case, K=K, J=J, eps=eps, theta_q=theta_q, apriori=None if pipeline == "direct" else apk,
                    qlim=qlim, qswitch=qswitch, qswitch_min=int(opt.get("qswitch_min", 50)), elements=elements,
                    pipeline=pipeline, evaluation=opt.get("evaluation", "newton"),
                    thermal=opt.get("thermal", "0") == "1")
if pipeline == "direct":
    apk = [S.DIRECT]
    tag = "_direct" + ("_proof" if S.evaluation == "proof" else "")
if elements is not None:
    tag += "_zones"
if S.thermal:
    tag += "_thermal"
    assert opt.get("brute", "0") == "1", "thermal=1 takes its reference from brute=1"
if qlim:
    tag += "_qlim" + ("_f15" if qswitch else "")
res = S.run(tie_tol=tol)  # ties at the reference's resolution
t_search = time.time() - t0
cpu_search = time.process_time() - c0
cpu_brute = None
if opt.get("brute", "0") == "1":                    # Newton on every pair, same process and Newton code
    c1 = time.process_time()
    sols = [S.p.newton_outage([int(k), int(j)], tol=1e-11)[:2] for k, j in zip(S.K, S.J)]
    cpu_brute = time.process_time() - c1
    if S.thermal:                                   # reference flows from the same solves (not timed)
        Fl = np.full((len(S.K), S.case.nl), np.nan)
        for i, ((x, ok), br) in enumerate(zip(sols, S._out_branches(S.K, S.J))):
            if ok:
                Fl[i] = S.flows(x, br)
    print(f"CPU: search {cpu_search:.1f} s, brute force {cpu_brute:.1f} s (x{cpu_brute / cpu_search:.2f})")


def compare(res, bf, border):
    """Search against brute force for one family of criteria: violated sets, argbest in ties, minimum sets."""
    bf = {k: v for k, v in bf.items() if k not in border}  # the reference cannot decide these
    viol_s = {key for key, r in res.items() if r.status == "violated"} - border
    viol_b = set(bf)
    mism = []
    for key in sorted(viol_s | viol_b):
        r = res[key]
        if key not in viol_b or key not in viol_s:
            mism.append(dict(criterion=key, search=r.status, brute="violated" if key in viol_b else "not violated"))
            continue
        if bf[key][1] not in r.ties:
            mism.append(dict(criterion=key, issue="brute argbest not in search ties", argbest=bf[key][1]))
    ts = [res[k].ties for k in sorted(viol_s)]
    tb = [bf[k][2] for k in sorted(viol_b)]
    return viol_s, viol_b, mism, ts, tb


resv = {k: r for k, r in res.items() if r.kind == "voltage"}
bf, no_ac, border = brute_force_voltage(Vm, K, J, S.pq, S.vlo, S.vhi, tol=tol)
status = Counter(r.status for r in resv.values())
viol_s, viol_b, mism, ties_s, ties_b = compare(resv, bf, border)
uncert = [(int(S.K[i]), int(S.J[i])) for i in np.flatnonzero(S.tier == -1)]
size_s = min_hitting_set(ties_s) if ties_s else 0
size_b = min_hitting_set(ties_b) if ties_b else 0
thermal_out = None
if S.thermal:
    nl = S.case.nl
    resf = {("flow", k[1]): r for k, r in res.items() if r.kind == "flow"}
    bff, _, bordf = brute_force_voltage(Fl, K, J, np.arange(nl), np.full(nl, -np.inf), S.ratings, tol=tol)
    bff = {("flow", m): v for (m, sg), v in bff.items()}
    bordf = {("flow", m) for m, sg in bordf}
    vf_s, vf_b, mism_f, tf_s, tf_b = compare(resf, bff, bordf)
    thermal_out = dict(criteria=len(resf), statuses=dict(Counter(r.status for r in resf.values())),
                       violated_search=len(vf_s), violated_brute=len(vf_b), mismatches=mism_f,
                       borderline=sorted(m for _, m in bordf),
                       S_min_search=min_hitting_set(tf_s) if tf_s else 0,
                       S_min_brute=min_hitting_set(tf_b) if tf_b else 0,
                       S_min_all_search=min_hitting_set(ties_s + tf_s) if ties_s + tf_s else 0,
                       S_min_all_brute=min_hitting_set(ties_b + tf_b) if ties_b + tf_b else 0)
    pr = S.capped & ~np.isnan(Fl).any(1)              # soundness of the flow keys on every proved pair
    kf = S.key_hi[pr, len(S.pq):]
    thermal_out.update(key_checked_pairs=int(pr.sum()), key_violations=int((kf < Fl[pr]).sum()),
                       key_gap_median=float(np.median(kf - Fl[pr])),
                       key_gap_over_rating_median=float(np.median((kf - Fl[pr]) / S.ratings[None])))
    print("thermal:", thermal_out)
per_crit = [r.n_weak + r.n_capped for r in res.values()]
cnt = S.counts()
out = dict(case=case, lam=lam, zones=zones, sections=None if elements is None else len(elements),
           pairs_with_dead_buses=len(getattr(S, "dead", {})), eps=eps, theta_q=theta_q,
           apriori=[{k: (list(v) if isinstance(v, tuple) else v) for k, v in a.items()} for a in apk],
           tol=tol, counts=cnt, seconds_total=round(t_search, 1), pipeline=pipeline,
           cpu_search=round(cpu_search, 1), cpu_brute=None if cpu_brute is None else round(cpu_brute, 1),
           speedup=None if cpu_brute is None else round(cpu_brute / cpu_search, 2),
           criteria=len(resv), statuses=dict(status), thermal=thermal_out,
           violated_search=len(viol_s), violated_brute=len(viol_b),
           S_min_search=size_s, S_min_brute=size_b, mismatches=mism, borderline=sorted(border),
           # remaining pairs without an enclosure are flagged set members, outside S_min_*
           uncertified=uncert, brute_no_ac=no_ac,
           pops_per_criterion=dict(median=float(np.median(per_crit)), max=int(max(per_crit)),
                                   total=int(sum(per_crit))),
           pairs_evaluated=cnt["evaluated"], pairs_total=len(K), pairs_prescreened=cnt.get("prescreened", 0),
           q_consistent=getattr(S, "n_qok", None), qswitch_groups=getattr(S, "qswitch_info", None),
           brute_pair_evaluations=len(K),
           records=[dict(kind=r.kind, bus=r.bus, s=r.s, status=r.status, lower=r.lower, upper=r.upper, limit=r.limit,
                         argbest=r.argbest, ties=r.ties, n_weak=r.n_weak, n_capped=r.n_capped)
                    for r in res.values()])
print({k: v for k, v in out.items() if k != "records"})
p = ROOT / "paper3_ac_screening" / "results" / f"f1_{case}_{lam}{tag}.json"
p.write_text(json.dumps(out, indent=1, default=float))
print("wrote", p)
