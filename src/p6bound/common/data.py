"""Access to the paper's stored study results in ``paper1_linear_bounding_sets/results/`` (copied from ``P6_bounding/results``).

``load("results_case118")`` returns the parsed JSON (or the ``NpzFile`` for ``.npz``).
:data:`CATALOG` describes every file; ``paper1_linear_bounding_sets/results/README.md`` is generated from it.
The helpers at the bottom rebuild the paper's tables from the raw records.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

__all__ = ["DATA_DIR", "CATALOG", "path", "load", "table_I", "table_II", "table_III",
           "SYSTEMS_DC", "SYSTEMS_E"]


def _find_data_dir():
    env = os.environ.get("P6BOUND_DATA")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "paper1_linear_bounding_sets" / "results"
        if (cand / "results_case118.json").exists():
            return cand
    return Path.cwd() / "paper1_linear_bounding_sets" / "results"


DATA_DIR = _find_data_dir()

#: DC thermal result files by paper system name.
SYSTEMS_DC = {
    "IEEE 118": "case118",
    "ACTIVSg200": "case_illinois200",
    "PEGASE 1354": "case1354pegase",
    "PEGASE 2869": "case2869pegase",
}
#: Energy-model (voltage) result files by paper system name.
SYSTEMS_E = {
    "IEEE 118": "eres_case118_ch",
    "ACTIVSg200": "eres_case_illinois200_ch",
    "PEGASE 1354": "eres_case1354pegase_ch",
    "ACTIVSg2000": "eres_case_ACTIVSg2000_ch",
    "PEGASE 2869": "eres_case2869pegase_ch",
}


def path(name):
    """Full path of a data file; ``name`` may omit the ``.json`` extension."""
    p = DATA_DIR / name
    if p.exists():
        return p
    for ext in (".json", ".npz", ".txt"):
        if (DATA_DIR / (name + ext)).exists():
            return DATA_DIR / (name + ext)
    raise FileNotFoundError(f"{name} not found in {DATA_DIR}")


def load(name):
    """Load a JSON or NPZ result file by name."""
    p = path(name)
    if p.suffix == ".npz":
        return np.load(p, allow_pickle=False)
    if p.suffix == ".json":
        return json.loads(p.read_text())
    return p.read_text()


# --------------------------------------------------------------------------- catalog
CATALOG = {
    # ---- DC thermal (paper Sec. VIII-A to VIII-E) ----
    "results_<case>.json": (
        "paper1_linear_bounding_sets/study/run_all.py, run_rest.py, merge2869.py",
        "DC thermal study per system. Keys: structure (buses, branches, E, pairs, island_pairs, "
        "bridges), budget_max_err (Theorem 2 identity), strong_counts[eps] (strong pairs and the "
        "Theorem 2 count), runs[] (one per loading lam and eps: criteria, immune_elements, "
        "searched, violated, evals_weak, evals_strong, n_strong, S_search, and where brute force "
        "ran: bf_violated, viol_pairs, nonisland_pairs, bf_flow_evals, t_brute, S_min, max_ties, "
        "mismatches), per_criterion[] = [m, sigma, n_weak, n_strong, work bound (-1 if not "
        "finite), mu, rho] at lam=0.8, eps=0.02, resid_sample[] = [|c|, |interaction|/(xi(|Sk|+|Sj|))]."),
    "resid_l2_<case>.json": (
        "paper1_linear_bounding_sets/study/resid_l2.py",
        "Random triples for Fig. 2: x = |c_kj|, y = |interaction| / (xi_m ||(S_k,S_j)||), "
        "max_ratio = max y / bound."),
    "work_<case>_0.1.json": (
        "paper1_linear_bounding_sets/study/workbound.py",
        "Per criterion at eps = 0.1: [m, sigma, n_weak, n_strong, Prop. 2 bound, mu, rho, "
        "pre-search count]."),
    "table_numbers.json": ("paper1_linear_bounding_sets/study/make_tables2.py",
                           "Numbers quoted in the thermal text (evaluations, reductions, times)."),
    "kt_<case>.json, kt_compare.json": (
        "paper1_linear_bounding_sets/study/kt_filter.py, kt_compare.py",
        "Reimplemented Kaplunovich-Turitsyn filter and the comparison (Sec. VIII-D)."),
    "native_ACTIVSg200.json, native_ACTIVSg2000.json": (
        "paper1_linear_bounding_sets/study/native_study.py", "Native RATE_A runs (Sec. VIII-E)."),
    "multicase_<case>.json": (
        "paper1_linear_bounding_sets/study/multicase.py",
        "Envelope over four study cases: per-case S*, sum_S, S_envelope (Sec. VIII-E)."),
    "struct_ACTIVSg2000.json": ("paper1_linear_bounding_sets/study/struct2000.py",
                                "Coupling structure and Theorem 2 counts for ACTIVSg2000."),
    "cap_<case>.json": ("paper1_linear_bounding_sets/study/search_cap.py, cmp_cap.py",
                        "Negative result: adding the filter's first-contingency cap (<1% change)."),
    "redispatch_<lam>[_shed].json": (
        "paper1_linear_bounding_sets/study/redispatch.py",
        "Adjustment between contingencies, IEEE 118 (Sec. VI, VIII-F). results[] per first "
        "contingency k: status (pass / secured / fail), rows, iters, witness_j, witness_rows."),
    # ---- voltage, energy model (Sec. V-B, VIII-G) ----
    "eres_<case>_ch.json / _ser.json": (
        "paper1_linear_bounding_sets/study/esearch.py",
        "Energy model per system (ch = charging removed with the line, ser = series only): "
        "A_min_eig, cosine statistics, brute force (violated, S_min, bf_evals, violating_pairs), "
        "bound check (bound_violations, bound_max_ratio) and search[] per eps (evals, "
        "pair_solves, reduction, mismatches)."),
    "etable_summary.json": ("paper1_linear_bounding_sets/study/make_etable.py", "Rows of Table II."),
    "estudy_118.json": ("paper1_linear_bounding_sets/study/estudy.py",
                        "IEEE 118: energy model structure, bound validity, AC fidelity vs rev3 "
                        "linearization (Gamma statistics)."),
    "ethermal_118.json": ("paper1_linear_bounding_sets/study/ethermal.py",
                          "IEEE 118: thermal criteria in the energy model vs AC and DC."),
    "coll2000.json": ("paper1_linear_bounding_sets/study/coll2000.py",
                      "ACTIVSg2000 pairs flagged by the inertia test: [k, j, buses..., c, AC converged]."),
    "remainder_check_118.json": ("paper1_linear_bounding_sets/study/remainder_check.py",
                                 "AC minus energy-model voltage error vs a priori indicators (Discussion)."),
    # ---- earlier voltage models (rev3) ----
    "vres_<TAG>_linearized.json": ("paper1_linear_bounding_sets/study/vsearch.py",
                                   "Power-mismatch linearization voltage study (rev3)."),
    "vres_dec_<case>.json": ("paper1_linear_bounding_sets/study/vdec.py", "Decoupled B'' voltage study (rev3)."),
    "vtable_summary.json, vcompare.json, vdiag.json": (
        "paper1_linear_bounding_sets/study/make_vtables.py, vcompare.py, vdiag.py",
        "Rev3 voltage table numbers, linear-model accuracy, B'' shunt diagnostic."),
    "vac2.json": ("paper1_linear_bounding_sets/study/vac2.py",
                  "AC voltage minimum sets vs the two rev3 linear models (Table III rows)."),
    # ---- AC (Sec. VII, VIII-H) ----
    "ac_summary_<lam>.json": ("paper1_linear_bounding_sets/study/ac_study.py, ac_analyze.py",
                              "Per-pair Newton-Kantorovich guarantees on all IEEE 118 pairs."),
    "ac_refine_<lam>.json": ("paper1_linear_bounding_sets/study/ac_refine.py",
                             "AC minimum sets from the guarantees alone."),
    "ac_classic.json": ("paper1_linear_bounding_sets/study/ac_classic.py",
                        "Classical max-norm Kantorovich test (vacuous: median h = 52)."),
    "ac_n1.json": ("paper1_linear_bounding_sets/study/ac_n1.py",
                   "AC N-1 maxima and base voltages; R = AC MVA ratings."),
    "ac_loads_<lam>.npz": ("paper1_linear_bounding_sets/study/ac_loads.py",
                           "AC solution of every pair: S (pairs x branches, MVA p.u.), "
                           "Vm (pairs x buses), K, J (pair indices)."),
    "ac_dcguided.json": ("paper1_linear_bounding_sets/study/ac_dcguided.py",
                         "Rank of the AC worst pair in the DC ordering (60/67, 109/136)."),
    "logs/": ("all of the above", "Run logs."),
    "superseded/": ("paper1_linear_bounding_sets/study/superseded/",
                    "Outputs replaced in rev3 (tie sets truncated at 50, relative voltage limits)."),
}


# --------------------------------------------------------------------------- tables
def table_I(eps=0.02):
    """Rows of paper Table I (DC thermal, effect of loading)."""
    rows = []
    for sysname, case in SYSTEMS_DC.items():
        d = load(f"results_{case}")
        for r in d["runs"]:
            if abs(r["eps"] - eps) > 1e-12 or "bf_flow_evals" not in r:
                continue
            ev = r["evals_weak"] + r["evals_strong"]
            rows.append(dict(system=sysname, lam=r["lam"], violated=r["violated"],
                             violating_pairs=r["viol_pairs"], S_min=r["S_min"],
                             search_evals=ev, brute_evals=r["bf_flow_evals"],
                             reduction=r["bf_flow_evals"] / ev, S_search=r["S_search"],
                             t_search=r["t_search"], t_brute=r["t_brute"],
                             mismatches=r["mismatches"], max_ties=r.get("max_ties")))
    return rows


def table_II():
    """Rows of paper Table II (voltage criteria in the energy model, lam = 1.0, eps = 0.02)."""
    rows = []
    summ = load("etable_summary")
    for sysname, f in SYSTEMS_E.items():
        recs = [r for r in load(f) if abs(r["lam"] - 1.0) < 1e-9]
        if not recs:
            continue
        r = recs[0]
        s = [x for x in r["search"] if abs(x["eps"] - 0.02) < 1e-9][0]
        # The paper's unit is pairs x PQ buses (one evaluation gives both voltage limits of a
        # bus). The raw record counts pairs x criteria, which is up to twice as large.
        nchk = summ[sysname]["nchk"]
        rows.append(dict(system=sysname, criteria=r["criteria"], violated=r.get("violated"),
                         violating_pairs=r.get("violating_pairs"), S_min=r.get("S_min"),
                         strong_frac=s["strong_frac"], solved_frac=s["pair_solves"] / r["pairs"],
                         search_evals=s["evals"], brute_evals=nchk,
                         reduction=nchk / s["evals"],
                         brute_evals_criteria=r.get("bf_evals"),
                         reduction_criteria=s.get("reduction"),
                         t_search=s["t_search"] + r["t_cos"],
                         t_brute=r.get("t_brute"), mismatches=s.get("mismatches"),
                         A_min_eig=r["A_min_eig"], cos_median=r["cos_median"],
                         cos_p99=r["cos_p99"], bound_max_ratio=r.get("bound_max_ratio")))
    return rows


def table_III():
    """Model-vs-AC voltage numbers behind paper Table III (IEEE 118)."""
    es = load("estudy_118")
    vac = load("vac2")
    out = {}
    for lam in ("0.8", "1.0"):
        out[lam] = dict(AC=dict(violated=vac[lam]["AC_violated"], low=vac[lam]["AC_low"],
                                high=vac[lam]["AC_high"], S=vac[lam]["AC_S"]),
                        energy=es[lam]["E_charging"]["fid"],
                        linearized=vac[lam]["models"]["linearized"],
                        decoupled=vac[lam]["models"]["decoupled"])
    return out
