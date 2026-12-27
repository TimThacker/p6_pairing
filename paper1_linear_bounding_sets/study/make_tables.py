import json
import numpy as np

CASES = [("case118", "IEEE 118"), ("case_illinois200", "ACTIVSg200"),
         ("case1354pegase", "PEGASE 1354"), ("case2869pegase", "PEGASE 2869")]
LAM0, EPS0 = 0.8, 0.02
T = "/home/user/paper/tables/"
import os; os.makedirs(T, exist_ok=True)
R = {}
for n, _ in CASES:
    try: R[n] = json.load(open(f"/home/user/study/results_{n}.json"))
    except FileNotFoundError: pass


def fmt(x):
    if isinstance(x, float) and not x.is_integer():
        return f"{x:.1f}"
    x = int(round(x))
    return f"{x:,}".replace(",", "{,}")


def sci(x):
    e = int(np.floor(np.log10(x))); m = x / 10**e
    return f"${m:.1f}\\times10^{{{e}}}$"


# Table: systems and coupling structure
rows = []
for n, lab in CASES:
    if n not in R: continue
    d = R[n]
    sc = d["strong_counts"]
    rows.append(f"{lab} & {fmt(d['buses'])} & {fmt(d['branches'])} & {fmt(d['E'])} & {fmt(d['pairs'])} & {fmt(d['island_pairs'])} "
                f"& {fmt(sc['0.1']['ordered_delta'])} & {sci(sc['0.1']['bound'])} & {sci(max(d['budget_max_err'],1e-16))} \\\\")
open(T + "tab_systems.tex", "w").write("\n".join(rows) + "\n")

# Table: main results at LAM0, EPS0
rows = []
for n, lab in CASES:
    if n not in R: continue
    d = R[n]
    r = [x for x in d["runs"] if abs(x["lam"] - LAM0) < 1e-9 and abs(x["eps"] - EPS0) < 1e-9][0]
    ev = r["evals_weak"] + r["evals_strong"]
    brute = (d["pairs"] - d["island_pairs"]) * d["branches"]
    smin = r.get("S_min", None)
    vp = r.get("viol_pairs", None)
    rows.append(f"{lab} & {fmt(r['criteria'])} & {fmt(2*r['immune_elements'])} & {fmt(r['violated'])} & "
                f"{fmt(vp) if vp is not None else '--'} & {fmt(smin) if smin is not None else fmt(r['S_search'])} & "
                f"{sci(ev)} & {sci(brute)} & {fmt(brute/ev)} & {r.get('mismatches','--')} \\\\")
open(T + "tab_results.tex", "w").write("\n".join(rows) + "\n")

# Table: loading sweep for the largest fully verified case
rows = []
for n, lab in CASES:
    if n not in R: continue
    for r in sorted([x for x in R[n]["runs"] if abs(x["eps"] - EPS0) < 1e-9], key=lambda x: x["lam"]):
        rows.append((lab, r))
lines = []
last = None
for lab, r in rows:
    d = R[[k for k, l in CASES if l == lab][0]]
    brute = (d["pairs"] - d["island_pairs"]) * d["branches"]
    ev = r["evals_weak"] + r["evals_strong"]
    name = lab if lab != last else ""
    if lab != last and last is not None:
        lines.append("\\midrule")
    last = lab
    lines.append(f"{name} & {r['lam']:.1f} & {fmt(r['violated'])} & {fmt(r['viol_pairs']) if 'viol_pairs' in r else '--'} & "
                 f"{fmt(r['S_min']) if 'S_min' in r else fmt(r['S_search'])} & {fmt(ev)} & {fmt(brute/ev)} \\\\")
open(T + "tab_sweep.tex", "w").write("\n".join(lines) + "\n")

# Redispatch table
lines = []
for l in ["0.8", "0.9", "1.0"]:
    d = json.load(open(f"/home/user/study/redispatch_{l}.json"))
    rr = d["results"]
    p0 = sum(r["status"] == "pass0" for r in rr)
    pr = [r for r in rr if r["status"] == "pass_rd"]
    fl = [r for r in rr if r["status"] == "fail"]
    gap = sum(1 for r in fl if r["witness_j"] > 1 and r["some_single_j_infeasible"] is False)
    lines.append(f"{l} & {len(rr)} & {p0} & {len(pr)} & {len(fl)} & {max(r['witness_j'] for r in pr)} & "
                 f"{max(r['witness_j'] for r in fl)} & {gap} & {d['d']+1} \\\\")
open(T + "tab_redispatch.tex", "w").write("\n".join(lines) + "\n")
print(open(T + "tab_systems.tex").read()); print(open(T + "tab_results.tex").read()); print(open(T + "tab_sweep.tex").read()); print(open(T + "tab_redispatch.tex").read())
