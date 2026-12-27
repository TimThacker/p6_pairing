"""Tables for the revised manuscript, generated from the JSON results."""
import json, os
import numpy as np

S = "/home/user/study/"
T = "/home/user/paper/tables/"
os.makedirs(T, exist_ok=True)
CASES = [("case118", "IEEE 118"), ("case_illinois200", "ACTIVSg200"),
         ("case1354pegase", "PEGASE 1354"), ("case2869pegase", "PEGASE 2869")]
LAM0, EPS0 = 0.8, 0.02
R = {n: json.load(open(S + f"results_{n}.json")) for n, _ in CASES if os.path.exists(S + f"results_{n}.json")}


def fmt(x):
    x = int(round(x))
    return f"{x:,}".replace(",", "{,}")


def f1(x):
    return f"{x:,.1f}".replace(",", "{,}")


def sci(x):
    e = int(np.floor(np.log10(x))); m = x / 10**e
    if round(m, 1) >= 10: m /= 10; e += 1
    return f"${m:.1f}\\times10^{{{e}}}$"


def tsec(t):
    return f"{t:.1f}" if t >= 1 else f"{t:.2f}"


def run(n, lam, eps=EPS0):
    rr = [x for x in R[n]["runs"] if abs(x["lam"] - lam) < 1e-9 and abs(x["eps"] - eps) < 1e-9]
    return rr[0] if rr else None


def brute(n):
    d = R[n]
    return (d["pairs"] - d["island_pairs"]) * d["branches"]


out = {}
# ---- Table I: systems and coupling structure ----
rows = []
for n, lab in CASES:
    d = R[n]; sc = d["strong_counts"]["0.1"]
    rows.append(f"{lab} & {fmt(d['buses'])} & {fmt(d['branches'])} & {fmt(d['E'])} & {fmt(d['pairs'])} & {fmt(d['island_pairs'])} "
                f"& {fmt(sc['strong_unordered'])} & {fmt(sc['ordered_delta'])} & {sci(sc['bound'])} & {sci(sc['strong_bound_corrected'])} "
                f"& {sci(max(d['budget_max_err'], 1e-16))} \\\\")
if os.path.exists(S + "struct_ACTIVSg2000.json"):
    d = json.load(open(S + "struct_ACTIVSg2000.json")); sc = d["0.1"]
    rows.insert(2, f"ACTIVSg2000 & {fmt(d['buses'])} & {fmt(d['branches'])} & {fmt(d['E'])} & {fmt(d['pairs'])} & {fmt(d['island_pairs'])} "
                f"& {fmt(sc['strong_unordered'])} & {fmt(sc['ordered_delta'])} & {sci(sc['bound'])} & {sci(sc['strong_bound_corrected'])} "
                f"& {sci(max(d['budget_max_err'], 1e-16))} \\\\")
open(T + "tab_systems.tex", "w").write("\n".join(rows) + "\n")

# ---- Table II: reference case ----
rows = []
for n, lab in CASES:
    r = run(n, LAM0); ev = r["evals_weak"] + r["evals_strong"]; b = brute(n)
    rows.append(f"{lab} & {fmt(r['criteria'])} & {fmt(2*r['immune_elements'])} & {fmt(r['violated'])} & "
                f"{fmt(r['viol_pairs'])} & {fmt(r['S_min'])} & {fmt(r['S_search'])} & "
                f"{sci(ev)} & {sci(b)} & {fmt(b/ev)} & {tsec(r['t_search'])} & {tsec(r['t_brute'])} & {r['mismatches']} \\\\")
    out[n] = dict(ev=ev, brute=b, red=b / ev, per_crit=ev / r["searched"], ts=r["t_search"], tb=r["t_brute"])
open(T + "tab_results.tex", "w").write("\n".join(rows) + "\n")

# ---- Table III: loading sweep ----
lines = []; last = None; reds = []
for n, lab in CASES:
    rr = sorted([x for x in R[n]["runs"] if abs(x["eps"] - EPS0) < 1e-9], key=lambda x: x["lam"])
    if last is not None: lines.append("\\midrule")
    for i, r in enumerate(rr):
        ev = r["evals_weak"] + r["evals_strong"]; reds.append(brute(n) / ev)
        smin = fmt(r["S_min"]) if "S_min" in r else fmt(r["S_search"]) + "$^\\dagger$"
        lines.append(f"{lab if i == 0 else ''} & {r['lam']:.1f} & {fmt(r['violated'])} & "
                     f"{fmt(r['viol_pairs']) if 'viol_pairs' in r else '--'} & {smin} & {fmt(ev)} & {fmt(brute(n)/ev)} \\\\")
    last = lab
open(T + "tab_sweep.tex", "w").write("\n".join(lines) + "\n")
out["red_range"] = [min(reds), max(reds)]

# ---- Table: comparison with the filter of [14] ----
lines = []; kr = []
for n, lab in CASES:
    fn = S + f"kt_{n}.json"
    if not os.path.exists(fn): continue
    first = True
    if lines: lines.append("\\midrule")
    for k in json.load(open(fn)):
        if round(k["lam"], 1) not in (0.6, 0.8, 1.0): continue
        r = run(n, k["lam"])
        if r is None: continue
        ev = r["evals_weak"] + r["evals_strong"]
        sb = r["searched"] * (R[n]["E"] + r["n_strong"])
        kr.append(k["triples"] / ev)
        lines.append(f"{lab if first else ''} & {k['lam']:.1f} & {sci(brute(n))} & {sci(k['triples'])} & {sci(k.get('bound_evals', float('nan')))} & "
                     f"{sci(ev)} & {sci(sb)} & {tsec(k['t_filter'] + k['t_eval'])} & {tsec(r['t_search'])} & {k['missed']} \\\\")
        first = False
open(T + "tab_kt.tex", "w").write("\n".join(lines) + "\n")
out["kt_ratio"] = [min(kr), max(kr)] if kr else None

# ---- Table: native ratings ----
lines = []
for tag, lab in [("ACTIVSg200", "ACTIVSg200"), ("ACTIVSg2000", "ACTIVSg2000")]:
    fn = S + f"native_{tag}.json"
    if not os.path.exists(fn): continue
    d = json.load(open(fn))
    for r in d["runs"]:
        k = r.get("kt", {})
        lines.append(f"{lab} & {r['lam']:.1f} & {r['n1_viol_branches']} & {fmt(r['violated'])} & {fmt(r['viol_pairs'])} & {fmt(r['S_min'])} & "
                     f"{sci(r['bf_evals'])} & {sci(k['triples']) if k else '--'} & {sci(r['evals'])} & {fmt(r['bf_evals']/r['evals'])} & "
                     f"{tsec(r['t_search'])} & {tsec(r['t_brute'])} & {r['mismatches']} \\\\")
open(T + "tab_native.tex", "w").write("\n".join(lines) + "\n")

# ---- Table: several study cases ----
lines = []
for n, lab in CASES[:3]:
    fn = S + f"multicase_{n}.json"
    if not os.path.exists(fn): continue
    d = json.load(open(fn)); c = d["cases"]
    lines.append(f"{lab} & " + " & ".join(f"{fmt(c[t]['violated'])}/{fmt(c[t]['S_min'])}" for t in
                 ["load 0.6", "load 0.8", "load 1.0", "alt. dispatch 0.8"]) + f" & {fmt(d['sum_S'])} & {fmt(d['S_envelope'])} \\\\")
open(T + "tab_envelope.tex", "w").write("\n".join(lines) + "\n")

# ---- Table: redispatch ----
lines = []
for l in ["0.8", "0.9", "1.0"]:
    a = json.load(open(S + f"redispatch_{l}.json")); b = json.load(open(S + f"redispatch_{l}_shed.json"))
    ra, rb = a["results"], b["results"]
    p0 = sum(r["status"] == "pass0" for r in ra)
    pr = [r for r in ra if r["status"] == "pass_rd"]; fl = [r for r in ra if r["status"] == "fail"]
    gap = sum(1 for r in fl if r["witness_j"] > 1 and r["some_single_j_infeasible"] is False)
    prb = [r for r in rb if r["status"] == "pass_rd"]; flb = [r for r in rb if r["status"] == "fail"]
    shed = [r["shed"] for r in prb if r["shed"] > 1e-6]
    lines.append(f"{l} & {p0} & {len(pr)} & {len(fl)} & {max(r['witness_j'] for r in pr)}/{max(r['witness_j'] for r in fl)} & {gap} & "
                 f"{len(prb) - len(shed)} & {len(shed)} & {f1(max(shed))} & {len(flb)} & "
                 f"{max(r['witness_j'] for r in prb)}/{max([r['witness_j'] for r in flb] or [0])} \\\\")
open(T + "tab_redispatch.tex", "w").write("\n".join(lines) + "\n")

json.dump(out, open(S + "table_numbers.json", "w"), indent=1)
for f in sorted(os.listdir(T)):
    print("==", f); print(open(T + f).read())
print(json.dumps(out, indent=1))
