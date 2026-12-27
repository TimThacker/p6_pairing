"""Table rows for the energy-model voltage study (paper tab_voltage_e.tex) and summary numbers."""
import json, os, sys
import numpy as np
W = "."
rows = [("IEEE 118", "eres_case118_ch.json", 64), ("ACTIVSg200", "eres_case_illinois200_ch.json", 162),
        ("PEGASE 1354", "eres_case1354pegase_ch.json", 1094), ("ACTIVSg2000", "eres_case_ACTIVSg2000_ch.json", 1611),
        ("PEGASE 2869", "eres_case2869pegase_ch.json", 2359)]
def fi(x): return f"{x:,}".replace(",", "{,}")
def sci(x):
    e = int(np.floor(np.log10(x))); return f"${x/10**e:.1f}\\times10^{{{e}}}$"
out, summ = [], {}
for name, f, npq in rows:
    p = os.path.join(W, f)
    if not os.path.exists(p):
        out.append(f"{name} & {fi(npq)} & \\multicolumn{{11}}{{c}}{{pending}} \\\\"); continue
    r = [x for x in json.load(open(p)) if x["lam"] == 1.0][0]
    s = [x for x in r["search"] if x["eps"] == 0.02][0]
    out.append(" & ".join([name, fi(npq), fi(r["violated"]), fi(r["violating_pairs"]), fi(r["S_min"]),
                           f"{100*s['strong_frac']:.1f}\\%", f"{100*s['pair_solves']/r['pairs_PD']:.0f}\\%",
                           sci(s["evals"]), sci(r["pairs_PD"]*npq), fi(int(round(r["pairs_PD"]*npq/s["evals"]))),
                           f"{r['t_cos']+s['t_search']:.1f}", f"{r['t_brute']:.1f}", str(s["mismatches"])]) + " \\\\")
    summ[name] = dict(Amin=r["A_min_eig"], ratio=r["bound_max_ratio"], cmed=r["cos_median"], cp99=r["cos_p99"],
                      red=r["pairs_PD"]*npq/s["evals"], solved=s["pair_solves"]/r["pairs_PD"], S=r["S_min"], viol=r["violated"],
                      nchk=r["pairs_PD"]*npq, nonPD=r["pairs"]-r["pairs_PD"], ties=r["max_ties"], bviol=r["bound_violations"], single_nonPD=r["singles_not_PD"], cge1=r["cos_ge1"])
open("tab_voltage_e.tex", "w").write("\n".join(out) + "\n")
json.dump(summ, open(os.path.join(W, "etable_summary.json"), "w"), indent=1)
print("\n".join(out)); print(json.dumps(summ, indent=1))
