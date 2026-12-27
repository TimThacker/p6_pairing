"""Tables for the voltage and AC sections: tab_voltage.tex, tab_vac.tex, tab_acstudy.tex."""
import json, os
import numpy as np
from run_all_lib import min_hitting_set
S = "/home/user/study/"; T = "/home/user/paper/tables/"


def fmt(x): return f"{int(round(x)):,}".replace(",", "{,}")


def sci(x):
    e = int(np.floor(np.log10(x))); m = x / 10 ** e
    if round(m, 1) >= 10: m /= 10; e += 1
    return f"${m:.1f}\\times10^{{{e}}}$"


def ts(t): return f"{t:.1f}" if t >= 1 else f"{t:.2f}"


systems = [("case118", "IEEE118", "IEEE 118"), ("case_illinois200", "ACTIVSg200", "ACTIVSg200"),
           ("case1354pegase", "PEGASE1354", "PEGASE 1354"), ("case_ACTIVSg2000", "ACTIVSg2000", "ACTIVSg2000"),
           ("case2869pegase", "PEGASE2869", "PEGASE 2869")]
rows = []; summary = {}
md = ["| System | Model | PQ buses | Criteria | Violated | Violating pairs | \\|S*_V\\| | Strong pairs | Search evals | Brute-force evals | Reduction | Search / brute time (s) | Mismatches |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for dtag, ltag, lab in systems:
    first = True
    for kind, fn in (("Dec.", S + f"vres_dec_{dtag}.json"), ("Lin.", S + f"vres_{ltag}_linearized.json")):
        if not os.path.exists(fn): continue
        R = json.load(open(fn))
        for r in R["runs"]:
            if abs(r["eps"] - 0.02) > 1e-9 or r["lam"] != 1.0: continue
            npairs = r.get("pairs_valid", r.get("pairs"))
            strong = 100 * r["n_strong"] / npairs
            sm = r.get("S_min"); bf = r.get("bf_evals")
            red = bf / r["evals"]
            ttot = r["t_search"] + r.get("t_prep", 0.0)
            rows.append(f"{lab if first else ''} & {kind} & {fmt(r['pq'])} & {fmt(r['criteria'])} & {fmt(r['violated'])} & "
                        f"{fmt(r['viol_pairs'])} & {fmt(sm)} & {strong:.1f}\\% & {sci(r['evals'])} & {sci(bf)} & "
                        f"{fmt(red)} & {ts(ttot)} & {ts(r['t_brute'])} & {r['mismatches']} \\\\")
            md.append(f"| {lab} | {'Decoupled' if kind=='Dec.' else 'Linearized AC'} | {r['pq']:,} | {r['criteria']:,} | {r['violated']:,} | "
                      f"{r['viol_pairs']:,} | {sm:,} | {strong:.1f}% | {r['evals']:.2e} | {bf:.2e} | {red:,.0f} | {ttot:.1f} / {r['t_brute']:.1f} | {r['mismatches']} |")
            summary[(lab, kind)] = dict(red=red, S=sm, viol=r["violated"], strong=strong, mism=r["mismatches"],
                                        collapse=r.get("collapse", r.get("collapse_pairs")))
            first = False
open(T + "tab_voltage.tex", "w").write("\n".join(rows) + "\n")
open(S + "vtable.md", "w").write("\n".join(md) + "\n")
print("\n".join(rows))
json.dump({f"{a}|{b}": v for (a, b), v in summary.items()}, open(S + "vtable_summary.json", "w"), indent=1)

# AC versus linear voltage models (IEEE 118)
va = json.load(open(S + "vac2.json"))
def two(f): return " & ".join(f(l) for l in ("0.8", "1.0"))
L = []
L.append("AC-violated voltage criteria (low / high) & " + two(lambda l: f"{va[l]['AC_violated']} ({va[l]['AC_low']} / {va[l]['AC_high']})") + " \\\\")
L.append("AC $|S^*_V|$ & " + two(lambda l: str(va[l]['AC_S'])) + " \\\\")
for tag, lab in (("decoupled", "Decoupled"), ("linearized", "Linearized AC")):
    L.append("\\midrule")
    L.append(f"\\multicolumn{{3}}{{l}}{{\\emph{{{lab} model}}}} \\\\")
    m = lambda l: va[l]["models"][tag]
    L.append("Violated criteria / $|S^*_V|$ & " + two(lambda l: f"{m(l)['violated']} / {m(l)['S']}") + " \\\\")
    L.append("AC-violated criteria missed & " + two(lambda l: str(m(l)['missed'])) + " \\\\")
    L.append("Criteria flagged but not violated in AC & " + two(lambda l: str(m(l)['false'])) + " \\\\")
    L.append("AC worst pair at model rank 1 / within top 5 & " + two(lambda l: f"{m(l)['rank1']} / {m(l)['rank5']}") + " \\\\")
    L.append("Model set contains an AC worst pair & " + two(lambda l: f"{m(l)['model_set_covers_AC']} of {va[l]['AC_violated']}") + " \\\\")
    L.append("AC value of model worst / AC worst, min. & " + two(lambda l: f"{m(l)['AC_value_ratio_min']:.2f}") + " \\\\")
    L.append("Correlation of $\\Delta V$ with AC & " + two(lambda l: f"{m(l)['corr']:.3f}") + " \\\\")
    L.append("$|\\Delta V$ error$|$, 99th pct.\\ / max.\\ (p.u.) & " + two(lambda l: f"{m(l)['err_p99']:.4f} / {m(l)['err_max']:.3f}") + " \\\\")
open(T + "tab_vac.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L))

# AC study table (certificates and DC thermal)
a = {l: json.load(open(S + f"ac_summary_{l}.json")) for l in ("0.8", "1.0")}
rf = {l: json.load(open(S + f"ac_refine_{l}.json")) for l in ("0.8", "1.0")}
dg = json.load(open(S + "ac_dcguided.json"))
# brute-force AC minimum set for the low-voltage criteria used by the certificate study (V < 0.95 at all PQ buses)
from acmodel import ACCase
pq = ACCase(1.0).pq
bfV = {}
for l in ("0.8", "1.0"):
    z = np.load(S + f"ac_loads_{l}.npz"); Vm = z["Vm"].astype(float); P = list(zip(z["K"].tolist(), z["J"].tolist()))
    conv = ~np.isnan(Vm[:, pq]).any(axis=1)
    ties = []
    for b in pq:
        v = np.where(conv, Vm[:, b], np.inf); vm = v.min()
        if vm < 0.95: ties.append([P[t] for t in np.where(v <= vm + 1e-9)[0]])
    bfV[l] = (len(ties), min_hitting_set(ties))
L = []
L.append("Pairs solved by Newton & " + two(lambda l: f"{fmt(a[l]['converged'])} of {fmt(a[l]['pairs'])}") + " \\\\")
L.append("Certificate at $x_0$ / after 1--3 steps & " + two(lambda l: f"{fmt(a[l]['cert_by_steps'][0])} / {fmt(sum(a[l]['cert_by_steps'][1:]))}") + " \\\\")
L.append("No certificate & " + two(lambda l: str(a[l]['uncert'])) + " \\\\")
L.append("$t^*/\\|x^*-x_c\\|$, median (max) & " + two(lambda l: f"{a[l]['t_over_err_median']:.3f} ({a[l]['t_over_err_max']:.2f})") + " \\\\")
L.append("\\midrule")
L.append("AC-violated MVA criteria & " + two(lambda l: str(a[l]['violated_branches'])) + " \\\\")
L.append("AC $|S^*|$ thermal: brute force / certificates & " + two(lambda l: f"{a[l]['S_AC']} / {rf[l]['S_T_cert_min']}") + " \\\\")
L.append("AC worst found at DC rank 1 / within top 5 & " + two(lambda l: f"{dg[l]['captured']['1']} / {dg[l]['captured']['5']}") + " \\\\")
L.append("Largest DC rank of an AC worst pair & " + two(lambda l: str(dg[l]['rank_max'])) + " \\\\")
L.append("\\midrule")
L.append("PQ buses below 0.95 p.u.\\ in AC & " + two(lambda l: str(bfV[l][0])) + " \\\\")
L.append("AC $|S^*|$ low voltage: brute force / certificates & " + two(lambda l: f"{bfV[l][1]} / {rf[l]['S_V_cert_min']}") + " \\\\")
open(T + "tab_acstudy.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L))
