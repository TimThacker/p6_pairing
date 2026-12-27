"""Quantified comparison of the best-first search with the Kaplunovich-Turitsyn filter.
Reads results_*.json, kt_*.json, native_*.json; writes kt_compare.json."""
import json, sys, os, math
R = sys.argv[1] if len(sys.argv) > 1 else "../results/"
OUT = sys.argv[2] if len(sys.argv) > 2 else R + "kt_compare.json"
CASES = [("case118","IEEE 118"),("case_illinois200","ACTIVSg200"),("case1354pegase","PEGASE 1354"),("case2869pegase","PEGASE 2869")]
rows = []
for n, lab in CASES:
    res = json.load(open(R+f"results_{n}.json")); kt = json.load(open(R+f"kt_{n}.json"))
    E = res["E"]
    for k in kt:
        r = [x for x in res["runs"] if abs(x["lam"]-k["lam"])<1e-9 and abs(x["eps"]-0.02)<1e-12][0]
        ev = r["evals_weak"]+r["evals_strong"]; sb = r["searched"]*(E+r["n_strong"])
        vp = r.get("viol_pairs"); vp = vp if isinstance(vp,(int,float)) and vp>=0 else None
        rows.append(dict(system=lab, ratings="synthetic", lam=k["lam"], brute=r["bf_flow_evals"],
            kt_evals=k["triples"], kt_bounds=k["bound_evals"], kt_time=k["t_filter"]+k["t_eval"],
            s_evals=ev, s_bounds=sb, s_time=r["t_search"], brute_time=r.get("t_brute"),
            viol_pairs=vp, S_min=r["S_min"] if vp is not None else None, S_search=r["S_search"],
            kt_missed=k["missed"], s_mismatch=r["mismatches"]))
for tag in ["ACTIVSg200","ACTIVSg2000"]:
    d = json.load(open(R+f"native_{tag}.json"))
    for r in d["runs"]:
        k = r["kt"]
        rows.append(dict(system=tag, ratings="native", lam=r["lam"], brute=r["bf_evals"],
            kt_evals=k["triples"], kt_bounds=k["bound_evals"], kt_time=k["t_filter"]+k["t_eval"],
            s_evals=r["evals"], s_bounds=None, s_time=r["t_search"], brute_time=r["t_brute"],
            viol_pairs=r["viol_pairs"], S_min=r["S_min"], S_search=None, kt_missed=0, s_mismatch=r["mismatches"]))
for x in rows:
    x["eval_ratio"] = x["kt_evals"]/x["s_evals"]
    x["work_ratio"] = (x["kt_evals"]+x["kt_bounds"])/(x["s_evals"]+x["s_bounds"]) if x["s_bounds"] else None
    x["time_ratio"] = x["kt_time"]/x["s_time"]
    x["set_ratio"] = x["viol_pairs"]/x["S_min"] if x["S_min"] else None
gm = lambda v: math.exp(sum(map(math.log,v))/len(v))
summ = {}
for key in ["eval_ratio","work_ratio","time_ratio","set_ratio"]:
    v = [x[key] for x in rows if x[key]]
    summ[key] = dict(n=len(v), min=min(v), max=max(v), geomean=gm(v), wins=sum(t>1 for t in v))
json.dump(dict(rows=rows, summary=summ), open(OUT,"w"), indent=1)
f = lambda v: "--" if v is None else (f"{v:.2g}" if v<10 else f"{v:,.0f}")
print(f"{'system':12s} {'rat':4s} lam | evalR  workR  timeR | viol  S*  setR")
for x in rows:
    print(f"{x['system']:12s} {x['ratings'][:3]:4s} {x['lam']:.1f} | {f(x['eval_ratio']):>6s} {f(x['work_ratio']):>6s} {f(x['time_ratio']):>6s} | {f(x['viol_pairs']):>7s} {f(x['S_min']):>4s} {f(x['set_ratio']):>5s}  kt_t={x['kt_time']:.2f} s_t={x['s_time']:.2f} bf_t={x['brute_time'] or 0:.2f}")
print(json.dumps(summ, indent=1))
