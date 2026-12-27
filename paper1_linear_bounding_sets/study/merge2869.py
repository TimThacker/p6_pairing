import json, ast
rows = []
for l in open("log_b.txt"):
    if l.startswith("case2869pegase "):
        rows.append(ast.literal_eval(l.split(" ", 1)[1]))
info = json.load(open("results_case2869pegase_rest.json"))
have = {(r["lam"], r["eps"]) for r in rows}
for r in info.pop("runs_extra"):
    if (r["lam"], r["eps"]) not in have:
        rows.append(r)
info["runs"] = rows
json.dump(info, open("results_case2869pegase.json", "w"))
print(len(rows), sorted((r["lam"], r["eps"]) for r in rows))
