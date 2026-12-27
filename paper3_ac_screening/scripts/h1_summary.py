"""Markdown tables from ``paper3_ac_screening/results/h1_wallclock_<case>.json`` (H.1): milliseconds per pair.

    uv run python paper3_ac_screening/scripts/h1_summary.py

Columns, per cell:
* ``Newton``: sparse Newton solve of the pair (float64, mismatch 1e-8), and its sparse-LU part;
* ``screen``: the a priori screen per pair, i.e. single-element setup amortized over a full N-1-1 of the sampled
  elements (``2 setup / (n - 1)``), the scan, and the dense direct test on the share the scan misses;
* ``screen + Newton``: the screen, then Newton on the pairs it does not screen out (a full study without proofs
  for those);
* ``Newton + proof``: Newton, then the post-solve proof (``pair_post``) on every pair, with the share proved; the
  faster of the factored (``f``) and dense (``d``) operator;
* ``C3``: the rigorous enclosure per pair without screening (a proof for every pair the old way);
* ``break-even``: the screen pays against plain Newton when its cost per pair is below ``coverage x Newton``;
  the column gives ``screen / (coverage x Newton)`` (below 1: the screen saves time).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAMES = (("case118", "IEEE 118"), ("case_illinois200", "ACTIVSg200"), ("case1354pegase", "PEGASE 1354"),
         ("case_ACTIVSg2000", "ACTIVSg2000"))


def rows():
    out = []
    for tag, name in NAMES:
        f = ROOT / "paper3_ac_screening" / "results" / f"h1_wallclock_{tag}.json"
        if not f.exists():
            continue
        for c in json.loads(f.read_text())["cells"]:
            if "iter" not in c or "newton" not in c:
                continue
            it, n = c["iter"], c["elements"]
            setup = 2 * it["setup_per_element"] / (n - 1)
            screen = setup + it["scan"] + (1 - it["covered_scan"]) * it["direct"]
            pv = [(v["post"], v["covered"], k[5]) for k, v in c.items() if k.startswith("post_")]
            pt, pc, pk = min(pv) if pv else (float("nan"), float("nan"), "")
            out.append(dict(name=name, lam=c["lam"], nb=c["nb"], newton=c["newton"], lu=c["newton_lu"],
                            screen=screen, cov=it["covered"], cov_scan=it["covered_scan"],
                            screen_newton=screen + (1 - it["covered"]) * c["newton"],
                            post=c["newton"] + pt, post_cov=pc, post_kind=pk,
                            post_dense_cov=c.get("post_dense", {}).get("covered", float("nan")),
                            c3=c["c3"], cheap=c.get("cheap", {}),
                            ratio=screen / max(1e-12, it["covered"] * c["newton"])))
    return out


def table():
    ms = 1e3
    lines = ["| network | λ | Newton (LU part) | screen (screened out) | screen + Newton | Newton + proof (proved) "
             "| C3 per pair | screen / (coverage × Newton) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows():
        lines.append(f"| {r['name']} | {r['lam']} | {ms * r['newton']:.1f} ({ms * r['lu']:.1f}) | "
                     f"{ms * r['screen']:.1f} ({100 * r['cov']:.0f}%) | {ms * r['screen_newton']:.1f} | "
                     f"{ms * r['post']:.1f} ({100 * r['post_cov']:.0f}%, {r['post_kind']}) | {ms * r['c3']:.0f} | {r['ratio']:.1f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(table())
    print()
    for r in rows():
        ch = r["cheap"]
        if ch:
            print(f"{r['name']} λ {r['lam']}: cheap scan {1e3 * ch['scan']:.2f} ms/pair, covers {100 * ch['covered']:.1f}%;"
                  f" post (dense) proves {100 * r['post_dense_cov']:.0f}%")
