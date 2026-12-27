"""Summarize generality-sweep result files: ``uv run python paper3_ac_screening/scripts/g6_summary.py [glob]``."""
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
pat = sys.argv[1] if len(sys.argv) > 1 else "g6_soundness_*_direct.json"
for f in sorted(glob.glob(str(ROOT / "paper3_ac_screening" / "results" / pat))):
    d = json.loads(Path(f).read_text())
    cells = [c for c in d["cells"] if "failed" not in c]
    nom = [c for c in cells if c["lam"] == 1.0 and c["op"] is None]
    nom = nom[0] if nom else {}
    chk = sum(c.get("checked", 0) for c in cells)
    viol = sum(len(c.get("violations", [])) for c in cells)
    nf = sum(len(c.get("newton_failed_on_certified", [])) for c in cells)
    worst = max([c.get("worst_ratio", 0) for c in cells] or [0])
    cov = [c["covered"] for c in cells]
    print(f"{d['case']:18s} {d.get('form','terminal'):8s} cells {len(cells)}/{len(d['cells'])}  nominal scan "
          f"{nom.get('covered_scan', float('nan')):.3f} -> {nom.get('covered', float('nan')):.3f}  range "
          f"{min(cov or [0]):.3f}-{max(cov or [0]):.3f}  checked {chk} viol {viol} newton_fail {nf} worst {worst:.2f}")
