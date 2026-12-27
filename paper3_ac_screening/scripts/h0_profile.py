"""Where the screening time goes: cProfile of the setup, the scan and the direct pair test.

    uv run python paper3_ac_screening/scripts/h0_profile.py case_illinois200 [lam=1.0] [n_el=60] [n_pairs=300] [form=vdiff]

Prints the top functions by cumulative and own time for each phase. Diagnostic only, writes nothing.
"""
import cProfile
import pstats
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from g6_soundness_lib import sample_pairs  # noqa: E402

from p6bound.nonlinear.ac import ACCase  # noqa: E402
from p6bound.nonlinear.acsearch import ACVoltageSearch  # noqa: E402
from p6bound.nonlinear.apriori import APriori  # noqa: E402
from p6bound.nonlinear.polar import Polar  # noqa: E402

case = sys.argv[1]
kw = dict(a.split("=") for a in sys.argv[2:])
lam = float(kw.get("lam", 1.0))
n_el, n_pairs = int(kw.get("n_el", 60)), int(kw.get("n_pairs", 300))
form = kw.get("form", "vdiff")
c = ACCase(lam, name=case)
p = Polar(c=c, rigorous=True)
el, K, J = sample_pairs(c, np.random.default_rng(0), n_el, n_pairs)
print(case, "nb", c.nb, "nl", c.nl, "elements", len(el), "pairs", len(K))


def prof(label, f):
    pr = cProfile.Profile()
    t = time.time()
    pr.enable()
    out = f()
    pr.disable()
    print(f"\n==== {label}: {time.time() - t:.2f} s")
    st = pstats.Stats(pr)
    st.sort_stats("tottime").print_stats(12)
    return out


ap = prof("setup", lambda: APriori(p, **dict(ACVoltageSearch.APRIORI[1], form=form, dense=True), elements=el))
ok = prof("scan", lambda: ap.pair_theta(K, J)[0])
m = np.flatnonzero(~ok)
print("scan screened", ok.mean(), "missed", len(m))
prof("direct tables", ap._direct_tables)
okd = prof("direct", lambda: ap.pair_direct(K[m], J[m])[0])
print("direct screened", okd.mean())
