"""Diagnostic for the voltage track: sign of the shunt part D_sh of B'' and
definiteness of B'' on the PQ buses (B'' = -Im Ybus restricted to PQ buses)."""
import sys, json
import numpy as np
import pandapower as pp, pandapower.networks as pn
from pandapower.pypower.makeYbus import makeYbus
out = {}
for name in sys.argv[1:]:
    if name.endswith(".m"):
        from dcmodel import load_case  # reuse converter path
        from matpowercaseframes import CaseFrames
        from pandapower.converter.pypower import from_ppc
        cf = CaseFrames(name)
        ppc = dict(version="2", baseMVA=float(cf.baseMVA), bus=cf.bus.values[:, :13].astype(float),
                   gen=cf.gen.values[:, :21].astype(float), branch=cf.branch.values[:, :13].astype(float))
        net = from_ppc(ppc, f_hz=60, validate_conversion=False); tag = "ACTIVSg2000"
    else:
        net = getattr(pn, name)(); tag = name
    pp.runpp(net, numba=False) if False else pp.rundcpp(net)
    ppc = net._ppc
    Y, _, _ = makeYbus(ppc["baseMVA"], ppc["bus"], ppc["branch"])
    B = -np.asarray(Y.imag.todense())
    pq = np.where(ppc["bus"][:, 1].real == 1)[0]
    dsh = B.sum(axis=1)[pq]                        # shunt + charging part, PQ rows
    Bpp = B[np.ix_(pq, pq)]
    Bs = (Bpp + Bpp.T) / 2
    lam = np.linalg.eigvalsh(Bs)
    out[tag] = dict(pq=int(len(pq)), dsh_neg_frac=float(np.mean(dsh < -1e-9)),
                    dsh_pos_frac=float(np.mean(dsh > 1e-9)), lam_min=float(lam.min()),
                    asym=float(np.abs(Bpp - Bpp.T).max()))
    print(tag, out[tag], flush=True)
json.dump(out, open("vdiag.json", "w"))
