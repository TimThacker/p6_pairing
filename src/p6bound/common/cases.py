"""Test systems of the paper and an AC case loader.

==============  ==========================  =======================================
Paper name      ``name`` argument            Source
==============  ==========================  =======================================
IEEE 118        ``"case118"``               pandapower
ACTIVSg200      ``"case_illinois200"``      pandapower (Illinois 200-bus synthetic)
PEGASE 1354     ``"case1354pegase"``        pandapower
PEGASE 2869     ``"case2869pegase"``        pandapower
ACTIVSg2000     path to ``case_ACTIVSg2000.m``  MATPOWER repository (Texas A&M synthetic)
==============  ==========================  =======================================

ACTIVSg2000 is not shipped with pandapower. Download ``case_ACTIVSg2000.m`` from the
MATPOWER GitHub repository (``data/`` folder) and pass its path.
"""
from __future__ import annotations

CASES = {
    "IEEE 118": "case118",
    "ACTIVSg200": "case_illinois200",
    "PEGASE 1354": "case1354pegase",
    "PEGASE 2869": "case2869pegase",
    "ACTIVSg2000": "case_ACTIVSg2000.m",
}

__all__ = ["CASES", "OPS", "apply_op", "load_net"]

# Operating-point variants for the cross-network grid (paper3_ac_screening/notes/part_g_nonlinearity_index.md, G.3).
OPS = {
    None: "as given",
    "vset-": "generator voltage setpoints 0.02 p.u. lower",
    "qload+": "reactive load x1.5",
    "redisp": "generators above the median output +15%, below -15% (slack balances)",
}


def apply_op(net, op):
    """Apply an operating-point variant of :data:`OPS` to a pandapower network (in place)."""
    if op is None:
        return net
    assert op in OPS, op
    if op == "vset-":
        net.gen["vm_pu"] -= 0.02
        if len(net.ext_grid):
            net.ext_grid["vm_pu"] -= 0.02
    elif op == "qload+":
        net.load["q_mvar"] *= 1.5
    elif op == "redisp":
        med = net.gen["p_mw"].median()
        net.gen.loc[net.gen["p_mw"] > med, "p_mw"] *= 1.15
        net.gen.loc[net.gen["p_mw"] <= med, "p_mw"] *= 0.85
    return net


def load_net(name, lam=1.0, op=None):
    """Solved pandapower AC network with loads and generation scaled by ``lam`` (and variant ``op``).

    ``name``: a pandapower case name, a MATPOWER ``.m`` path, or a pandapower network (copied)."""
    import copy

    import pandapower as pp
    import pandapower.networks as pn

    if not isinstance(name, str):                          # a pandapower network (e.g. p6bound.common.sections)
        net = copy.deepcopy(name)
    elif str(name).endswith(".m"):
        from matpowercaseframes import CaseFrames
        from pandapower.converter.pypower import from_ppc
        cf = CaseFrames(name)
        ppc = dict(version="2", baseMVA=float(cf.baseMVA), bus=cf.bus.values[:, :13].astype(float),
                   gen=cf.gen.values[:, :21].astype(float), branch=cf.branch.values[:, :13].astype(float))
        net = from_ppc(ppc, f_hz=60, validate_conversion=False)
    else:
        net = getattr(pn, name)()
    if lam != 1.0:
        net.load["p_mw"] *= lam
        net.load["q_mvar"] *= lam
        net.gen["p_mw"] *= lam
        if len(net.sgen):
            net.sgen["p_mw"] *= lam
    apply_op(net, op)
    pp.runpp(net, numba=False)
    return net
