"""Breaker-to-breaker sections: outages of several series model elements at once (notes H.3).

A utility contingency opens the breakers that bound a protection zone. In the bus-branch model a zone can
hold several elements in series (line segments, a series capacitor, a line-transformer zone) joined at
interior buses that carry no breaker. This module builds such zones on a test case and reduces them.

* :func:`expand` replaces chosen lines of a pandapower network by three-element sections
  ``A -- line -- i1 -- series capacitor -- i2 -- line -- B`` whose Kron reduction is exactly the original line:
  the series impedances add up to the line's, each segment keeps the line's charging, and a shunt reactor at
  each interior bus cancels the half charging that lands there. Interior buses carry no load or generation.
* :func:`kron` eliminates interior buses from a bus admittance matrix (Schur complement).

Proposition H1 (two-terminal zone): if a zone's interior buses carry no injection and the zone touches the rest
of the network only at two buses, the outage of the zone acts on the rest exactly as the outage of one
two-port: the Kron-reduced zone. In the linear (DC) model that two-port is one branch with the series
reactances added, so the zone is a rank-1 outage with that branch's PTDF/LODF column and cycle-space cosines.
In AC it is a 2 x 2 admittance block, so the post-outage Jacobian differs from the base by the same rank (at
most 4 in polar coordinates) as for one branch. Every bound of Parts A-G applies to the reduced network
unchanged. Zones with interior injections (tapped loads or generation) or with three or more terminals are
higher-rank outages with a consequential loss of injection; see the notes.
"""
from __future__ import annotations

import copy

import numpy as np
import pandapower as pp


def _ppc_branch(net, table, idx):
    """ppc branch row of element ``idx`` (row position) of ``table`` (``"line"``, ``"impedance"``)."""
    a, b = net._pd2ppc_lookups["branch"][table]
    pos = int(np.flatnonzero(net[table].index.values == idx)[0])
    assert a + pos < b
    return a + pos


def _ppc_bus(net, b):
    return int(net._pd2ppc_lookups["bus"][b])


def expand(net, lines, comp=0.3):
    """Return ``(net2, sections)``: ``net`` with each line of ``lines`` (pandapower line indices) replaced by a
    three-element section, solved. ``comp``: series compensation, as a share of the line reactance.

    ``sections[i]`` holds the original ppc branch (``orig``, in ``net``), the section's ppc branches in ``net2``
    (``branches``: line, series capacitor, line) and its interior ppc buses (``interior``).
    """
    if not hasattr(net, "_ppc") or net._ppc is None:
        pp.runpp(net, numba=False)
    net2 = copy.deepcopy(net)
    base = net.sn_mva
    plan = []
    for ln in lines:
        row = net.line.loc[ln]
        br = net._ppc["branch"][_ppc_branch(net, "line", ln)].real
        x_pu, b_pu = float(br[3]), float(br[4])
        vn = float(net.bus.vn_kv[row.from_bus])
        zb = vn ** 2 / base
        i1 = pp.create_bus(net2, vn_kv=vn, name=f"sec{ln}_1")
        i2 = pp.create_bus(net2, vn_kv=vn, name=f"sec{ln}_2")
        L = float(row.length_km)
        rf = 0.5                                                          # each line segment: half the resistance
        xf = 0.5 * (1 + comp)                                             # and (1 + comp) / 2 of the reactance
        net2.line.loc[ln, ["to_bus", "r_ohm_per_km", "x_ohm_per_km"]] = [i1, rf * row.r_ohm_per_km,
                                                                         xf * row.x_ohm_per_km]
        l3 = pp.create_line_from_parameters(net2, i2, int(row.to_bus), L, rf * row.r_ohm_per_km,
                                            xf * row.x_ohm_per_km, row.c_nf_per_km, row.max_i_ka,
                                            g_us_per_km=row.get("g_us_per_km", 0.0), name=f"sec{ln}_3")
        imp = pp.create_impedance(net2, i1, i2, rft_pu=0.0, xft_pu=-comp * x_pu, sn_mva=base,
                                  rtf_pu=0.0, xtf_pu=-comp * x_pu, name=f"sec{ln}_cap")
        for i in (i1, i2):                                                # cancels the segment's half charging
            pp.create_shunt(net2, i, q_mvar=0.5 * b_pu * base * (vn / vn) ** 2, p_mw=0.0, vn_kv=vn)
        assert zb > 0
        plan.append((ln, i1, i2, l3, imp))
    pp.runpp(net2, numba=False, tolerance_mva=1e-10)
    sections = []
    for ln, i1, i2, l3, imp in plan:
        sections.append(dict(line=int(ln), orig=_ppc_branch(net, "line", ln),
                             branches=[_ppc_branch(net2, "line", ln), _ppc_branch(net2, "impedance", imp),
                                       _ppc_branch(net2, "line", l3)],
                             interior=[_ppc_bus(net2, i1), _ppc_bus(net2, i2)],
                             elements=dict(line=[int(ln), int(l3)], impedance=[int(imp)])))
    return net2, sections


def kron(Y, interior):
    """Schur complement of the bus admittance matrix ``Y`` on the buses other than ``interior``."""
    Y = Y.toarray() if hasattr(Y, "toarray") else np.asarray(Y)
    n = Y.shape[0]
    keep = np.setdiff1d(np.arange(n), interior)
    i = np.asarray(interior)
    Ykk, Yki, Yik, Yii = Y[np.ix_(keep, keep)], Y[np.ix_(keep, i)], Y[np.ix_(i, keep)], Y[np.ix_(i, i)]
    return Ykk - Yki @ np.linalg.solve(Yii, Yik), keep


def solve_outage(net2, section_list, tol=1e-10):
    """pandapower AC solve of ``net2`` with the given sections out of service (their interior buses are then
    isolated, and pandapower drops them). Returns the solved bus voltages by pandapower bus index, or None."""
    n = copy.deepcopy(net2)
    for s in section_list:
        for tb, ids in s["elements"].items():
            n[tb].loc[ids, "in_service"] = False
    try:
        pp.runpp(n, numba=False, tolerance_mva=tol, init="results")
    except Exception:                                    # noqa: BLE001 (a non-converged pair is reported)
        return None
    return n.res_bus.vm_pu.values.copy(), n.res_bus.va_degree.values.copy()
