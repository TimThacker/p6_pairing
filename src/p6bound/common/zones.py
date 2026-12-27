"""Breaker-to-breaker sections (zones) without breaker data (H.10, N2.3).

A *section* is the set of branches one protection operation removes. Real networks define sections from breaker
positions (node-breaker data); the public test cases have none, so the studies use one fixed rule that needs only
the case:

* a bus with exactly two branches, no generation and not the reference is a tap or tee inside a section, so its two
  branches belong to one section (chains merge);
* every other branch is its own section.

A section's outage removes its branches and isolates its interior buses (*dead* buses), whose load is lost.
:class:`p6bound.nonlinear.polar.Polar` and :class:`p6bound.nonlinear.cim.CIM` take the sections as ``elements=``.

A contingency (one section, or a pair) is *valid* when the network left after removing its branches and its dead
buses is connected and the reference bus is not dead. Other contingencies island part of the network that still
has load or generation; they are outside the model, as islanding branch pairs are in the branch studies.
"""
from __future__ import annotations

import networkx as nx
import numpy as np

__all__ = ["tapped_sections", "outage", "Sections"]


def tapped_sections(c):
    """Sections of the case ``c`` by the tap rule (module docstring): a list of branch lists."""
    f, t = np.asarray(c.f), np.asarray(c.t)
    deg = np.bincount(np.r_[f, t], minlength=c.nb)
    gen = np.zeros(c.nb, bool)
    gen[np.asarray(c.pv, int)] = True
    gen[c.ref] = True
    parent = list(range(c.nl))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i in range(c.nb):
        if deg[i] == 2 and not gen[i]:
            a, b = np.flatnonzero((f == i) | (t == i))
            parent[find(a)] = find(b)
    groups = {}
    for o in range(c.nl):
        groups.setdefault(find(o), []).append(o)
    return list(groups.values())


def outage(c, branches):
    """``(branches, dead buses)``: the buses all of whose branches are in ``branches``."""
    br = sorted({int(b) for b in branches})
    f, t = np.asarray(c.f), np.asarray(c.t)
    deg = np.bincount(np.r_[f, t], minlength=c.nb)
    inc = np.bincount(np.r_[f[br], t[br]], minlength=c.nb) if br else np.zeros(c.nb, int)
    return tuple(br), tuple(int(i) for i in range(c.nb) if deg[i] > 0 and inc[i] == deg[i])


class Sections:
    """The sections of a case and their valid single and pair contingencies."""

    def __init__(self, c, sections=None):
        self.c = c
        self.secs = [list(s) for s in (tapped_sections(c) if sections is None else sections)]
        self.G = nx.MultiGraph()
        self.G.add_nodes_from(range(c.nb))
        self.G.add_edges_from([(int(a), int(b), k) for k, (a, b) in enumerate(zip(c.f, c.t))])

    def branches(self, O):
        return sorted({b for o in np.atleast_1d(O) for b in self.secs[int(o)]})

    def outage(self, O):
        return outage(self.c, self.branches(O))

    def valid(self, O):
        br, dead = self.outage(O)
        if self.c.ref in dead:
            return False
        H = nx.restricted_view(self.G, dead, [(int(self.c.f[x]), int(self.c.t[x]), x) for x in br])
        return nx.is_connected(H)

    def singles(self):
        return np.array([e for e in range(len(self.secs)) if self.valid([e])], int)

    def pairs(self, el=None):
        """``K, J``: every valid pair of the valid sections ``el`` (default all), ``K < J``."""
        el = self.singles() if el is None else np.sort(np.asarray(el, int))
        K, J = [], []
        for a, k in enumerate(el):
            for j in el[a + 1:]:
                if self.valid([k, j]):
                    K.append(int(k))
                    J.append(int(j))
        return np.array(K, int), np.array(J, int)
