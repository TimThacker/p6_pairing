"""Synthetic node-breaker layouts over a bus-branch case and the TPL-001 P1 / P6 events they define (H.14, N2.3).

TPL-001-5.1, Table 1, note (c): simulate the removal of every element the protection system is expected to
disconnect. With breaker-to-breaker protection a P1 fault on one circuit or transformer can remove several
elements of the bus-branch model, and the two events of a P6 pair can remove more together than each does alone
(the first event's open breakers change what the second one isolates). The public test cases have no breaker data,
so :class:`Layout` puts one fixed, deterministic layout over any case (no per-system choices):

* **radial** (a bus with one branch): one node, no breaker. The branch's zone contains the bus, so a fault on it
  also loses the bus's load or unit (a unit-connected generator without its own breaker).
* **tap** (two branches, no generation, not the reference): one node, no breaker. Both branches and the tapped
  load are one zone (a tapped line or a transformer-terminated line).
* every other bus is a substation with one *position* per branch end and one for its injection (load, generation
  and shunts together). With ``share_transformers`` the first transformer end shares its position with the first
  line end when the bus has at least one transformer and two lines and keeps three positions (a line-transformer
  bank: no breaker between them, one zone). Up to ``ring_max`` positions form a **ring** (one breaker between
  neighbouring positions); more form a **breaker-and-a-half** layout (two busbars, diameters of two positions,
  three breakers each).

A *zone* is a set of nodes joined by equipment without a breaker between them, bounded by breakers. A fault in a
zone opens its boundary breakers and loses every piece of equipment in it. The P1 elements of the search are the
zones that contain branches; the zones of injection positions are generator / load events, which are not P6 events.

:meth:`Layout.event` processes a set of faulted zones (one: a P1 event; two: a P6 pair, without system adjustments
in between) on the switching state: the topology after the breakers open splits each substation's live nodes into
parts. A part with one branch end and nothing else leaves that branch open at one end (it is lost, and the loss can
propagate); a part with only the injection loses it. The event is

* ``"branch"`` when every bus keeps at most one part with branches and an injection is lost only with its bus. It
  is then exactly the outage of its lost branches with the buses left without branches *dead* (their equations
  replaced by ``x = x_base``; :meth:`p6bound.common.zones.Sections.outage`), the form the zone bounds (H.10) take;
* ``"topology"`` otherwise: a bus split or an injection isolated at a live bus.

The P1 element of a zone is the branch set its own event removes (the zone's branches, plus any branch its breakers
leave open at one end). A pair is ``additive`` when it is a branch event that removes exactly the disjoint union of
its two elements: the search keys it with the zone bounds. Every other pair (a topology event, or a branch event
that also loses a branch neither single does) has no key; the search evaluates it (:func:`solve`) and never
excludes it.

An event is *valid* when the reference keeps its bus and injection and the live network is connected; others
island part of the network and are outside the model, as before.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

__all__ = ["Layout", "Event", "solve"]


class _DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        p = self.p
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


@dataclass
class Event:
    zones: tuple
    opened: tuple                       # breaker ids
    lost: tuple                         # bus-branch branches lost (sorted)
    dead: tuple                         # buses left without a branch (their injection is lost)
    splits: dict = field(default_factory=dict)   # bus -> [[(branch, side), ...] per extra part]
    inj_lost: tuple = ()                # live buses whose injection is isolated and lost
    kind: str = "branch"                # "branch" or "topology"
    additive: bool = True               # lost == the disjoint union of the P1 elements' branches
    valid: bool = True


class Layout:
    """A synthetic node-breaker layout over the :class:`p6bound.nonlinear.ac.ACCase` ``c`` (module docstring)."""

    def __init__(self, c, ring_max=6, share_transformers=True):
        self.c = c
        nb, nl = c.nb, c.nl
        f, t = np.asarray(c.f), np.asarray(c.t)
        br, kv = c.branch.real, c.bus.real[:, 9]
        self.is_tr = ((br[:, 8] != 1) & (br[:, 8] != 0)) | (br[:, 9] != 0) | (kv[f] != kv[t])
        gen = np.zeros(nb, bool)
        gen[np.asarray(c.pv, int)] = True
        gen[c.ref] = True
        bus = c.bus.real
        self.has_inj = gen | (np.abs(c.Pspec) > 1e-9) | (np.abs(c.Qspec) > 1e-9) | (bus[:, 4] != 0) | (bus[:, 5] != 0)
        ends = [[] for _ in range(nb)]
        for k in range(nl):
            ends[f[k]].append((k, 0))
            ends[t[k]].append((k, 1))
        self.node_bus, self.end_node = [], np.full((nl, 2), -1)
        self.inj_node = np.full(nb, -1)
        self.breakers, self.scheme = [], [""] * nb      # breakers: (node a, node b, bus)
        self.busbar = set()

        def node(b):
            self.node_bus.append(b)
            return len(self.node_bus) - 1
        for b in range(nb):
            E = sorted(ends[b])
            if len(E) == 1 or (len(E) == 2 and not gen[b]):
                n = node(b)
                for k, s in E:
                    self.end_node[k, s] = n
                if self.has_inj[b]:
                    self.inj_node[b] = n
                self.scheme[b] = "radial" if len(E) == 1 else "tap"
                continue
            pos = [[e] for e in E]
            if share_transformers:
                tr = [i for i, (k, _) in enumerate(E) if self.is_tr[k]]
                ln = [i for i, (k, _) in enumerate(E) if not self.is_tr[k]]
                if tr and len(ln) >= 2 and len(E) - 1 + int(self.has_inj[b]) >= 3:   # keep three positions
                    a, l0 = tr[0], ln[0]
                    pos[min(a, l0)] = [E[a], E[l0]]
                    pos[max(a, l0)] = None
                    pos = [q for q in pos if q is not None]
            if self.has_inj[b]:
                pos.append(["inj"])
            nodes = []
            for q in pos:
                n = node(b)
                nodes.append(n)
                for e in q:
                    if e == "inj":
                        self.inj_node[b] = n
                    else:
                        self.end_node[e[0], e[1]] = n
            p = len(nodes)
            if p == 1:                                  # cannot happen (two ends at least), kept for safety
                self.scheme[b] = "single"
            elif p <= ring_max:
                self.scheme[b] = "ring"
                for i in range(p):
                    self.breakers.append((nodes[i], nodes[(i + 1) % p], b))
                    if p == 2:                          # a ring of two positions: two breakers between them
                        self.breakers.append((nodes[1], nodes[0], b))
                        break
            else:
                self.scheme[b] = "baah"
                b1, b2 = node(b), node(b)
                self.busbar |= {b1, b2}
                for i in range(0, p, 2):
                    if i + 1 < p:
                        self.breakers += [(b1, nodes[i], b), (nodes[i], nodes[i + 1], b), (nodes[i + 1], b2, b)]
                    else:
                        self.breakers += [(b1, nodes[i], b), (nodes[i], b2, b)]
        self.node_bus = np.array(self.node_bus)
        self.nn = len(self.node_bus)
        # zones: nodes joined by branches (no breaker between them)
        d = _DSU(self.nn)
        for k in range(nl):
            d.union(int(self.end_node[k, 0]), int(self.end_node[k, 1]))
        root = np.array([d.find(n) for n in range(self.nn)])
        groups = {}
        for k in range(nl):
            groups.setdefault(int(root[self.end_node[k, 0]]), []).append(k)
        self.zone_roots = sorted(groups, key=lambda r: min(groups[r]))
        self.zone_branches = [sorted(groups[r]) for r in self.zone_roots]  # the branches of each zone
        self.elements = [list(z) for z in self.zone_branches]
        self.zone_nodes = [np.flatnonzero(root == r).tolist() for r in self.zone_roots]
        nbk = np.zeros(self.nn, object)
        for n in range(self.nn):
            nbk[n] = []
        for i, (a, b_, _) in enumerate(self.breakers):
            nbk[a].append(i)
            nbk[b_].append(i)
        self.node_breakers = nbk
        self.boundary = [sorted({i for n in zn for i in nbk[n]}) for zn in self.zone_nodes]
        self.bus_nodes = [np.flatnonzero(self.node_bus == b).tolist() for b in range(nb)]
        self.bus_breakers = [[] for _ in range(nb)]
        for i, (_, _, b) in enumerate(self.breakers):
            self.bus_breakers[b].append(i)
        self.G = nx.MultiGraph()
        self.G.add_nodes_from(range(nb))
        self.G.add_edges_from([(int(a), int(b), k) for k, (a, b) in enumerate(zip(f, t))])
        # the P1 element of a zone is what its own event removes: the zone's branches and any branch the opened
        # breakers leave open at one end (a single event with a bus split keeps its zone's branches; its pairs
        # are then topology events)
        for z in range(len(self.zone_branches)):
            ev = self.event([z])
            if not ev.splits and not ev.inj_lost:
                self.elements[z] = list(ev.lost)

    # ------------------------------------------------------------------ statistics
    def summary(self):
        from collections import Counter
        sizes = Counter(len(e) for e in self.elements)
        grown = sum(1 for a, b in zip(self.elements, self.zone_branches) if len(a) > len(b))
        zb = [{int(self.node_bus[n]) for n in zn} for zn in self.zone_nodes]
        dead_in = sum(1 for e in self.elements if self._dead_of(e))
        return dict(buses=self.c.nb, branches=self.c.nl, nodes=self.nn, breakers=len(self.breakers),
                    schemes=dict(Counter(self.scheme)), p1_elements=len(self.elements),
                    multi_branch_elements=sum(1 for e in self.elements if len(e) > 1),
                    element_sizes={int(k): int(v) for k, v in sorted(sizes.items())},
                    elements_with_dead_buses=int(dead_in),
                    elements_spanning_3plus_buses=sum(1 for z in zb if len(z) >= 3),
                    elements_with_open_ended_branches=grown)

    def _dead_of(self, br):
        f, t = self.c.f, self.c.t
        deg = np.bincount(np.r_[f, t], minlength=self.c.nb)
        inc = np.bincount(np.r_[f[br], t[br]], minlength=self.c.nb)
        return [int(i) for i in range(self.c.nb) if deg[i] > 0 and inc[i] == deg[i]]

    # ------------------------------------------------------------------ events
    def event(self, Z):
        """Process the simultaneous fault of the zones (P1 elements) ``Z`` on the switching state."""
        c = self.c
        Z = tuple(sorted(int(z) for z in np.atleast_1d(Z)))
        opened = sorted({i for z in Z for i in self.boundary[z]})
        dead_nodes = {n for z in Z for n in self.zone_nodes[z]}
        zone_br = sorted({k for z in Z for k in self.elements[z]})
        lost = set(zone_br)
        op = set(opened)
        touched = sorted({self.breakers[i][2] for i in opened} | {int(self.node_bus[n]) for n in dead_nodes})
        # parts of every touched substation after the breakers open
        parts = {}
        for b in touched:
            nodes = [n for n in self.bus_nodes[b] if n not in dead_nodes]
            idx = {n: i for i, n in enumerate(nodes)}
            d = _DSU(len(nodes))
            for i in self.bus_breakers[b]:
                a, b_, _ = self.breakers[i]
                if i not in op and a in idx and b_ in idx:
                    d.union(idx[a], idx[b_])
            g = {}
            for n in nodes:
                g.setdefault(d.find(idx[n]), set()).add(n)
            parts[b] = list(g.values())
        node_ends = {}
        for k in range(c.nl):
            for s in (0, 1):
                node_ends.setdefault(int(self.end_node[k, s]), []).append((k, s))
        inj_lost = set()
        changed = True
        while changed:                                  # open-ended branches are lost; the loss can propagate
            changed = False
            for b, P in parts.items():
                for part in P:
                    e = [(k, s) for n in part for (k, s) in node_ends.get(n, []) if k not in lost]
                    inj = self.inj_node[b] in part
                    if len(e) == 1 and not inj:
                        lost.add(e[0][0])
                        changed = True
        lost = sorted(lost)
        dead = self._dead_of(lost) if lost else []
        dset = set(dead)
        splits, split = {}, False
        for b, P in parts.items():
            live = []
            for part in P:
                e = [(k, s) for n in part for (k, s) in node_ends.get(n, []) if k not in lost]
                inj = self.inj_node[b] in part
                if e:
                    live.append((inj, e))
            has_inj_node = self.inj_node[b] >= 0
            inj_alive = any(inj for inj, _ in live)
            if b not in dset and has_inj_node and self.has_inj[b] and not inj_alive:
                inj_lost.add(b)
            if len(live) > 1:
                split = True
                live.sort(key=lambda x: (not x[0], -len(x[1])))           # main part: the injection, else largest
                splits[b] = [e for _, e in live[1:]]
        # dead-bus injections of the bus-branch model: a dead bus loses its injection (consistent with zones.outage)
        kind = "topology" if (split or inj_lost) else "branch"
        els = [set(self.elements[z]) for z in Z]
        union = set().union(*els)
        additive = kind == "branch" and sum(map(len, els)) == len(union) and lost == sorted(union)
        ev = Event(zones=Z, opened=tuple(opened), lost=tuple(lost), dead=tuple(dead), splits=splits,
                   inj_lost=tuple(sorted(inj_lost)), kind=kind, additive=additive)
        ev.valid = self._valid(ev)
        return ev

    def _valid(self, ev):
        c = self.c
        if c.ref in ev.dead or c.ref in ev.inj_lost:
            return False
        dead = set(ev.dead)
        lost = set(ev.lost)
        moved = {}
        nid = c.nb
        for b, P in ev.splits.items():
            for part in P:
                for e in part:
                    moved[e] = nid
                nid += 1
        H = nx.Graph()
        H.add_nodes_from([b for b in range(c.nb) if b not in dead])
        H.add_nodes_from(range(c.nb, nid))
        for k in range(c.nl):
            if k in lost:
                continue
            a = moved.get((k, 0), int(c.f[k]))
            b = moved.get((k, 1), int(c.t[k]))
            H.add_edge(a, b)
        return nx.is_connected(H)

    def singles(self):
        """Events of every P1 element, and the valid ones' ids."""
        evs = [self.event([z]) for z in range(len(self.elements))]
        return evs, np.array([z for z, e in enumerate(evs) if e.valid], int)

    def pairs(self, el):
        """P6 pair events over the valid elements ``el``: ``K, J`` and the events of the valid pairs."""
        K, J, E = [], [], []
        el = np.sort(np.asarray(el, int))
        for a, k in enumerate(el):
            for j in el[a + 1:]:
                ev = self.event([k, j])
                if ev.valid:
                    K.append(int(k))
                    J.append(int(j))
                    E.append(ev)
        return np.array(K, int), np.array(J, int), E


def solve(c, ev, tol=1e-11, maxit=30):
    """Polar Newton for the post-event network of ``ev`` (bus splits, isolated injections, extra branches), the
    equations :meth:`p6bound.nonlinear.polar.Polar.newton_outage` solves for a branch event: specified P (and Q at PQ buses)
    from the base, PV magnitudes fixed, the reference free; dead buses are left out (held at base).

    Returns ``ok``, ``vm`` (original buses; a split bus reports its main part), ``vm_extra`` (one per extra part,
    with its parent bus) and ``flows`` (max-end MVA per original branch, 0 when lost)."""
    from pandapower.pypower.dSbus_dV import dSbus_dV
    from pandapower.pypower.makeYbus import makeYbus
    nb = c.nb
    bus = c.bus.real.copy()
    branch = c.branch.real.copy()
    parent = []
    for b, P in ev.splits.items():
        for part in P:
            nid = nb + len(parent)
            parent.append(b)
            for k, s in part:
                branch[k, s] = nid
    if parent:
        extra = bus[parent].copy()
        extra[:, 0] = np.arange(nb, nb + len(parent))
        extra[:, 1] = 1
        extra[:, 2:6] = 0
        bus = np.vstack([bus, extra])
    branch[list(ev.lost), 10] = 0
    S = np.r_[c.Pspec + 1j * c.Qspec, np.zeros(len(parent))]
    typ = np.r_[np.where(np.isin(np.arange(nb), c.pv), 2, 1), np.ones(len(parent), int)]
    typ[c.ref] = 3
    for b in ev.inj_lost:
        S[b] = 0
        bus[b, 4:6] = 0
        if typ[b] == 2:
            typ[b] = 1
    Y, Yf, Yt = makeYbus(c.base, bus, branch)
    Y, Yf, Yt = sp.csr_matrix(Y), sp.csr_matrix(Yf), sp.csr_matrix(Yt)
    n = len(bus)
    live = np.ones(n, bool)
    live[list(ev.dead)] = False
    pv = np.flatnonzero(live & (typ == 2))
    pq = np.flatnonzero(live & (typ == 1))
    pvpq = np.r_[pv, pq]
    V = np.r_[c.V0, c.V0[parent] if parent else np.zeros(0)]
    Va, Vm = np.angle(V), np.abs(V)
    ok = False
    for _ in range(maxit + 1):
        V = Vm * np.exp(1j * Va)
        mis = V * np.conj(Y @ V) - S
        F = np.r_[mis.real[pvpq], mis.imag[pq]]
        if np.abs(F).max() < tol:
            ok = True
            break
        dVm, dVa = dSbus_dV(Y, V)
        dVm, dVa = sp.csr_matrix(dVm), sp.csr_matrix(dVa)
        Jm = sp.vstack([sp.hstack([dVa[pvpq][:, pvpq].real, dVm[pvpq][:, pq].real]),
                        sp.hstack([dVa[pq][:, pvpq].imag, dVm[pq][:, pq].imag])]).tocsc()
        try:
            dx = spl.splu(Jm).solve(-F)
        except RuntimeError:
            break
        if not np.all(np.isfinite(dx)) or np.abs(dx).max() > 10:
            break
        Va[pvpq] += dx[:len(pvpq)]
        Vm[pq] += dx[len(pvpq):]
    V = Vm * np.exp(1j * Va)
    V[~live] = np.r_[c.V0, c.V0[parent] if parent else np.zeros(0)][~live]
    f, t = branch[:, 0].astype(int), branch[:, 1].astype(int)
    fl = np.maximum(np.abs(V[f] * np.conj(Yf @ V)), np.abs(V[t] * np.conj(Yt @ V)))
    fl[list(ev.lost)] = 0.0
    return ok, np.abs(V[:nb]), [(int(b), float(v)) for b, v in zip(parent, np.abs(V[nb:]))], fl
