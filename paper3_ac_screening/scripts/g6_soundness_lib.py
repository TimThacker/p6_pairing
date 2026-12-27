"""Element and pair sampling shared by the generality scripts (the same scheme as ``g6_soundness.py``)."""
import networkx as nx
import numpy as np


def graph(c):
    G = nx.MultiGraph()
    G.add_nodes_from(range(c.nb))
    for o in range(c.nl):
        G.add_edge(int(c.f[o]), int(c.t[o]), key=o)
    return G


def connected_without(G, c, outs):
    H = G.copy()
    for o in outs:
        H.remove_edge(int(c.f[o]), int(c.t[o]), key=int(o))
    return nx.is_connected(H)


def sample_pairs(c, rng, n_el, n_pairs):
    """Non-bridge elements (``n_el`` sampled when there are more) and their non-islanding pairs."""
    G = graph(c)
    single = [o for o in range(c.nl) if connected_without(G, c, [o])]
    el = np.sort(rng.choice(single, n_el, replace=False)) if len(single) > n_el else np.array(single)
    KK, JJ = [], []
    for a, k in enumerate(el):
        for j in el[a + 1:]:
            if connected_without(G, c, [k, j]):
                KK.append(k)
                JJ.append(j)
    K, J = np.array(KK), np.array(JJ)
    if len(K) > n_pairs:
        s = np.sort(rng.choice(len(K), n_pairs, replace=False))
        K, J = K[s], J[s]
    return el, K, J


def nonbridges_fast(c):
    """The branches whose loss keeps the network connected: ``[o for o in range(c.nl) if connected_without(G, c, [o])]``
    in one pass (bridge search) instead of one graph copy per branch."""
    f, t = np.asarray(c.f, int), np.asarray(c.t, int)
    G = nx.Graph()
    G.add_nodes_from(range(c.nb))
    G.add_edges_from(zip(f.tolist(), t.tolist()))
    if not nx.is_connected(G):
        return []
    mult = {}
    for a, b in zip(f.tolist(), t.tolist()):
        mult[(min(a, b), max(a, b))] = mult.get((min(a, b), max(a, b)), 0) + 1
    br = {(min(a, b), max(a, b)) for a, b in nx.bridges(G)}
    return [o for o in range(c.nl) if not ((min(f[o], t[o]), max(f[o], t[o])) in br and mult[(min(f[o], t[o]), max(f[o], t[o]))] == 1)]


def sample_pairs_fast(c, rng, n_el, n_pairs):
    """:func:`sample_pairs` with the same result, for large networks."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    f, t = np.asarray(c.f, int), np.asarray(c.t, int)
    single = nonbridges_fast(c)
    el = np.sort(rng.choice(single, n_el, replace=False)) if len(single) > n_el else np.array(single)
    KK, JJ = [], []
    keep = np.ones(c.nl, bool)
    for a, k in enumerate(el):
        for j in el[a + 1:]:
            keep[[k, j]] = False
            g = sp.coo_matrix((np.ones(c.nl - 2), (f[keep], t[keep])), shape=(c.nb, c.nb))
            if connected_components(g, directed=False, return_labels=False) == 1:
                KK.append(k)
                JJ.append(j)
            keep[[k, j]] = True
    K, J = np.array(KK), np.array(JJ)
    if len(K) > n_pairs:
        s = np.sort(rng.choice(len(K), n_pairs, replace=False))
        K, J = K[s], J[s]
    return el, K, J
