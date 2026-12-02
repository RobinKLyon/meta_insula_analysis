"""
Channel adjacency graphs for spatiotemporal cluster tests.

A cluster test over time alone corrects each channel in isolation: a cluster is
a run of suprathreshold *timepoints* within one channel, and channels only meet
afterwards, in a count test that keeps a channel's verdict and discards its
effect size and sign. An effect that is weak in every contact but spread over
several neighbouring ones accumulates no evidence anywhere. Adding a spatial
dimension fixes that, and the only thing it needs is a definition of which
channels are neighbours.

Two rules, with different assumptions:

:func:`shaft_adjacency`
    Bipolar channels on the same depth electrode whose contact intervals touch.
    Conservative and physically meaningful — consecutive contacts sit a few
    millimetres apart along one trajectory. Cannot link across shafts, by
    construction.

:func:`mni_adjacency`
    Channels within a distance in MNI space. The only way to link across
    shafts, and the weaker rule: coordinates are the midpoint of a bipolar
    pair, and two trajectories passing close to one another get joined even
    though nothing says the tissue between them is functionally continuous.

A channel whose name does not parse is left isolated rather than guessed at.
That degrades the test to the time-only one for that channel and never invents a
neighbour.

Provenance: ``pink_absence/analysis/ieeg/spatiotemporal_cluster.py``.
"""

from __future__ import annotations

import re

import numpy as np

#: ``A1-A2`` or ``A'1-A'2``; the prime distinguishes the two hemispheres' shafts
#: of the same letter and must never be collapsed.
BIPOLAR_RE = re.compile(r"^(?P<s1>[A-Za-z]+'?)(?P<n1>\d+)-(?P<s2>[A-Za-z]+'?)(?P<n2>\d+)$")


def parse_bipolar(name):
    """``(shaft, low_contact, high_contact)`` for a bipolar label, or ``None``.

    A bipolar channel spans two contacts, so it is represented by that interval
    rather than by a single position.
    """
    m = BIPOLAR_RE.match(str(name).strip())
    if not m or m.group("s1") != m.group("s2"):
        return None
    a, b = int(m.group("n1")), int(m.group("n2"))
    return m.group("s1"), min(a, b), max(a, b)


def shaft_adjacency(ch_names, max_gap=0):
    """Neighbouring bipolar channels on the same shaft, as a sparse boolean graph.

    Two channels are adjacent when their contact intervals share a contact:
    ``B1-B2`` and ``B2-B3`` do, ``B1-B2`` and ``B3-B4`` do not.

    `max_gap` loosens this by that many contacts. It matters because channel
    screening leaves holes: with ``B2-B3`` rejected, ``B1-B2`` and ``B3-B4`` are
    no longer neighbours under the strict rule even though the tissue between
    them is continuous. Default 0 (strict); 1 bridges a single rejected channel.
    """
    from scipy import sparse

    parsed = [parse_bipolar(c) for c in ch_names]
    n = len(ch_names)
    rows, cols = [], []
    for i in range(n):
        if parsed[i] is None:
            continue
        si, lo_i, hi_i = parsed[i]
        for j in range(i + 1, n):
            if parsed[j] is None or parsed[j][0] != si:
                continue
            _, lo_j, hi_j = parsed[j]
            if max(0, max(lo_i, lo_j) - min(hi_i, hi_j)) <= max_gap:
                rows += [i, j]
                cols += [j, i]
    return sparse.coo_array((np.ones(len(rows), bool), (rows, cols)), shape=(n, n))


def mni_adjacency(ch_names, coords, max_mm=10.0):
    """Channels within `max_mm` of each other in MNI space.

    `coords` is either an ``(n_channels, 3)`` array aligned with `ch_names`, or
    a mapping from channel name to xyz. Channels with missing coordinates are
    left isolated.
    """
    from scipy import sparse

    n = len(ch_names)
    xyz = np.full((n, 3), np.nan)
    if isinstance(coords, dict):
        for i, ch in enumerate(ch_names):
            v = coords.get(ch)
            if v is not None:
                xyz[i] = np.asarray(v, float)
    else:
        xyz[:] = np.asarray(coords, float)

    from scipy.spatial.distance import cdist

    idx = np.flatnonzero(np.all(np.isfinite(xyz), axis=1))
    close = cdist(xyz[idx], xyz[idx]) <= max_mm
    np.fill_diagonal(close, False)
    a, b = np.nonzero(close)                      # both directions, as the loop gave them
    return sparse.coo_array((np.ones(a.size, bool), (idx[a], idx[b])), shape=(n, n))


def chain_adjacency(n):
    """Neighbours along an ordered axis: item ``i`` touches ``i - 1`` and ``i + 1``.

    For a cluster test whose "channels" are not channels but positions on an ordered axis, such as
    the training times of a temporal generalisation matrix (train time x test time): a cluster
    then spreads over neighbouring training times as it does over neighbouring test times.

    >>> from seegma.stats import chain_adjacency
    >>> chain_adjacency(4).toarray().astype(int).tolist()
    [[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]]
    """
    from scipy import sparse

    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    i = np.arange(n - 1)
    return sparse.coo_array((np.ones(2 * (n - 1), bool), (np.r_[i, i + 1], np.r_[i + 1, i])),
                            shape=(n, n))


def channel_adjacency(ch_names, mode="shaft", coords=None, max_mm=10.0, max_gap=0):
    """Dispatch on `mode`: ``"shaft"``, ``"mni"``, ``"both"`` or ``"none"``.

    ``"none"`` returns ``None``, which makes the cluster test fall back to
    independent time-chains per channel — i.e. exactly the time-only test.

    Examples
    --------
    >>> from seegma.stats import channel_adjacency
    >>> names = ["A1-A2", "A2-A3", "A3-A4", "B1-B2", "B2-B3"]
    >>> adj = channel_adjacency(names, mode="shaft")
    >>> type(adj).__name__, adj.shape       # sparse, as the cluster test wants
    ('coo_array', (5, 5))

    Neighbours on a shaft are connected; different shafts are not, because
    nothing links the end of shaft A to the start of shaft B:

    >>> dense = adj.toarray()
    >>> bool(dense[0, 1]), bool(dense[2, 3])
    (True, False)
    """
    if mode == "none":
        return None
    if mode == "shaft":
        return shaft_adjacency(ch_names, max_gap=max_gap)
    if mode == "mni":
        if coords is None:
            raise ValueError("mode='mni' needs coords")
        return mni_adjacency(ch_names, coords, max_mm=max_mm)
    if mode == "both":
        if coords is None:
            raise ValueError("mode='both' needs coords")
        a = shaft_adjacency(ch_names, max_gap=max_gap).tocsr()
        b = mni_adjacency(ch_names, coords, max_mm=max_mm).tocsr()
        return (a + b).astype(bool).tocoo()
    raise ValueError(f"unknown mode {mode!r}")


def describe_adjacency(graph, ch_names):
    """Human-readable summary: edges, isolated channels, degree distribution.

    Always look at this before trusting a spatiotemporal test. A graph that is
    denser than the anatomy justifies will pool evidence across tissue that is
    not continuous, and one that is empty silently reduces the test to the
    time-only version.

    >>> from seegma.stats import channel_adjacency, describe_adjacency
    >>> names = ["A1-A2", "A2-A3", "A3-A4", "B1-B2", "B2-B3", "C1-C2"]
    >>> describe_adjacency(channel_adjacency(names, mode="shaft"), names)
    {'n_channels': 6, 'n_edges': 3, 'isolated': ['C1-C2'], 'mean_degree': 1.0}
    """
    if graph is None:
        return {"n_channels": len(ch_names), "n_edges": 0,
                "isolated": list(ch_names), "mean_degree": 0.0}
    g = graph.tocsr()
    deg = np.asarray(g.sum(axis=1)).ravel()
    return {"n_channels": len(ch_names),
            "n_edges": int(g.nnz // 2),
            "isolated": [c for c, d in zip(ch_names, deg) if d == 0],
            "mean_degree": float(deg.mean())}
