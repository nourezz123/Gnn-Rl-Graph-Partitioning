"""Non-learned baselines. Each function returns an int64 array: node -> part in [0, k)."""
from __future__ import annotations

import networkx as nx
import numpy as np
from networkx.algorithms.community import kernighan_lin_bisection

from .graphs import GraphArrays, node_order, to_arrays
from .metrics import capacity


# --------------------------------------------------------------------------------------------
# Streaming heuristics (same node order as the RL environment)
# --------------------------------------------------------------------------------------------
def random_partition(ga: GraphArrays, k: int, eps: float, order: np.ndarray,
                     rng: np.random.Generator) -> np.ndarray:
    cap = capacity(ga, k, eps)
    loads = np.zeros(k)
    assign = -np.ones(ga.n, dtype=np.int64)
    for v in order:
        w = ga.node_w[v]
        feas = np.flatnonzero(loads + w <= cap + 1e-9)
        p = int(rng.choice(feas)) if feas.size else int(np.argmin(loads))
        assign[v] = p
        loads[p] += w
    return assign


def ldg_partition(ga: GraphArrays, k: int, eps: float, order: np.ndarray) -> np.ndarray:
    """Linear Deterministic Greedy (Stanton & Kliot, 2012).

    score(p) = (# neighbour weight already in p) * (1 - load_p / cap); ties go to the lighter part.
    """
    cap = capacity(ga, k, eps)
    loads = np.zeros(k)
    nbr_part = np.zeros((ga.n, k))
    assign = -np.ones(ga.n, dtype=np.int64)
    for v in order:
        w = ga.node_w[v]
        feas = loads + w <= cap + 1e-9
        if not feas.any():
            feas[np.argmin(loads)] = True
        score = nbr_part[v] * (1.0 - loads / cap) - 1e-6 * loads / cap
        score[~feas] = -np.inf
        p = int(np.argmax(score))
        assign[v] = p
        loads[p] += w
        lo, hi = ga.indptr[v], ga.indptr[v + 1]
        nbr_part[ga.indices[lo:hi], p] += ga.data[lo:hi]
    return assign


# --------------------------------------------------------------------------------------------
# Classical global methods
# --------------------------------------------------------------------------------------------
def _fiedler(G: nx.Graph, nodes: list) -> np.ndarray:
    n = len(nodes)
    if n <= 2:
        return np.arange(n, dtype=float)
    L = nx.laplacian_matrix(G, nodelist=nodes, weight="weight").astype(float)
    if n <= 3000:
        _, vecs = np.linalg.eigh(L.toarray())
        return vecs[:, 1]
    from scipy.sparse.linalg import eigsh
    _, vecs = eigsh(L, k=2, which="SM")
    return vecs[:, 1]


def spectral_partition(G: nx.Graph, k: int) -> np.ndarray:
    """Recursive spectral bisection: sort by Fiedler vector, split at the weighted quantile k_left/k."""
    assign = np.zeros(G.number_of_nodes(), dtype=np.int64)
    w = nx.get_node_attributes(G, "w")

    def rec(nodes: list, parts: list[int]):
        if len(parts) == 1:
            assign[nodes] = parts[0]
            return
        k_left = len(parts) // 2
        f = _fiedler(G.subgraph(nodes), nodes)
        order = [nodes[i] for i in np.argsort(f, kind="stable")]
        weights = np.array([w.get(u, 1.0) for u in order])
        target = weights.sum() * k_left / len(parts)
        cut_at = int(np.searchsorted(np.cumsum(weights), target - 1e-9) + 1)
        cut_at = min(max(cut_at, 1), len(order) - 1) if len(order) > 1 else len(order)
        rec(order[:cut_at], parts[:k_left])
        rec(order[cut_at:], parts[k_left:])

    rec(list(range(G.number_of_nodes())), list(range(k)))
    return assign


def kl_partition(G: nx.Graph, k: int, seed: int = 0) -> np.ndarray:
    """Recursive Kernighan-Lin bisection (needs k to be a power of two; ignores node weights)."""
    if k & (k - 1):
        raise ValueError("Kernighan-Lin recursion needs k to be a power of two")
    rng = np.random.default_rng(seed)
    parts = [list(G.nodes)]
    while len(parts) < k:
        new_parts = []
        for nodes in parts:
            a, b = kernighan_lin_bisection(G.subgraph(nodes), weight="weight",
                                           seed=int(rng.integers(0, 2**31 - 1)))
            new_parts += [sorted(a), sorted(b)]
        parts = new_parts
    assign = np.zeros(G.number_of_nodes(), dtype=np.int64)
    for p, nodes in enumerate(parts):
        assign[nodes] = p
    return assign


def metis_available() -> bool:
    try:
        import pymetis  # noqa: F401
        return True
    except Exception:
        return False


def metis_partition(ga: GraphArrays, k: int) -> np.ndarray:
    """METIS through pymetis (optional dependency)."""
    import pymetis
    vweights = np.rint(ga.node_w).astype(np.int64).tolist()
    _, membership = pymetis.part_graph(k, xadj=ga.indptr.tolist(), adjncy=ga.indices.tolist(),
                                       vweights=vweights)
    return np.asarray(membership, dtype=np.int64)


# --------------------------------------------------------------------------------------------
# Convenience dispatcher
# --------------------------------------------------------------------------------------------
SEEDED = {"random", "kl"}


def run_baseline(name: str, G: nx.Graph, k: int, eps: float, order_kind: str = "bfs",
                 seed: int = 0, ga: GraphArrays | None = None,
                 order: np.ndarray | None = None) -> np.ndarray:
    ga = ga or to_arrays(G)
    rng = np.random.default_rng(seed)
    if order is None:
        order = node_order(ga, order_kind, rng)
    if name == "random":
        return random_partition(ga, k, eps, order, rng)
    if name == "ldg":
        return ldg_partition(ga, k, eps, order)
    if name == "spectral":
        return spectral_partition(G, k)
    if name == "kl":
        return kl_partition(G, k, seed)
    if name == "metis":
        return metis_partition(ga, k)
    raise ValueError(f"unknown baseline '{name}'")
