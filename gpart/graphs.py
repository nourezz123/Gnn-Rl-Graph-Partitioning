"""Graph generation, loading, perturbation and conversion to arrays.

All graphs are returned as undirected, connected (largest connected component) NetworkX graphs
with integer node labels 0..n-1, node attribute "w" (node weight) and edge attribute "weight".
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np

GRAPH_KINDS = ("er", "ba", "sbm", "rgg", "ws")
BUILTIN_REAL = ("karate", "les_miserables", "florentine", "davis")


# --------------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------------
def _finalize(G: nx.Graph, rng: np.random.Generator, node_weights: str = "unit") -> nx.Graph:
    G = nx.Graph(G)  # drop direction / multi-edges
    G.remove_edges_from(list(nx.selfloop_edges(G)))
    if G.number_of_nodes() == 0:
        raise ValueError("empty graph")
    cc = max(nx.connected_components(G), key=len)
    G = nx.convert_node_labels_to_integers(G.subgraph(cc).copy())
    for u in G.nodes:
        if node_weights == "keep":
            G.nodes[u]["w"] = float(G.nodes[u].get("w", 1.0))
        elif node_weights == "unit":
            G.nodes[u]["w"] = 1.0
        else:  # "random"
            G.nodes[u]["w"] = float(rng.integers(1, 5))
    for _, _, d in G.edges(data=True):
        d["weight"] = 1.0
    return G


def make_graph(kind: str, n: int, rng: np.random.Generator, avg_deg: float = 6.0,
               k: int = 4, node_weights: str = "unit") -> nx.Graph:
    """Create one random graph of a given family with roughly `avg_deg` average degree."""
    seed = int(rng.integers(0, 2**31 - 1))
    if kind == "er":
        G = nx.gnp_random_graph(n, min(1.0, avg_deg / max(n - 1, 1)), seed=seed)
    elif kind == "ba":
        G = nx.barabasi_albert_graph(n, max(1, int(round(avg_deg / 2))), seed=seed)
    elif kind == "sbm":
        # k planted communities, p_out = p_in / 8
        sizes = [n // k + (1 if i < n % k else 0) for i in range(k)]
        ratio = 1.0 / 8.0
        p_in = avg_deg / ((n / k - 1) + ratio * (n - n / k))
        p_in = min(1.0, p_in)
        p_out = p_in * ratio
        probs = [[p_in if i == j else p_out for j in range(k)] for i in range(k)]
        G = nx.stochastic_block_model(sizes, probs, seed=seed)
    elif kind == "rgg":
        radius = float(np.sqrt(avg_deg / (np.pi * n)))
        G = nx.random_geometric_graph(n, radius, seed=seed)
    elif kind == "ws":
        kk = max(2, int(round(avg_deg)) // 2 * 2)
        G = nx.watts_strogatz_graph(n, kk, 0.1, seed=seed)
    else:
        raise ValueError(f"unknown graph kind '{kind}', choose from {GRAPH_KINDS}")
    G = _finalize(G, rng, node_weights)
    G.graph["kind"] = kind
    return G


def sample_graph(dist_cfg: dict, rng: np.random.Generator, k: int) -> nx.Graph:
    """Sample a graph from a distribution config: {kinds, n_min, n_max, avg_deg, node_weights}."""
    kinds = dist_cfg.get("kinds", ["er", "ba", "sbm"])
    kind = kinds[int(rng.integers(len(kinds)))]
    n = int(rng.integers(dist_cfg.get("n_min", 40), dist_cfg.get("n_max", 80) + 1))
    return make_graph(kind, n, rng, avg_deg=dist_cfg.get("avg_deg", 6.0), k=k,
                      node_weights=dist_cfg.get("node_weights", "unit"))


def make_graph_set(dist_cfg: dict, count: int, seed: int, k: int) -> list[nx.Graph]:
    """A fixed, reproducible list of graphs (used for val/test splits)."""
    rng = np.random.default_rng(seed)
    return [sample_graph(dist_cfg, rng, k) for _ in range(count)]


def perturb_graph(G: nx.Graph, frac: float, rng: np.random.Generator) -> nx.Graph:
    """Rewire a fraction of edges: remove `frac*m` random edges and add as many random non-edges."""
    H = G.copy()
    edges = list(H.edges())
    m = len(edges)
    n_change = int(round(frac * m))
    if n_change == 0:
        return H
    remove_idx = rng.choice(m, size=n_change, replace=False)
    H.remove_edges_from([edges[i] for i in remove_idx])
    n = H.number_of_nodes()
    added = 0
    tries = 0
    while added < n_change and tries < 100 * n_change:
        u, v = int(rng.integers(n)), int(rng.integers(n))
        tries += 1
        if u != v and not H.has_edge(u, v):
            H.add_edge(u, v, weight=1.0)
            added += 1
    out = _finalize(H, rng, "keep")  # node attribute "w" was copied from G
    out.graph.update(G.graph)
    out.graph["perturbed"] = frac
    return out


# --------------------------------------------------------------------------------------------
# Real graphs
# --------------------------------------------------------------------------------------------
def load_real_graph(name: str, data_dir: str | Path = "data") -> nx.Graph:
    """Built-in NetworkX graphs or SNAP edge lists saved under data/snap/<name>.txt[.gz]."""
    rng = np.random.default_rng(0)
    if name == "karate":
        G = nx.karate_club_graph()
    elif name == "les_miserables":
        G = nx.les_miserables_graph()
    elif name == "florentine":
        G = nx.florentine_families_graph()
    elif name == "davis":
        G = nx.davis_southern_women_graph()
    else:
        snap_dir = Path(data_dir) / "snap"
        candidates = [snap_dir / f"{name}.txt", snap_dir / f"{name}.txt.gz", Path(name)]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            raise FileNotFoundError(
                f"Real graph '{name}' not found. Run scripts/download_snap.py or put an edge list in {snap_dir}.")
        G = nx.read_edgelist(path, comments="#", nodetype=int)
    G = _finalize(G, rng, "unit")
    G.graph["kind"] = "real"
    G.graph["name"] = name
    return G


def available_real_graphs(names: list[str], data_dir: str | Path = "data") -> list[str]:
    out = []
    for name in names:
        if name in BUILTIN_REAL:
            out.append(name)
        else:
            snap_dir = Path(data_dir) / "snap"
            if (snap_dir / f"{name}.txt").exists() or (snap_dir / f"{name}.txt.gz").exists():
                out.append(name)
    return out


# --------------------------------------------------------------------------------------------
# Array view
# --------------------------------------------------------------------------------------------
@dataclass
class GraphArrays:
    n: int
    edge_index: np.ndarray   # (2, 2m) int64, both directions
    edge_weight: np.ndarray  # (2m,) float32
    node_w: np.ndarray       # (n,) float32
    indptr: np.ndarray       # CSR
    indices: np.ndarray
    data: np.ndarray
    deg_w: np.ndarray        # weighted degree (n,)
    total_edge_w: float      # sum of undirected edge weights
    total_node_w: float


def to_arrays(G: nx.Graph) -> GraphArrays:
    n = G.number_of_nodes()
    A = nx.to_scipy_sparse_array(G, nodelist=range(n), weight="weight", format="csr").astype(np.float32)
    A.sort_indices()
    coo = A.tocoo()
    edge_index = np.vstack([coo.row, coo.col]).astype(np.int64)
    node_w = np.array([G.nodes[u].get("w", 1.0) for u in range(n)], dtype=np.float32)
    deg_w = np.asarray(A.sum(axis=1)).ravel().astype(np.float32)
    return GraphArrays(
        n=n,
        edge_index=edge_index,
        edge_weight=coo.data.astype(np.float32),
        node_w=node_w,
        indptr=A.indptr.astype(np.int64),
        indices=A.indices.astype(np.int64),
        data=A.data.astype(np.float32),
        deg_w=deg_w,
        total_edge_w=float(coo.data.sum() / 2.0),
        total_node_w=float(node_w.sum()),
    )


def bfs_order(ga: GraphArrays, start: int) -> np.ndarray:
    """BFS visiting order over the CSR graph; restarts on unvisited nodes if disconnected."""
    n = ga.n
    seen = np.zeros(n, dtype=bool)
    order = []
    starts = [start] + list(range(n))
    for s in starts:
        if seen[s]:
            continue
        seen[s] = True
        queue = [s]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            order.append(u)
            for v in ga.indices[ga.indptr[u]:ga.indptr[u + 1]]:
                if not seen[v]:
                    seen[v] = True
                    queue.append(int(v))
        if len(order) == n:
            break
    return np.asarray(order, dtype=np.int64)


def node_order(ga: GraphArrays, kind: str, rng: np.random.Generator) -> np.ndarray:
    if kind == "bfs":
        return bfs_order(ga, int(rng.integers(ga.n)))
    if kind == "random":
        return rng.permutation(ga.n).astype(np.int64)
    if kind == "degree":
        return np.argsort(-ga.deg_w, kind="stable").astype(np.int64)
    raise ValueError(f"unknown node order '{kind}'")
