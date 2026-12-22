"""Gymnasium environment: sequential k-way node-to-part assignment.

Episode: nodes are visited in a fixed order (BFS by default). At each step the agent puts the
current node into one of k parts. Parts that would exceed the capacity are masked.

Reward (see docs/PROJECT_PLAN.md, section 2.4):
    r_t       = -alpha * (new cut weight created at step t) / total edge weight
    r_last   += -beta  * imbalance(final partition)
So the episode return equals -(alpha * cut_ratio + beta * imbalance).

Observation (dict of numpy arrays). The graph size changes between episodes, so the observation
does not fit a fixed-size Gymnasium space; `observation_space` is therefore left undefined and the
dict layout is documented here instead:
    x           (n, NODE_DIM) float32  node features
    edge_index  (2, 2m)       int64
    edge_weight (2m,)         float32
    current     int                    index of the node to place
    assign      (n,)          int64    current part of each node (-1 = unassigned)
    part_feats  (k, PART_DIM) float32  per-part features
    mask        (k,)          bool     feasible parts
"""
from __future__ import annotations

from typing import Callable

import gymnasium as gym
import networkx as nx
import numpy as np
from gymnasium import spaces

from .graphs import GraphArrays, node_order, to_arrays
from .metrics import capacity

NODE_DIM = 6
PART_DIM = 5


class GraphPartitionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, k: int = 4, eps: float = 0.05, alpha: float = 1.0, beta: float = 1.0,
                 node_order: str = "bfs", local_feats: bool = True,
                 graph_sampler: Callable[[np.random.Generator], nx.Graph] | None = None):
        super().__init__()
        self.k = int(k)
        self.eps = float(eps)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.order_kind = node_order
        self.local_feats = bool(local_feats)
        self.graph_sampler = graph_sampler
        self.action_space = spaces.Discrete(self.k)
        self.G: nx.Graph | None = None
        self.ga: GraphArrays | None = None

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        G = options.get("graph")
        if G is None:
            if self.graph_sampler is None:
                raise ValueError("pass options={'graph': G} or give the env a graph_sampler")
            G = self.graph_sampler(self.np_random)
        self.G = G
        self.ga = options.get("arrays") or to_arrays(G)
        ga = self.ga
        n, k = ga.n, self.k

        if "order" in options:
            self.order = np.asarray(options["order"], dtype=np.int64)
        else:
            self.order = node_order(ga, self.order_kind, self.np_random)
        self.t = 0
        self.assign = -np.ones(n, dtype=np.int64)
        self.loads = np.zeros(k, dtype=np.float64)
        self.nbr_part = np.zeros((n, k), dtype=np.float32)   # weight of neighbours in each part
        self.nbr_assigned = np.zeros(n, dtype=np.float32)    # weight of neighbours assigned so far
        self.cap = capacity(ga, k, self.eps)
        self.cut = 0.0
        self.forced_violation = False

        self._deg_safe = np.maximum(ga.deg_w, 1e-6)
        self._deg_norm = (ga.deg_w / max(float(ga.deg_w.max()), 1e-6)).astype(np.float32)
        self._w_norm = (ga.node_w / max(float(ga.node_w.mean()), 1e-6)).astype(np.float32)
        return self._obs(), {}

    def step(self, action: int):
        ga, k = self.ga, self.k
        v = int(self.order[self.t])
        w = float(ga.node_w[v])
        mask = self._mask(v)
        a = int(action)
        penalty = 0.0
        if not (0 <= a < k) or not mask[a]:
            # Only reachable if the policy ignores the mask: pick least-loaded feasible part.
            feas = np.flatnonzero(mask)
            a = int(feas[np.argmin(self.loads[feas])])
            penalty = 1.0

        dcut = float(self.nbr_assigned[v] - self.nbr_part[v, a])
        self.assign[v] = a
        self.loads[a] += w
        lo, hi = ga.indptr[v], ga.indptr[v + 1]
        nbrs, ws = ga.indices[lo:hi], ga.data[lo:hi]
        self.nbr_part[nbrs, a] += ws
        self.nbr_assigned[nbrs] += ws
        self.cut += dcut

        reward = -self.alpha * dcut / max(ga.total_edge_w, 1e-12) - penalty
        self.t += 1
        terminated = self.t == ga.n
        info = {"invalid_action": penalty > 0}
        if terminated:
            imb = float(self.loads.max() / (ga.total_node_w / k) - 1.0)
            reward -= self.beta * imb
            info.update({
                "cut": self.cut,
                "cut_ratio": self.cut / max(ga.total_edge_w, 1e-12),
                "imbalance": imb,
                "violation": bool(self.loads.max() > self.cap + 1e-9),
                "assign": self.assign.copy(),
            })
            obs = {}
        else:
            obs = self._obs()
        return obs, float(reward), terminated, False, info

    # ------------------------------------------------------------------ helpers
    def _mask(self, v: int) -> np.ndarray:
        mask = self.loads + self.ga.node_w[v] <= self.cap + 1e-9
        if not mask.any():
            mask[int(np.argmin(self.loads))] = True
            self.forced_violation = True
        return mask

    def _obs(self) -> dict:
        ga, k = self.ga, self.k
        v = int(self.order[self.t])
        n = ga.n

        x = np.zeros((n, NODE_DIM), dtype=np.float32)
        x[:, 0] = self.assign >= 0
        x[v, 1] = 1.0
        x[:, 2] = self._deg_norm
        x[:, 3] = self._w_norm
        x[:, 4] = self.nbr_assigned / self._deg_safe
        x[ga.indices[ga.indptr[v]:ga.indptr[v + 1]], 5] = 1.0

        pf = np.zeros((k, PART_DIM), dtype=np.float32)
        pf[:, 0] = self.loads / self.cap
        pf[:, 1] = (self.cap - self.loads - ga.node_w[v]) / self.cap
        if self.local_feats:
            pf[:, 2] = self.nbr_part[v] / self._deg_safe[v]
            pf[:, 3] = (self.nbr_assigned[v] - self.nbr_part[v]) / self._deg_safe[v]
        pf[:, 4] = self.t / n

        return {
            "x": x,
            "edge_index": ga.edge_index,
            "edge_weight": ga.edge_weight,
            "current": v,
            "assign": self.assign.copy(),
            "part_feats": pf,
            "mask": self._mask(v),
        }


def make_env_from_cfg(cfg: dict, graph_sampler=None) -> GraphPartitionEnv:
    e = cfg["env"]
    return GraphPartitionEnv(
        k=cfg["k"], eps=e["eps"], alpha=e["alpha"], beta=e["beta"],
        node_order=e.get("node_order", "bfs"), local_feats=e.get("local_feats", True),
        graph_sampler=graph_sampler,
    )
