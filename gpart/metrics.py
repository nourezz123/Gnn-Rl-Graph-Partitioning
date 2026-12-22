"""Partition quality metrics. Every objective is reported separately."""
from __future__ import annotations

import math

import numpy as np

from .graphs import GraphArrays


def capacity(ga: GraphArrays, k: int, eps: float) -> float:
    """Maximum allowed part load.

    Unit node weights: max((1+eps)*W/k, ceil(W/k)), so a balanced solution always exists.
    General weights:   (1+eps)*W/k + max node weight (slack for indivisible nodes).
    """
    W = ga.total_node_w
    if np.all(ga.node_w == 1.0):
        return max((1.0 + eps) * W / k, float(math.ceil(W / k)))
    return (1.0 + eps) * W / k + float(ga.node_w.max())


def part_loads(ga: GraphArrays, assign: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(assign, weights=ga.node_w, minlength=k)[:k]


def edge_cut(ga: GraphArrays, assign: np.ndarray) -> float:
    src, dst = ga.edge_index
    return float(ga.edge_weight[assign[src] != assign[dst]].sum() / 2.0)


def imbalance(ga: GraphArrays, assign: np.ndarray, k: int) -> float:
    loads = part_loads(ga, assign, k)
    return float(loads.max() / (ga.total_node_w / k) - 1.0)


def evaluate_partition(ga: GraphArrays, assign: np.ndarray, k: int, eps: float) -> dict:
    assign = np.asarray(assign, dtype=np.int64)
    if assign.shape[0] != ga.n or assign.min() < 0 or assign.max() >= k:
        raise ValueError("assignment must give every node a part in [0, k)")
    loads = part_loads(ga, assign, k)
    cap = capacity(ga, k, eps)
    cut = edge_cut(ga, assign)
    return {
        "cut": cut,
        "cut_ratio": cut / max(ga.total_edge_w, 1e-12),
        "imbalance": float(loads.max() / (ga.total_node_w / k) - 1.0),
        "max_load": float(loads.max()),
        "capacity": cap,
        "violation": bool(loads.max() > cap + 1e-9),
        "parts_used": int((loads > 0).sum()),
    }
