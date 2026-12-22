"""Run a trained policy on graphs. Several graphs are batched in lockstep for speed."""
from __future__ import annotations

import time

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Batch

from .env import GraphPartitionEnv
from .graphs import to_arrays
from .models import PartitionPolicy, graph_tensors, obs_to_data


@torch.no_grad()
def solve_many(policy: PartitionPolicy, graphs: list[nx.Graph], k: int, env_kwargs: dict,
               seeds: list[int] | None = None, greedy: bool = True, device="cpu",
               orders: list[np.ndarray] | None = None) -> list[dict]:
    """Partition each graph. Returns one dict per graph: assign, cut_ratio, imbalance, violation.

    `seeds[i]` fixes the BFS start node for graph i (so other methods can use the same node order).
    `greedy=False` samples actions instead of taking the arg-max.
    """
    policy.eval()
    seeds = seeds if seeds is not None else list(range(len(graphs)))
    envs, datas, tensors, results = [], [], [], [None] * len(graphs)
    gen = torch.Generator().manual_seed(int(seeds[0]) if seeds else 0)
    for i, G in enumerate(graphs):
        env = GraphPartitionEnv(k=k, **env_kwargs)
        opts = {"graph": G, "arrays": to_arrays(G)}
        if orders is not None:
            opts["order"] = orders[i]
        obs, _ = env.reset(seed=int(seeds[i]), options=opts)
        envs.append(env)
        tensors.append(graph_tensors(obs))
        datas.append(obs_to_data(obs, *tensors[-1]))
    active = list(range(len(graphs)))
    while active:
        batch = Batch.from_data_list([datas[i] for i in active]).to(device)
        logits, _ = policy(batch)
        if greedy:
            actions = logits.argmax(-1).cpu().numpy()
        else:
            probs = torch.softmax(logits, -1).cpu()
            actions = torch.multinomial(probs, 1, generator=gen).squeeze(-1).numpy()
        still = []
        for j, i in enumerate(active):
            obs, _, term, _, info = envs[i].step(int(actions[j]))
            if term:
                results[i] = info
            else:
                datas[i] = obs_to_data(obs, *tensors[i])
                still.append(i)
        active = still
    return results


def solve_timed(policy, graphs, k, env_kwargs, seeds, greedy=True, n_samples=1, device="cpu",
                orders=None):
    """Solve graphs one at a time (honest per-graph runtime). With n_samples > 1, keep the best
    of n sampled solutions according to the training objective."""
    out = []
    alpha, beta = env_kwargs.get("alpha", 1.0), env_kwargs.get("beta", 1.0)
    for i, G in enumerate(graphs):
        t0 = time.perf_counter()
        order_i = [orders[i]] if orders is not None else None
        if n_samples <= 1:
            best = solve_many(policy, [G], k, env_kwargs, [seeds[i]], greedy, device, order_i)[0]
        else:
            cands = solve_many(policy, [G] * n_samples, k, env_kwargs, [seeds[i]] * n_samples,
                               greedy=False, device=device,
                               orders=order_i * n_samples if order_i else None)
            best = min(cands, key=lambda r: alpha * r["cut_ratio"] + beta * r["imbalance"])
        best = dict(best)
        best["runtime"] = time.perf_counter() - t0
        out.append(best)
    return out
