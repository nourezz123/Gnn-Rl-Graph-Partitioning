"""Sanity tests. Run with:  python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpart.baselines import kl_partition, ldg_partition, random_partition, spectral_partition  # noqa: E402
from gpart.env import NODE_DIM, PART_DIM, GraphPartitionEnv  # noqa: E402
from gpart.gap import GAPModel, gap_partition  # noqa: E402
from gpart.graphs import make_graph, node_order, perturb_graph, to_arrays  # noqa: E402
from gpart.inference import solve_many  # noqa: E402
from gpart.metrics import capacity, edge_cut, evaluate_partition  # noqa: E402
from gpart.models import PartitionPolicy, graph_tensors, obs_to_data  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402

K = 4


@pytest.fixture(params=["er", "ba", "sbm", "rgg", "ws"])
def graph(request):
    return make_graph(request.param, 50, np.random.default_rng(0), k=K)


def test_graph_is_connected_and_labelled(graph):
    import networkx as nx
    assert nx.is_connected(graph)
    assert sorted(graph.nodes) == list(range(graph.number_of_nodes()))


def test_env_return_matches_metrics(graph):
    env = GraphPartitionEnv(k=K, eps=0.05, alpha=1.0, beta=2.0)
    obs, _ = env.reset(seed=1, options={"graph": graph})
    rng = np.random.default_rng(0)
    total, steps = 0.0, 0
    while True:
        assert obs["x"].shape == (graph.number_of_nodes(), NODE_DIM)
        assert obs["part_feats"].shape == (K, PART_DIM)
        a = int(rng.choice(np.flatnonzero(obs["mask"])))
        obs, r, term, _, info = env.step(a)
        total += r
        steps += 1
        if term:
            break
    assert steps == graph.number_of_nodes()
    ga = to_arrays(graph)
    m = evaluate_partition(ga, info["assign"], K, 0.05)
    assert abs(info["cut"] - edge_cut(ga, info["assign"])) < 1e-4
    assert not m["violation"]
    assert abs(total - (-(m["cut_ratio"] + 2.0 * m["imbalance"]))) < 1e-4


def test_capacity_always_feasible():
    for n in range(20, 60):
        G = make_graph("er", n, np.random.default_rng(n), k=K)
        ga = to_arrays(G)
        assert capacity(ga, K, 0.0) * K >= ga.total_node_w


def test_baselines_valid(graph):
    ga = to_arrays(graph)
    order = node_order(ga, "bfs", np.random.default_rng(0))
    for a in [random_partition(ga, K, 0.05, order, np.random.default_rng(0)),
              ldg_partition(ga, K, 0.05, order), spectral_partition(graph, K), kl_partition(graph, K, 0)]:
        m = evaluate_partition(ga, a, K, 0.05)
        assert not m["violation"], m


def test_policy_batching_and_masking(graph):
    env = GraphPartitionEnv(k=K)
    datas = []
    for s in range(3):
        obs, _ = env.reset(seed=s, options={"graph": graph})
        for _ in range(s * 5):  # different progress per sample
            obs, *_ = env.step(int(np.flatnonzero(obs["mask"])[0]))
        datas.append(obs_to_data(obs, *graph_tensors(obs)))
    batch = Batch.from_data_list(datas)
    n = graph.number_of_nodes()
    # current_index must be offset by the node count of earlier graphs
    for i, d in enumerate(datas):
        assert int(batch.current_index[i]) == int(d.current_index[0]) + i * n
    for enc in ["sage", "gat", "mlp"]:
        pol = PartitionPolicy(NODE_DIM, PART_DIM, hidden=32, layers=2, encoder=enc)
        logits, value = pol(batch)
        assert logits.shape == (3, K) and value.shape == (3,)
        assert torch.all(logits[~batch.mask.view(3, K)] < -1e8)


def test_solve_many_and_gap():
    graphs = [make_graph("ba", 30 + 5 * i, np.random.default_rng(i), k=K) for i in range(3)]
    pol = PartitionPolicy(NODE_DIM, PART_DIM, hidden=16, layers=2, encoder="sage")
    res = solve_many(pol, graphs, K, dict(eps=0.05), seeds=[0, 1, 2])
    for G, r in zip(graphs, res):
        assert len(r["assign"]) == G.number_of_nodes() and not r["violation"]
    gap = GAPModel(K, hidden=16, layers=2)
    for G in graphs:
        a, _ = gap_partition(gap, G, K, 0.05)
        assert not evaluate_partition(to_arrays(G), a, K, 0.05)["violation"]


def test_perturb_keeps_size_close():
    G = make_graph("er", 80, np.random.default_rng(0), k=K)
    H = perturb_graph(G, 0.2, np.random.default_rng(1))
    assert abs(H.number_of_edges() - G.number_of_edges()) <= 0.05 * G.number_of_edges() + 2
