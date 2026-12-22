"""GNN encoders and the partition policy (actor-critic).

The policy scores each part p with a shared MLP over
    [h_current, z_p, g, part_feats_p]
where h = node embeddings, z_p = mean embedding of nodes already in part p, g = graph mean.
Relabelling the parts permutes the logits in the same way, so the network works for any k.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATConv, GCNConv, GINConv, SAGEConv, global_mean_pool
from torch_geometric.utils import scatter

ENCODERS = ("sage", "gat", "gcn", "gin", "mlp")


def mlp(in_dim: int, hidden: int, out_dim: int, layers: int = 2) -> nn.Sequential:
    mods: list[nn.Module] = []
    d = in_dim
    for _ in range(layers - 1):
        mods += [nn.Linear(d, hidden), nn.ReLU()]
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


class GraphEncoder(nn.Module):
    """Input projection + L x (message passing, residual, LayerNorm).

    kind="mlp" replaces message passing with a per-node Linear layer: the "RL without a GNN" baseline.
    """

    def __init__(self, in_dim: int, hidden: int = 64, layers: int = 3, kind: str = "sage",
                 heads: int = 4):
        super().__init__()
        if kind not in ENCODERS:
            raise ValueError(f"encoder must be one of {ENCODERS}")
        self.kind = kind
        self.inp = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(layers):
            if kind == "sage":
                conv = SAGEConv(hidden, hidden)
            elif kind == "gat":
                conv = GATConv(hidden, hidden // heads, heads=heads)
            elif kind == "gcn":
                conv = GCNConv(hidden, hidden)
            elif kind == "gin":
                conv = GINConv(mlp(hidden, hidden, hidden))
            else:
                conv = nn.Linear(hidden, hidden)
            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(hidden))

    def forward(self, x, edge_index, edge_weight=None):
        h = F.relu(self.inp(x))
        for conv, norm in zip(self.convs, self.norms):
            if self.kind == "mlp":
                m = conv(h)
            elif self.kind == "gcn":
                m = conv(h, edge_index, edge_weight)
            else:
                m = conv(h, edge_index)
            h = norm(h + F.relu(m))
        return h


class PartitionPolicy(nn.Module):
    def __init__(self, node_dim: int, part_dim: int, hidden: int = 64, layers: int = 3,
                 encoder: str = "sage"):
        super().__init__()
        self.config = dict(node_dim=node_dim, part_dim=part_dim, hidden=hidden, layers=layers,
                           encoder=encoder)
        self.encoder = GraphEncoder(node_dim, hidden, layers, encoder)
        in_dim = 3 * hidden + part_dim
        self.actor = mlp(in_dim, hidden, 1, layers=3)
        self.critic_phi = mlp(in_dim, hidden, hidden, layers=2)
        self.critic_out = mlp(hidden, hidden, 1, layers=2)

    def forward(self, batch: Batch):
        h = self.encoder(batch.x, batch.edge_index, getattr(batch, "edge_weight", None))
        B = batch.num_graphs
        k = batch.mask.numel() // B
        H = h.size(-1)

        g = global_mean_pool(h, batch.batch)                  # (B, H)
        hv = h[batch.current_index]                            # (B, H)
        assigned = batch.assign >= 0
        group = batch.batch[assigned] * k + batch.assign[assigned]
        z = scatter(h[assigned], group, dim=0, dim_size=B * k, reduce="mean").view(B, k, H)
        pf = batch.part_feats.view(B, k, -1)

        inp = torch.cat([hv.unsqueeze(1).expand(-1, k, -1), z,
                         g.unsqueeze(1).expand(-1, k, -1), pf], dim=-1)
        logits = self.actor(inp).squeeze(-1)
        mask = batch.mask.view(B, k)
        logits = logits.masked_fill(~mask, -1e9)
        value = self.critic_out(self.critic_phi(inp).mean(dim=1)).squeeze(-1)
        return logits, value


# --------------------------------------------------------------------------------------------
# Observation -> PyG
# --------------------------------------------------------------------------------------------
def graph_tensors(obs: dict):
    """Edge tensors are fixed during an episode: build them once and reuse."""
    return (torch.from_numpy(np.ascontiguousarray(obs["edge_index"])),
            torch.from_numpy(np.ascontiguousarray(obs["edge_weight"])))


def obs_to_data(obs: dict, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> Data:
    # "current_index" contains "index", so PyG offsets it by the node count when batching.
    return Data(
        x=torch.from_numpy(obs["x"]),
        edge_index=edge_index,
        edge_weight=edge_weight,
        current_index=torch.tensor([obs["current"]], dtype=torch.long),
        assign=torch.from_numpy(obs["assign"]),
        part_feats=torch.from_numpy(obs["part_feats"]),
        mask=torch.from_numpy(obs["mask"]),
        num_nodes=obs["x"].shape[0],
    )


def save_policy(policy: PartitionPolicy, path, extra: dict | None = None) -> None:
    torch.save({"model": policy.state_dict(), "model_config": policy.config, **(extra or {})}, path)


def load_policy(path, device="cpu") -> tuple[PartitionPolicy, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    policy = PartitionPolicy(**ckpt["model_config"]).to(device)
    policy.load_state_dict(ckpt["model"])
    policy.eval()
    return policy, ckpt
