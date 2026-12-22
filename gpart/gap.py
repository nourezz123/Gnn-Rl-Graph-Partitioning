"""GNN-based non-RL baseline in the style of GAP (Nazi et al., 2019).

A GNN outputs soft part probabilities Y (n x k) and is trained without labels to minimise
    expected normalised cut  +  lambda * balance loss
Inference: argmax, then a greedy repair step moves the least-confident nodes out of overloaded parts
so the capacity constraint holds. The violation rate before repair is reported too.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import networkx as nx
import numpy as np
import torch
import torch.nn as nn

from .graphs import GraphArrays, make_graph_set, sample_graph, to_arrays
from .metrics import capacity, evaluate_partition
from .models import GraphEncoder
from .utils import count_parameters, environment_info, get_device, save_json, set_seed

N_RANDOM = 4
STATIC_DIM = 3 + N_RANDOM


def static_features(G: nx.Graph, ga: GraphArrays, rng: np.random.Generator) -> np.ndarray:
    """Degree, clustering, core number, plus random features to break symmetry between nodes."""
    n = ga.n
    deg = ga.deg_w / max(float(ga.deg_w.max()), 1e-6)
    cl = nx.clustering(G)
    clust = np.array([cl[u] for u in range(n)], dtype=np.float32)
    core = nx.core_number(G)
    core = np.array([core[u] for u in range(n)], dtype=np.float32)
    core = core / max(float(core.max()), 1.0)
    rand = rng.standard_normal((n, N_RANDOM)).astype(np.float32)
    return np.column_stack([deg, clust, core, rand]).astype(np.float32)


class GAPModel(nn.Module):
    def __init__(self, k: int, hidden: int = 64, layers: int = 3, encoder: str = "sage"):
        super().__init__()
        self.config = dict(k=k, hidden=hidden, layers=layers, encoder=encoder)
        self.encoder = GraphEncoder(STATIC_DIM, hidden, layers, encoder)
        self.head = nn.Linear(hidden, k)

    def forward(self, x, edge_index, edge_weight=None):
        return torch.softmax(self.head(self.encoder(x, edge_index, edge_weight)), dim=-1)


def gap_loss(Y, edge_index, edge_weight, deg_w, node_w, k: int, lam: float):
    gamma = (Y * deg_w.unsqueeze(1)).sum(0) + 1e-6                  # (k,) expected part volume
    src, dst = edge_index
    cut = (edge_weight.unsqueeze(1) * Y[src] * (1 - Y[dst]) / gamma).sum()
    loads = (Y * node_w.unsqueeze(1)).sum(0)
    target = node_w.sum() / k
    bal = ((loads - target) ** 2).sum() / target ** 2
    return cut + lam * bal, cut.detach(), bal.detach()


def repair(assign: np.ndarray, probs: np.ndarray, ga: GraphArrays, k: int, cap: float) -> np.ndarray:
    """Move least-confident nodes out of overloaded parts into the most-preferred part with room."""
    assign = assign.copy()
    loads = np.bincount(assign, weights=ga.node_w, minlength=k).astype(float)
    for p in np.argsort(-loads):
        if loads[p] <= cap + 1e-9:
            continue
        nodes = np.flatnonzero(assign == p)
        for v in nodes[np.argsort(probs[nodes, p])]:
            if loads[p] <= cap + 1e-9:
                break
            for q in np.argsort(-probs[v]):
                if q != p and loads[q] + ga.node_w[v] <= cap + 1e-9:
                    assign[v] = q
                    loads[p] -= ga.node_w[v]
                    loads[q] += ga.node_w[v]
                    break
    return assign


@torch.no_grad()
def gap_partition(model: GAPModel, G: nx.Graph, k: int, eps: float, seed: int = 0,
                  device="cpu") -> tuple[np.ndarray, dict]:
    model.eval()
    ga = to_arrays(G)
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(static_features(G, ga, rng)).to(device)
    ei = torch.from_numpy(ga.edge_index).to(device)
    ew = torch.from_numpy(ga.edge_weight).to(device)
    probs = model(x, ei, ew).cpu().numpy()
    raw = probs.argmax(1).astype(np.int64)
    raw_metrics = evaluate_partition(ga, raw, k, eps)
    fixed = repair(raw, probs, ga, k, capacity(ga, k, eps))
    return fixed, {"violation_before_repair": raw_metrics["violation"],
                   "cut_ratio_before_repair": raw_metrics["cut_ratio"]}


def train_gap(cfg: dict, run_dir: str | Path, seed: int, log=print) -> dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg, run_dir / "config.json")
    set_seed(seed)
    device = get_device(cfg.get("device", "auto"))
    k, eps = int(cfg["k"]), float(cfg["env"]["eps"])
    g = cfg["gap"]
    m = cfg["model"]
    model = GAPModel(k, m["hidden"], m["layers"], g.get("encoder", "sage")).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(g["lr"]))
    rng = np.random.default_rng(seed)
    val_graphs = make_graph_set(cfg["train_graphs"], cfg["val"]["count"], cfg["val"]["seed"], k)
    fields = ["epoch", "loss", "cut_loss", "balance_loss", "val_cut_ratio", "val_imbalance",
              "val_objective", "elapsed_s"]
    with open(run_dir / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()
    best = float("inf")
    t0 = time.perf_counter()
    alpha, beta = cfg["env"]["alpha"], cfg["env"]["beta"]
    log(f"[gap] params={count_parameters(model)} epochs={g['epochs']} device={device}")
    for epoch in range(1, int(g["epochs"]) + 1):
        model.train()
        losses, cuts, bals = [], [], []
        # One optimizer step per graph. (Accumulating a whole epoch into a single step left the
        # model stuck near uniform outputs: cut loss ~ k-1, i.e. random partitions.)
        for _ in range(int(g["graphs_per_epoch"])):
            opt.zero_grad()
            G = sample_graph(cfg["train_graphs"], rng, k)
            ga = to_arrays(G)
            x = torch.from_numpy(static_features(G, ga, rng)).to(device)
            Y = model(x, torch.from_numpy(ga.edge_index).to(device),
                      torch.from_numpy(ga.edge_weight).to(device))
            loss, c, b = gap_loss(Y, torch.from_numpy(ga.edge_index).to(device),
                                  torch.from_numpy(ga.edge_weight).to(device),
                                  torch.from_numpy(ga.deg_w).to(device),
                                  torch.from_numpy(ga.node_w).to(device), k, float(g["balance_weight"]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item()); cuts.append(c.item()); bals.append(b.item())
        row = {"epoch": epoch, "loss": np.mean(losses), "cut_loss": np.mean(cuts),
               "balance_loss": np.mean(bals), "elapsed_s": round(time.perf_counter() - t0, 2)}
        if epoch % int(g["val_every"]) == 0 or epoch == int(g["epochs"]):
            res = []
            for i, Gv in enumerate(val_graphs):
                a, _ = gap_partition(model, Gv, k, eps, seed=i, device=device)
                res.append(evaluate_partition(to_arrays(Gv), a, k, eps))
            vc = float(np.mean([r["cut_ratio"] for r in res]))
            vi = float(np.mean([r["imbalance"] for r in res]))
            obj = alpha * vc + beta * vi
            row.update({"val_cut_ratio": vc, "val_imbalance": vi, "val_objective": obj})
            if obj < best:
                best = obj
                torch.save({"model": model.state_dict(), "model_config": model.config,
                            "epoch": epoch, "k": k, "env": cfg["env"]}, run_dir / "best.pt")
            log(f"[gap] epoch {epoch} loss {row['loss']:.4f} val_cut {vc:.4f} val_imb {vi:.4f} best {best:.4f}")
        with open(run_dir / "train_log.csv", "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writerow({k_: row.get(k_, "") for k_ in fields})
    summary = {"best_val_objective": best, "train_time_s": time.perf_counter() - t0,
               "n_params": count_parameters(model), "environment": environment_info()}
    save_json(summary, run_dir / "train_summary.json")
    return summary


def load_gap(path, device="cpu") -> GAPModel:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GAPModel(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model
