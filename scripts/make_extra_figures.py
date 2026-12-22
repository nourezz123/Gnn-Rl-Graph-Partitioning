"""Extra figures for the report and slides (run after training).

1. fig_example_lesmis.png  - Les Miserables (real graph, k=4): LDG vs Kernighan-Lin vs PPO-SAGE.
2. fig_architecture.png    - Encoder + part-equivariant policy head diagram.

    python scripts/make_extra_figures.py
"""
import _bootstrap  # noqa: F401
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from gpart.baselines import kl_partition, ldg_partition
from gpart.graphs import load_real_graph, node_order, to_arrays
from gpart.inference import solve_many
from gpart.metrics import evaluate_partition
from gpart.models import load_policy
from gpart.utils import load_config

OUT = Path("results/figures")
PAL = ["#2563eb", "#f97316", "#10b981", "#eab308"]
NAVY, INK, MUTED = "#0f2a4a", "#1f2937", "#6b7280"


def example_lesmis(cfg, variant="ppo_sage", seed=0):
    k, eps = int(cfg["k"]), float(cfg["env"]["eps"])
    G = load_real_graph("les_miserables")
    ga = to_arrays(G)
    order = node_order(ga, "bfs", np.random.default_rng(1))  # same order as evaluate.py (index 1 in the real set)
    panels = [("LDG (greedy)", ldg_partition(ga, k, eps, order)),
              ("Kernighan-Lin", kl_partition(G, k, seed=0))]
    policy, meta = load_policy(Path("runs") / variant / f"seed{seed}" / "best.pt")
    e = meta["env"]
    res = solve_many(policy, [G], k, dict(eps=e["eps"], alpha=e["alpha"], beta=e["beta"],
                                          node_order=e.get("node_order", "bfs"),
                                          local_feats=e.get("local_feats", True)),
                     seeds=[1], orders=[order])[0]
    panels.insert(1, ("PPO + GraphSAGE", res["assign"]))
    pos = nx.spring_layout(G, seed=3, k=0.35)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, (title, a) in zip(axes, panels):
        m = evaluate_partition(ga, a, k, eps)
        cut = [(u, v) for u, v in G.edges if a[u] != a[v]]
        kept = [(u, v) for u, v in G.edges if a[u] == a[v]]
        nx.draw_networkx_edges(G, pos, edgelist=kept, ax=ax, edge_color="#cbd5e1", width=0.9)
        nx.draw_networkx_edges(G, pos, edgelist=cut, ax=ax, edge_color="#ef4444", width=0.8,
                               style="dashed", alpha=0.75)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=70, edgecolors="white", linewidths=1.2,
                               node_color=[PAL[int(x) % 4] for x in a])
        ax.set_title(f"{title}\ncut ratio {m['cut_ratio']:.3f}  |  imbalance {m['imbalance']:.3f}",
                     fontsize=13, color=INK, loc="left")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "fig_example_lesmis.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def box(x, y, w, h, text, fc, tc="white", fs=11):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fc, ec="none"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs,
                fontweight="bold", linespacing=1.3)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
                                     color=MUTED, lw=1.6))

    box(0.2, 1.75, 1.9, 1.1, "Observation\nnode feats (6)\npart feats (5)", "#e2e8f0", INK, 10)
    box(2.6, 1.75, 2.9, 1.1, "GNN encoder\nSAGE / GAT\n3 layers, H = 64\n+ residual + LayerNorm", "#2563eb", fs=10)
    box(6.0, 3.05, 2.3, 0.9, "h[v_t]\ncurrent node", "#0ea5e9", fs=10)
    box(6.0, 1.85, 2.3, 0.9, "z_p: mean of h\nover part p", "#0ea5e9", fs=10)
    box(6.0, 0.65, 2.3, 0.9, "g: graph mean\n+ part feats_p", "#0ea5e9", fs=10)
    box(8.8, 1.75, 1.9, 1.1, "Shared scorer\nMLP, one score\nper part p", "#f97316", fs=10)
    box(11.1, 2.55, 1.7, 0.9, "Masked softmax\nAction: part", "#10b981", fs=10)
    box(11.1, 1.05, 1.7, 0.9, "Critic\nstate value", "#8b5cf6", fs=10)
    arrow(2.1, 2.3, 2.6, 2.3)
    arrow(5.5, 2.3, 6.0, 3.5)
    arrow(5.5, 2.3, 6.0, 2.3)
    arrow(5.5, 2.3, 6.0, 1.1)
    for y in (3.5, 2.3, 1.1):
        arrow(8.3, y, 8.8, 2.3)
    arrow(10.7, 2.5, 11.1, 3.0)
    arrow(10.7, 2.1, 11.1, 1.5)
    ax.text(6.5, 0.2, "same weights for every part  ->  works for any k", fontsize=10, color=MUTED,
            style="italic")
    fig.savefig(OUT / "fig_architecture.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cfg = load_config("configs/default.yaml")
    OUT.mkdir(parents=True, exist_ok=True)
    architecture()
    example_lesmis(cfg)
    print("saved fig_architecture.png and fig_example_lesmis.png")
