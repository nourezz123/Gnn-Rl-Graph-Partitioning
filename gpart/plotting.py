"""Figures for the report and slides. Every figure is saved as PNG (300 dpi) and PDF."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .utils import load_json  # noqa: E402

# Fixed categorical order (colour follows the entity, never its rank).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#9a9a9a"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

SET_ORDER = ["test_iid", "test_large", "test_xl", "test_shift", "test_noisy", "real"]
SET_LABEL = {"test_iid": "IID (40–80)", "test_large": "Large (200–300)", "test_xl": "XL (800–1000)",
             "test_shift": "Unseen families", "test_noisy": "Noisy topology", "real": "Real graphs"}
FAMILY_COLOR = {"baseline": NEUTRAL, "gap": PALETTE[1], "ppo": PALETTE[0]}


def _style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
        "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
        "lines.linewidth": 2.0,
    })


def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {out_dir / name}.png")


def _family(variant: str, group: str) -> str:
    if group == "baseline":
        return "baseline"
    return "gap" if variant.startswith("gap") else "ppo"


def _variant_colors(variants: list[str]) -> dict:
    """Stable colour per learned variant, by sorted name (so filters never repaint)."""
    return {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(sorted(variants))}


# --------------------------------------------------------------------------------------------
def plot_training_curves(runs_root="runs", out_dir="results/figures"):
    _style()
    runs_root, out_dir = Path(runs_root), Path(out_dir)
    curves: dict[str, list[pd.DataFrame]] = {}
    for meta_path in sorted(runs_root.glob("*/seed*/meta.json")):
        meta = load_json(meta_path)
        log = meta_path.parent / "train_log.csv"
        if meta["group"] == "sweep" or meta["method"] != "ppo" or not log.exists():
            continue
        df = pd.read_csv(log).dropna(subset=["val_cut_ratio"])
        if len(df):
            curves.setdefault(meta["variant"], []).append(df)
    if not curves:
        print("[plot] no PPO training logs found")
        return
    colors = _variant_colors(list(curves))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for variant, dfs in sorted(curves.items()):
        steps = dfs[0]["env_steps"].to_numpy()
        n = min(len(d) for d in dfs)
        for ax, col in zip(axes, ["val_cut_ratio", "train_return"]):
            mat = np.stack([d[col].to_numpy()[:n] for d in dfs]).astype(float)
            mean, std = np.nanmean(mat, 0), np.nanstd(mat, 0)
            ax.plot(steps[:n], mean, color=colors[variant], label=f"{variant} (n={len(dfs)})")
            ax.fill_between(steps[:n], mean - std, mean + std, color=colors[variant], alpha=0.15, lw=0)
    axes[0].set_title("Validation edge-cut ratio (greedy decoding)", loc="left", color=TEXT)
    axes[0].set_ylabel("cut ratio ↓")
    axes[1].set_title("Training return (last 50 episodes)", loc="left", color=TEXT)
    axes[1].set_ylabel("return ↑")
    for ax in axes:
        ax.set_xlabel("environment steps")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
    axes[1].legend(loc="lower right", fontsize=8)
    _save(fig, out_dir, "fig_training_curves")


def plot_results(summary_csv="results/summary.csv", out_dir="results/figures", metric="cut_ratio"):
    _style()
    s = pd.read_csv(summary_csv)
    s = s[s["group"] != "sweep"]
    sets = [t for t in SET_ORDER if t in set(s["test_set"])]
    if not sets:
        return
    ncol = min(3, len(sets))
    nrow = int(np.ceil(len(sets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 0.32 * s["variant"].nunique() * nrow + 1.2 * nrow),
                             squeeze=False)
    for ax, ts in zip(axes.ravel(), sets):
        d = s[s["test_set"] == ts].sort_values(f"{metric}_mean", ascending=False)
        colors = [FAMILY_COLOR[_family(v, g)] for v, g in zip(d["variant"], d["group"])]
        y = np.arange(len(d))
        ax.barh(y, d[f"{metric}_mean"], xerr=d[f"{metric}_std"], color=colors, height=0.7,
                edgecolor="white", linewidth=2, error_kw={"ecolor": TEXT_2, "elinewidth": 1, "capsize": 2})
        ax.set_yticks(y, d["variant"], fontsize=8)
        ax.set_title(SET_LABEL.get(ts, ts), loc="left", color=TEXT)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(f"{metric.replace('_', ' ')} ↓ (mean ± std over seeds)", fontsize=8)
    for ax in axes.ravel()[len(sets):]:
        ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLOR.values()]
    fig.legend(handles, ["classical / heuristic", "GNN, no RL (GAP)", "RL (PPO)"], loc="upper center",
               ncol=3, bbox_to_anchor=(0.5, 1.02))
    _save(fig, out_dir, f"fig_results_{metric}")


def plot_generalisation(summary_csv="results/summary.csv", out_dir="results/figures"):
    _style()
    s = pd.read_csv(summary_csv)
    s = s[s["group"] != "sweep"]
    sets = [t for t in SET_ORDER if t in set(s["test_set"])]
    variants = sorted(s["variant"].unique())
    colors = _variant_colors(sorted(set(s.loc[s["group"] != "baseline", "variant"])))
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(sets))
    base_markers = iter(["s", "^", "D", "v", "P", "X"])
    for v in variants:
        d = s[s["variant"] == v].set_index("test_set").reindex(sets)
        g = s.loc[s["variant"] == v, "group"].iloc[0]
        if g == "baseline":  # grey, dashed, told apart by marker shape
            style = dict(color=NEUTRAL, ls="--", alpha=0.8, marker=next(base_markers, "s"))
        else:
            style = dict(color=colors[v], marker="o")
        ax.errorbar(x, d["cut_ratio_mean"], yerr=d["cut_ratio_std"], ms=5, capsize=2,
                    label=v, **style)
    ax.set_xticks(x, [SET_LABEL.get(t, t) for t in sets], rotation=15)
    ax.set_ylabel("edge-cut ratio ↓")
    ax.set_title("Generalisation beyond the training distribution", loc="left", color=TEXT)
    ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    _save(fig, out_dir, "fig_generalisation")


def plot_beta_sweep(summary_csv="results/summary.csv", out_dir="results/figures", test_set="test_iid"):
    _style()
    s = pd.read_csv(summary_csv)
    sw = s[(s["group"] == "sweep") & (s["test_set"] == test_set)].copy()
    if sw.empty:
        print("[plot] no beta-sweep results")
        return
    sw["beta"] = sw["variant"].str.replace("sweep_beta", "", regex=False).astype(float)
    sw = sw.sort_values("beta")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(sw["imbalance_mean"], sw["cut_ratio_mean"], xerr=sw["imbalance_std"],
                yerr=sw["cut_ratio_std"], color=PALETTE[0], marker="o", ms=7, capsize=2,
                label="PPO-SAGE, varying β (ε = sweep value)")
    base = s[(s["group"] == "baseline") & (s["test_set"] == test_set)]
    allx = pd.concat([sw["imbalance_mean"], base["imbalance_mean"]])
    ally = pd.concat([sw["cut_ratio_mean"], base["cut_ratio_mean"]])
    xr, yr = max(np.ptp(allx), 1e-9), max(np.ptp(ally), 1e-9)
    placed = []
    for _, r in sw.iterrows():
        px, py = r["imbalance_mean"] / xr, r["cut_ratio_mean"] / yr
        crowded = any(np.hypot(px - qx, py - qy) < 0.06 for qx, qy in placed)
        placed.append((px, py))
        ax.annotate(f"β={r['beta']:g}", (r["imbalance_mean"], r["cut_ratio_mean"]),
                    xytext=(-6, -14) if crowded else (6, 4), ha="right" if crowded else "left",
                    textcoords="offset points", fontsize=8, color=TEXT_2)
    ax.scatter(base["imbalance_mean"], base["cut_ratio_mean"], color=NEUTRAL, marker="s", s=40,
               label="baselines (ε = default)", zorder=3)
    for _, r in base.iterrows():
        ax.annotate(r["variant"], (r["imbalance_mean"], r["cut_ratio_mean"]), xytext=(6, -10),
                    textcoords="offset points", fontsize=7, color=TEXT_2)
    ax.set_xlabel("imbalance ↓")
    ax.set_ylabel("edge-cut ratio ↓")
    ax.set_title("Cut vs. balance trade-off (reward-weight sensitivity)", loc="left", color=TEXT)
    ax.legend(fontsize=8)
    _save(fig, out_dir, "fig_beta_sweep")


def plot_runtime(raw_csv="results/results_raw.csv", out_dir="results/figures"):
    _style()
    df = pd.read_csv(raw_csv)
    df = df[df["group"] != "sweep"]
    g = df.groupby(["variant", "group", "n"], as_index=False)["runtime_s"].mean()
    variants = sorted(g["variant"].unique())
    colors = _variant_colors(sorted(set(g.loc[g["group"] != "baseline", "variant"])))
    fig, ax = plt.subplots(figsize=(7, 4))
    base_markers = iter(["s", "^", "D", "v", "P", "X"])
    for v in variants:
        d = g[g["variant"] == v].sort_values("n")
        grp = d["group"].iloc[0]
        c = NEUTRAL if grp == "baseline" else colors[v]
        ax.scatter(d["n"], d["runtime_s"], s=14, color=c, alpha=0.7, label=v,
                   marker=next(base_markers, "s") if grp == "baseline" else "o")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of nodes")
    ax.set_ylabel("runtime per graph [s]")
    ax.set_title("Computational cost (CPU)", loc="left", color=TEXT)
    ax.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _save(fig, out_dir, "fig_runtime")


def plot_example_partition(cfg: dict, runs_root="runs", out_dir="results/figures",
                           variant="ppo_sage", seed=0):
    """Draw one test graph partitioned by LDG and by the learned policy (if trained)."""
    from .baselines import ldg_partition
    from .graphs import make_graph_set, node_order, to_arrays
    from .inference import solve_many
    from .metrics import evaluate_partition
    from .models import load_policy

    _style()
    k, eps = int(cfg["k"]), float(cfg["env"]["eps"])
    ts = cfg["test_sets"]["test_iid"]
    G = make_graph_set(cfg["train_graphs"], 1, ts["seed"], k)[0]
    ga = to_arrays(G)
    order = node_order(ga, cfg["env"].get("node_order", "bfs"), np.random.default_rng(0))
    panels = [("LDG (greedy)", ldg_partition(ga, k, eps, order))]
    ckpt = Path(runs_root) / variant / f"seed{seed}" / "best.pt"
    if ckpt.exists():
        policy, meta = load_policy(ckpt)
        e = meta["env"]
        res = solve_many(policy, [G], k, dict(eps=e["eps"], alpha=e["alpha"], beta=e["beta"],
                                              node_order=e.get("node_order", "bfs"),
                                              local_feats=e.get("local_feats", True)),
                         seeds=[0], orders=[order])[0]
        panels.append((f"{variant} (PPO)", res["assign"]))
    pos = nx.spring_layout(G, seed=1)
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.6), squeeze=False)
    for ax, (title, assign) in zip(axes.ravel(), panels):
        m = evaluate_partition(ga, assign, k, eps)
        cut_edges = [(u, v) for u, v in G.edges if assign[u] != assign[v]]
        kept = [(u, v) for u, v in G.edges if assign[u] == assign[v]]
        nx.draw_networkx_edges(G, pos, edgelist=kept, ax=ax, edge_color="#c8c8c8", width=0.8)
        nx.draw_networkx_edges(G, pos, edgelist=cut_edges, ax=ax, edge_color=PALETTE[7], width=0.8,
                               style="dashed", alpha=0.7)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=60, edgecolors="white", linewidths=1.2,
                               node_color=[PALETTE[int(a) % len(PALETTE)] for a in assign])
        ax.set_title(f"{title}\ncut ratio {m['cut_ratio']:.3f} · imbalance {m['imbalance']:.3f}",
                     loc="left", fontsize=9, color=TEXT)
        ax.axis("off")
    fig.suptitle(f"Example: {G.graph.get('kind', '').upper()} graph, n={G.number_of_nodes()}, k={k} "
                 f"(dashed red = cut edges)", fontsize=9, color=TEXT_2)
    _save(fig, out_dir, "fig_example_partition")


def plot_all(cfg: dict, runs_root="runs", results_dir="results"):
    results_dir = Path(results_dir)
    fig_dir = results_dir / "figures"
    plot_training_curves(runs_root, fig_dir)
    if (results_dir / "summary.csv").exists():
        plot_results(results_dir / "summary.csv", fig_dir, "cut_ratio")
        plot_results(results_dir / "summary.csv", fig_dir, "imbalance")
        plot_generalisation(results_dir / "summary.csv", fig_dir)
        plot_beta_sweep(results_dir / "summary.csv", fig_dir)
    if (results_dir / "results_raw.csv").exists():
        plot_runtime(results_dir / "results_raw.csv", fig_dir)
    plot_example_partition(cfg, runs_root, fig_dir)
