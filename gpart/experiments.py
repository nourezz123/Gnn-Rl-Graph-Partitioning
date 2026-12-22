"""Experiment orchestration: run definitions, test sets, evaluation and summary tables."""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import SEEDED, metis_available, run_baseline
from .graphs import (available_real_graphs, load_real_graph, make_graph_set, node_order,
                     perturb_graph, to_arrays)
from .metrics import evaluate_partition
from .utils import deep_update, load_json, save_json


# --------------------------------------------------------------------------------------------
# Run definitions
# --------------------------------------------------------------------------------------------
def planned_runs(cfg: dict, groups=("main", "ablation", "gap", "sweep")) -> list[dict]:
    """Every training run in the experiment grid: {variant, method, group, seed, overrides}."""
    ex = cfg["experiments"]
    seeds = ex["seeds"]
    runs = []
    if "main" in groups:
        for v in ex["main"]:
            for s in seeds:
                runs.append({"variant": v["name"], "method": "ppo", "group": "main", "seed": s,
                             "overrides": {k: v[k] for k in v if k != "name"}})
    if "ablation" in groups:
        for v in ex.get("ablations", []):
            for s in seeds:
                runs.append({"variant": v["name"], "method": "ppo", "group": "ablation", "seed": s,
                             "overrides": {k: v[k] for k in v if k != "name"}})
    if "gap" in groups and ex.get("gap"):
        g = ex["gap"]
        for s in g.get("seeds", seeds):
            runs.append({"variant": g["name"], "method": "gap", "group": "main", "seed": s,
                         "overrides": {k: g[k] for k in g if k not in ("name", "seeds")}})
    if "sweep" in groups and ex.get("beta_sweep"):
        b = ex["beta_sweep"]
        for beta in b["betas"]:
            for s in b.get("seeds", seeds):
                ov = deep_update(b.get("base", {}), {"env": {"beta": beta, "eps": b["eps"]}})
                runs.append({"variant": f"sweep_beta{beta:g}", "method": "ppo", "group": "sweep",
                             "seed": s, "overrides": ov, "beta": beta})
    return runs


def run_dir_for(runs_root: str | Path, run: dict) -> Path:
    return Path(runs_root) / run["variant"] / f"seed{run['seed']}"


def execute_run(cfg: dict, run: dict, runs_root: str | Path, skip_existing: bool = True,
                log=print) -> Path:
    from .gap import train_gap
    from .ppo import PPOTrainer

    rd = run_dir_for(runs_root, run)
    if skip_existing and (rd / "best.pt").exists() and (rd / "train_summary.json").exists():
        log(f"[skip] {rd} already trained")
        return rd
    run_cfg = deep_update(cfg, run["overrides"])
    rd.mkdir(parents=True, exist_ok=True)
    save_json({k: v for k, v in run.items()}, rd / "meta.json")
    log(f"=== training {run['variant']} seed {run['seed']} ({run['method']}) -> {rd}")
    if run["method"] == "ppo":
        PPOTrainer(run_cfg, rd, run["seed"], log=log).train()
    else:
        train_gap(run_cfg, rd, run["seed"], log=log)
    return rd


# --------------------------------------------------------------------------------------------
# Test sets
# --------------------------------------------------------------------------------------------
def build_test_sets(cfg: dict, only: list[str] | None = None, data_dir="data") -> dict:
    k = int(cfg["k"])
    sets: dict[str, list[tuple[str, object]]] = {}
    spec = cfg["test_sets"]
    for name, s in spec.items():
        if only and name not in only:
            continue
        if s["type"] == "synthetic":
            dist = deep_update(cfg["train_graphs"], s.get("dist", {}))
            graphs = make_graph_set(dist, s["count"], s["seed"], k)
            sets[name] = [(f"{name}_{i:03d}_{G.graph.get('kind', '')}", G) for i, G in enumerate(graphs)]
        elif s["type"] == "perturbed":
            base = spec[s["base"]]
            dist = deep_update(cfg["train_graphs"], base.get("dist", {}))
            graphs = make_graph_set(dist, base["count"], base["seed"], k)
            rng = np.random.default_rng(s["seed"])
            sets[name] = [(f"{name}_{i:03d}", perturb_graph(G, s["frac"], rng)) for i, G in enumerate(graphs)]
        elif s["type"] == "real":
            names = available_real_graphs(s["names"], data_dir)
            missing = sorted(set(s["names"]) - set(names))
            if missing:
                print(f"[test sets] real graphs not found (skipped): {missing}. "
                      f"Run scripts/download_snap.py to add them.")
            sets[name] = [(n_, load_real_graph(n_, data_dir)) for n_ in names]
        else:
            raise ValueError(f"unknown test-set type {s['type']}")
    return sets


# --------------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------------
def _row(method, variant, group, seed, set_name, gname, G, metrics, runtime, extra=None):
    r = {"method": method, "variant": variant, "group": group, "seed": seed, "test_set": set_name,
         "graph": gname, "n": G.number_of_nodes(), "m": G.number_of_edges(),
         "cut": metrics["cut"], "cut_ratio": metrics["cut_ratio"], "imbalance": metrics["imbalance"],
         "violation": metrics["violation"], "runtime_s": runtime}
    r.update(extra or {})
    return r


def evaluate_all(cfg: dict, runs_root="runs", out_dir="results", sets_filter=None,
                 n_samples: int = 1, include_baselines=True, log=print) -> pd.DataFrame:
    from .gap import gap_partition, load_gap
    from .inference import solve_timed
    from .models import load_policy
    from .utils import get_device

    device = get_device(cfg.get("device", "auto"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    k, eps = int(cfg["k"]), float(cfg["env"]["eps"])
    test_sets = build_test_sets(cfg, sets_filter)
    seeds = cfg["experiments"]["seeds"]
    rows = []

    # Fixed node orders per graph, shared by every streaming method (fair comparison).
    def orders_for(graphs, kind):
        return [node_order(to_arrays(G), kind, np.random.default_rng(i)) for i, G in enumerate(graphs)]

    # ---------------- classical baselines
    if include_baselines:
        names = [b for b in cfg["experiments"]["baselines"] if b != "metis" or metis_available()]
        if "metis" in cfg["experiments"]["baselines"] and "metis" not in names:
            log("[eval] pymetis not installed -> METIS baseline skipped")
        if "kl" in names and (k & (k - 1)):
            names.remove("kl")
            log("[eval] k is not a power of two -> Kernighan-Lin skipped")
        for set_name, items in test_sets.items():
            graphs = [G for _, G in items]
            orders = orders_for(graphs, cfg["env"].get("node_order", "bfs"))
            for b in names:
                b_seeds = seeds if b in SEEDED else [0]
                for s in b_seeds:
                    for (gname, G), order in zip(items, orders):
                        ga = to_arrays(G)
                        t0 = time.perf_counter()
                        a = run_baseline(b, G, k, eps, seed=s, ga=ga, order=order)
                        rt = time.perf_counter() - t0
                        rows.append(_row(b, b, "baseline", s, set_name, gname, G,
                                         evaluate_partition(ga, a, k, eps), rt))
                log(f"[eval] baseline {b:<9s} on {set_name} done")

    # ---------------- learned models
    sweep_sets = cfg["experiments"].get("beta_sweep", {}).get("eval_sets", ["test_iid"])
    for meta_path in sorted(Path(runs_root).glob("*/seed*/meta.json")):
        meta = load_json(meta_path)
        rd = meta_path.parent
        ckpt_path = rd / "best.pt"
        if not ckpt_path.exists():
            log(f"[eval] no checkpoint in {rd}, skipped")
            continue
        if meta["method"] == "ppo":
            policy, ckpt = load_policy(ckpt_path, device)
        else:
            model = load_gap(ckpt_path, device)
        for set_name, items in test_sets.items():
            if meta["group"] == "sweep" and set_name not in sweep_sets:
                continue
            graphs = [G for _, G in items]
            if meta["method"] == "ppo":
                env_cfg = ckpt["env"]
                env_kwargs = dict(eps=env_cfg["eps"], alpha=env_cfg["alpha"], beta=env_cfg["beta"],
                                  node_order=env_cfg.get("node_order", "bfs"),
                                  local_feats=env_cfg.get("local_feats", True))
                orders = orders_for(graphs, env_kwargs["node_order"])
                res = solve_timed(policy, graphs, k, env_kwargs, list(range(len(graphs))),
                                  greedy=True, n_samples=n_samples, device=device, orders=orders)
                run_eps = env_cfg["eps"]
                for (gname, G), r in zip(items, res):
                    ga = to_arrays(G)
                    rows.append(_row("ppo", meta["variant"], meta["group"], meta["seed"], set_name,
                                     gname, G, evaluate_partition(ga, r["assign"], k, run_eps),
                                     r["runtime"], {"beta": meta.get("beta")}))
            else:
                for i, (gname, G) in enumerate(items):
                    t0 = time.perf_counter()
                    a, extra = gap_partition(model, G, k, eps, seed=i, device=device)
                    rt = time.perf_counter() - t0
                    rows.append(_row("gap", meta["variant"], meta["group"], meta["seed"], set_name,
                                     gname, G, evaluate_partition(to_arrays(G), a, k, eps), rt, extra))
        log(f"[eval] {meta['variant']} seed {meta['seed']} done")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "results_raw.csv", index=False)
    summarise(df, out_dir)
    return df


# --------------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------------
METRICS = ["cut_ratio", "imbalance", "violation", "runtime_s"]


def _markdown_table(pivot: pd.DataFrame) -> str:
    """Small Markdown renderer (avoids an extra dependency on `tabulate`)."""
    cols = list(pivot.columns)
    header = "| " + " | ".join([pivot.index.name or ""] + [str(c) for c in cols]) + " |"
    sep = "|" + "---|" * (len(cols) + 1)
    body = ["| " + " | ".join([str(idx)] + ["" if pd.isna(v) else str(v) for v in row]) + " |"
            for idx, row in zip(pivot.index, pivot.values)]
    return "\n".join([header, sep, *body])


def summarise(df: pd.DataFrame, out_dir="results") -> pd.DataFrame:
    """Per-seed mean over graphs, then mean / std / 95% CI across seeds."""
    from scipy import stats

    out_dir = Path(out_dir)
    df = df.copy()
    df["violation"] = df["violation"].astype(float)
    per_seed = df.groupby(["variant", "group", "test_set", "seed"], as_index=False)[METRICS].mean()
    agg = per_seed.groupby(["variant", "group", "test_set"])
    rows = []
    for (variant, group, test_set), g in agg:
        r = {"variant": variant, "group": group, "test_set": test_set, "n_seeds": len(g)}
        for m in METRICS:
            mean, std = g[m].mean(), g[m].std(ddof=1) if len(g) > 1 else 0.0
            half = stats.t.ppf(0.975, len(g) - 1) * std / math.sqrt(len(g)) if len(g) > 1 else 0.0
            r[f"{m}_mean"], r[f"{m}_std"], r[f"{m}_ci95"] = mean, std, half
        rows.append(r)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)

    # Markdown tables (paste into the report)
    lines = ["# Results summary", "",
             "Mean ± std across seeds (each seed averaged over the graphs of the test set).", ""]
    main = summary[summary["group"] != "sweep"]
    for m, label in [("cut_ratio", "Edge-cut ratio (lower is better)"),
                     ("imbalance", "Imbalance (lower is better)"),
                     ("violation", "Capacity-violation rate"),
                     ("runtime_s", "Runtime per graph [s]")]:
        cell = main.apply(lambda r: f"{r[m + '_mean']:.4f} ± {r[m + '_std']:.4f}", axis=1)
        pivot = main.assign(cell=cell).pivot(index="variant", columns="test_set", values="cell")
        lines += [f"## {label}", "", _markdown_table(pivot), ""]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    significance(df, out_dir)
    return summary


def significance(df: pd.DataFrame, out_dir, reference: str = "ldg") -> pd.DataFrame | None:
    """Paired Wilcoxon signed-rank test per test set: each learned variant vs. a reference
    heuristic, on per-graph cut ratio (averaged over seeds)."""
    from scipy.stats import wilcoxon

    if reference not in set(df["variant"]):
        return None
    per_graph = df[df["group"] != "sweep"].groupby(["variant", "test_set", "graph"])["cut_ratio"].mean()
    rows = []
    for variant in sorted(set(df.loc[df["group"].isin(["main", "ablation"]), "variant"])):
        for ts in sorted(set(df["test_set"])):
            try:
                a = per_graph.loc[variant, ts]
                b = per_graph.loc[reference, ts]
            except KeyError:
                continue
            common = a.index.intersection(b.index)
            if len(common) < 6:
                continue
            diff = a[common] - b[common]
            if np.allclose(diff, 0):
                p = 1.0
            else:
                p = float(wilcoxon(a[common], b[common]).pvalue)
            rows.append({"variant": variant, "reference": reference, "test_set": ts,
                         "n_graphs": len(common), "mean_diff_cut_ratio": float(diff.mean()),
                         "wins": int((diff < 0).sum()), "losses": int((diff > 0).sum()),
                         "p_value": p})
    sig = pd.DataFrame(rows)
    sig.to_csv(Path(out_dir) / "significance.csv", index=False)
    return sig
