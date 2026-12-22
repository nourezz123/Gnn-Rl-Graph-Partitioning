"""Train one PPO variant for one or more seeds.

Examples
    python scripts/train_ppo.py --config configs/quick.yaml --variant ppo_sage --seeds 0
    python scripts/train_ppo.py --config configs/default.yaml --variant ppo_gat --seeds 0 1 2 3 4
    python scripts/train_ppo.py --config configs/default.yaml --encoder sage --steps 50000 --name my_test
"""
import argparse

import _bootstrap  # noqa: F401
from gpart.experiments import execute_run, planned_runs
from gpart.utils import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--variant", help="a variant name from the config (main / ablations / sweep)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--runs", default="runs", help="output folder for runs")
    ap.add_argument("--encoder", choices=["sage", "gat", "gcn", "gin", "mlp"],
                    help="custom run: encoder (used with --name)")
    ap.add_argument("--steps", type=int, help="override ppo.total_steps")
    ap.add_argument("--name", help="custom run name (not in the config grid)")
    ap.add_argument("--force", action="store_true", help="retrain even if a checkpoint exists")
    args = ap.parse_args()

    overrides = {"ppo": {"total_steps": args.steps}} if args.steps else {}
    cfg = load_config(args.config, overrides)
    seeds = args.seeds if args.seeds is not None else cfg["experiments"]["seeds"]

    if args.name:
        ov = {"model": {"encoder": args.encoder}} if args.encoder else {}
        runs = [{"variant": args.name, "method": "ppo", "group": "custom", "seed": s, "overrides": ov}
                for s in seeds]
    else:
        if not args.variant:
            ap.error("give --variant (from the config) or --name for a custom run")
        runs = [r for r in planned_runs(cfg, ("main", "ablation", "sweep"))
                if r["variant"] == args.variant and r["seed"] in seeds]
        if not runs:
            ap.error(f"variant '{args.variant}' with seeds {seeds} not found in {args.config}")
    for run in runs:
        execute_run(cfg, run, args.runs, skip_existing=not args.force)


if __name__ == "__main__":
    main()
