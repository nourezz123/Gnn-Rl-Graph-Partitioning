"""Train the GAP-style GNN baseline (GNN without RL).

Example
    python scripts/train_gap.py --config configs/default.yaml --seeds 0 1 2 3 4
"""
import argparse

import _bootstrap  # noqa: F401
from gpart.experiments import execute_run, planned_runs
from gpart.utils import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    runs = planned_runs(cfg, ("gap",))
    if args.seeds is not None:
        runs = [r for r in runs if r["seed"] in args.seeds]
    for run in runs:
        execute_run(cfg, run, args.runs, skip_existing=not args.force)


if __name__ == "__main__":
    main()
