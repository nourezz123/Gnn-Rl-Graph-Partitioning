"""Evaluate all baselines and every trained run on the test sets.

Writes results/results_raw.csv, results/summary.csv, results/summary.md, results/significance.csv.

Examples
    python scripts/evaluate.py --config configs/default.yaml
    python scripts/evaluate.py --config configs/default.yaml --sets test_iid test_large
    python scripts/evaluate.py --config configs/default.yaml --n-samples 8   # best of 8 sampled solutions
"""
import argparse

import _bootstrap  # noqa: F401
from gpart.experiments import evaluate_all
from gpart.utils import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--sets", nargs="+", default=None, help="only these test sets")
    ap.add_argument("--n-samples", type=int, default=1,
                    help="PPO: sample N solutions per graph and keep the best (1 = greedy)")
    ap.add_argument("--no-baselines", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    evaluate_all(cfg, args.runs, args.out, args.sets, args.n_samples,
                 include_baselines=not args.no_baselines)
    print(f"Done. See {args.out}/summary.md")


if __name__ == "__main__":
    main()
