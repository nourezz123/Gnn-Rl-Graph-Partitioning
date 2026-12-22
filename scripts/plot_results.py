"""Make every figure from runs/ and results/ into results/figures/.

Example
    python scripts/plot_results.py --config configs/default.yaml
"""
import argparse

import _bootstrap  # noqa: F401
from gpart.plotting import plot_all
from gpart.utils import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    plot_all(load_config(args.config), args.runs, args.results)


if __name__ == "__main__":
    main()
