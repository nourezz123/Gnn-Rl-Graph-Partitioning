"""Run the whole experiment pipeline: train -> evaluate -> plot.

Already-trained runs are skipped, so you can stop and resume at any time.

Examples
    python scripts/run_all.py --quick                         # ~10 min sanity run (configs/quick.yaml)
    python scripts/run_all.py                                 # full grid (configs/default.yaml)
    python scripts/run_all.py --stages main                   # only the main PPO runs
    python scripts/run_all.py --stages main --seeds 0         # one seed (run other seeds in other terminals)
    python scripts/run_all.py --stages eval plot              # just evaluate + plot
"""
import argparse
import time

import _bootstrap  # noqa: F401
from gpart.experiments import evaluate_all, execute_run, planned_runs
from gpart.plotting import plot_all
from gpart.utils import load_config, save_json

STAGES = ["main", "ablation", "gap", "sweep", "eval", "plot"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="default: configs/default.yaml (or quick.yaml with --quick)")
    ap.add_argument("--quick", action="store_true", help="small, fast settings for a first test")
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="restrict training to these seeds")
    ap.add_argument("--runs", default=None)
    ap.add_argument("--results", default=None)
    args = ap.parse_args()

    config = args.config or ("configs/quick.yaml" if args.quick else "configs/default.yaml")
    runs_root = args.runs or ("runs_quick" if args.quick else "runs")
    results = args.results or ("results_quick" if args.quick else "results")
    cfg = load_config(config)
    print(f"config={config} runs={runs_root} results={results} stages={args.stages}")

    t0 = time.perf_counter()
    train_groups = [s for s in args.stages if s in ("main", "ablation", "gap", "sweep")]
    if train_groups:
        runs = planned_runs(cfg, tuple(train_groups))
        if args.seeds is not None:
            runs = [r for r in runs if r["seed"] in args.seeds]
        print(f"{len(runs)} training runs planned")
        for i, run in enumerate(runs, 1):
            print(f"\n[{i}/{len(runs)}]")
            execute_run(cfg, run, runs_root)
    if "eval" in args.stages:
        evaluate_all(cfg, runs_root, results)
    if "plot" in args.stages:
        plot_all(cfg, runs_root, results)
    elapsed = time.perf_counter() - t0
    save_json({"config": config, "stages": args.stages, "elapsed_s": elapsed}, f"{results}/last_pipeline_run.json")
    print(f"\nFinished in {elapsed / 60:.1f} min. Tables: {results}/summary.md  Figures: {results}/figures/")


if __name__ == "__main__":
    main()
