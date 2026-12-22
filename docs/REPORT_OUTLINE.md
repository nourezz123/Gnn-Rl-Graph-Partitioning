# Word report outline (8–15 pages)

The structure follows the assignment's required report sections. Each section lists what to write
and which file it comes from.

## 1. Title page

- Project title, course, team names and IDs, instructor, submission date.

## 2. Abstract (150–250 words)

- **Problem:** k-way balanced graph partitioning.
- **Method:** GraphSAGE encoder + PPO with a part-equivariant policy head and sequential assignment.
- **Data:** synthetic ER/BA/SBM graphs; tests on larger graphs, unseen families, noisy topology and
  real graphs.
- **Main numbers:** cut ratio of `ppo_sage` against LDG, spectral and Kernighan–Lin on `test_iid`
  and `test_large`, from `results/summary.md`.
- **One-sentence conclusion.** State honestly whether RL wins, loses or ties.

## 3. Introduction and problem definition

- **Motivation:** distributed computing, parallel simulation, VLSI, sharding.
- **Objective:** the formulas from PROJECT_PLAN §1.
- **Research questions:** RQ1–RQ4.
- **Scope:** static undirected graphs, k = 4, unit weights.

## 4. Related work

- **Classical methods:** Kernighan–Lin, spectral bisection, multilevel METIS, streaming LDG.
- **GNNs:** GCN, GraphSAGE, GAT.
- **Learning for combinatorial optimisation:** Khalil et al. 2017 and later work.
- **Learned partitioning:** GAP (Nazi et al. 2019) and recent RL partitioning papers. Verify every
  citation.
- **Position this work:** what is and is not new (PROJECT_PLAN §1, novelty statement).

## 5. Dataset and graph construction

- **Generators and parameters:** `configs/default.yaml` → `train_graphs`.
- **Real graphs:** source, licence, preprocessing (undirected, largest connected component).
- **Graph definition and node/part feature tables:** PROJECT_PLAN §2.
- **Splits table:** PROJECT_PLAN §5.1.
- **Figure:** `fig_example_partition.png`.
- **Limitations:** synthetic graphs, unit weights.

## 6. Methodology

- **MDP:** state, action, mask, transition, reward, γ, termination.
- **Architecture diagram:** redraw PROJECT_PLAN §3.
- **PPO algorithm:** pseudocode for rollout, then GAE, then clipped update.
- **Baselines:** describe each method in 2–3 lines.

## 7. Experimental setup

- **Hyper-parameter table:** copy from `configs/default.yaml`.
- **Hardware and software:** from `runs/*/seed0/train_summary.json` → `environment`.
- **Seeds and budget:** seeds, equal step budget, checkpoint selection on validation.
- **Metrics and statistical reporting:** mean ± std, 95% CI, Wilcoxon test.

## 8. Results and analysis

- **Table 1:** cut ratio, all methods × test sets (`summary.md`).
- **Table 2:** imbalance and violation rate.
- **Figure:** training curves (`fig_training_curves.png`).
- **Figure:** main comparison (`fig_results_cut_ratio.png`).
- **Ablation:** compare `ppo_sage` with `ppo_sage_nolocal`, `ppo_sage_randorder` and `ppo_mlp`.
  What does message passing add?
- **Robustness and generalisation:** `fig_generalisation.png`.
- **Sensitivity:** `fig_beta_sweep.png`. Discuss the Pareto trade-off.
- **Computational cost:** `fig_runtime.png` and training times.
- **Significance:** `significance.csv`.

## 9. Discussion and limitations

- **Failure cases:** which graph families or sizes the agent loses on, and why.
- **Threats to validity:**
  - synthetic training distribution;
  - small k;
  - greedy decoding;
  - baseline tuning.
- **Cost:** RL needs training time, while heuristics need none.
- **Ethics:** no personal data is used; SNAP data is anonymised.

## 10. Conclusion and future work

Ideas for future work:

- local-refinement actions (moving a node after it is placed);
- multilevel coarsening + RL;
- weighted and heterogeneous graphs;
- constrained RL (Lagrangian) instead of a weighted sum.

## 11. References and appendices

- Full references.
- Raw per-graph results.
- Extra figures.
- Exact commands from the README.
