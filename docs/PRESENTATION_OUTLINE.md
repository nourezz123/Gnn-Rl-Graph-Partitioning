# Presentation outline (10 slides, 8–10 minutes)

| # | Slide | Content | Visual |
|---|---|---|---|
| 1 | Title | Project title, team, course | — |
| 2 | Problem and motivation | Why balanced partitioning matters; cut and balance pull against each other; RQ1–RQ4 | Toy graph split two ways |
| 3 | Data and graph construction | Generators, splits, real graphs; what nodes and edges mean | `fig_example_partition.png` |
| 4 | Proposed GNN + RL architecture | Encoder → part embeddings → shared scoring head → masked policy; critic | Architecture diagram (PROJECT_PLAN §3) |
| 5 | Environment design | State, action, mask, reward formula, episode, γ = 1 | One-step example: node v, Δcut per part |
| 6 | Experimental setup | Baselines table, 5 seeds, equal budget, metrics | Small table |
| 7 | Main results | Cut ratio and imbalance on IID and Large; who wins; p-values | `fig_results_cut_ratio.png` + table |
| 8 | Ablation, robustness, trade-off | MLP vs GNN, no-local features, random order; generalisation; β sweep | `fig_generalisation.png`, `fig_beta_sweep.png` |
| 9 | Limitations, conclusion, future work | Honest summary, including negative results | Bullet list |
| 10 | Reproducibility and references | Repository/README, commands, key references | — |

## Questions to prepare for

1. Why PPO and not DQN?
   - The action space is small and masked.
   - PPO is a stable on-policy method that works with variable-size graph states.
2. Why is the policy head equivariant to the part labels?
   - Part labels are arbitrary.
   - The same network then works for any k.
3. Why BFS order?
   - Neighbours are placed close together in time, so the reward signal is less noisy.
   - The ablation shows what happens with a random order.
4. Is the method novel?
   - Be precise: see the novelty statement in PROJECT_PLAN §1.
5. Why not just use METIS?
   - In practice METIS is very strong; say so.
   - The research question is whether learned policies generalise and how they trade off the objectives.
