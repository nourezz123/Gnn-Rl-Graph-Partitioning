# Project 3 — Multi-Objective Graph Partitioning with GNN + RL

Project plan and technical design. It covers every requirement in section 3 of the assignment, says
where each one lives in the code, and gives a week-by-week schedule.

---

## 1. Problem statement

You are given an undirected graph G = (V, E) with node weights w(v) and edge weights c(u,v), and a
number of parts k. Find an assignment π : V → {0, …, k−1} that:

1. **minimises the edge cut**: cut(π) = Σ_{(u,v)∈E, π(u)≠π(v)} c(u,v)
2. **keeps the parts balanced**: imbalance(π) = max_p load_p / (W/k) − 1, where load_p = Σ_{π(v)=p} w(v)
   and W = Σ w(v)
3. **respects a capacity constraint**: load_p ≤ cap for every p. The cap is defined in section 2.3.

Objectives 1 and 2 compete: putting everything in one part gives zero cut and the worst possible
balance. That trade-off is what makes the problem multi-objective.

**Research questions**

- RQ1. Does a GNN + PPO policy trained on small synthetic graphs find lower-cut balanced partitions
  than streaming greedy heuristics (LDG) and classical methods (spectral, Kernighan–Lin)?
- RQ2. Does message passing help? Compare a GNN encoder with an MLP encoder that sees the same
  per-node features but no edges.
- RQ3. Does a policy trained on 40–80-node graphs generalise to larger graphs (200–1000 nodes),
  unseen graph families, noisy topology and real-world graphs?
- RQ4. How does the balance weight β move the cut/imbalance trade-off (the Pareto front)?

**Scope.** Undirected, static, connected graphs (largest connected component). k = 4 by default.
Unit node and edge weights by default; weighted nodes are supported but optional.

**Novelty statement (assignment section 6).** GNN + PPO on its own is *not* novel. What this project
can honestly claim:

- a partition-permutation-equivariant policy head that scores each part from a pooled part
  embedding, so the same network works for any k;
- a controlled study of generalisation across sizes and graph families, and of the cut/balance
  trade-off.

---

## 2. Graph and decision process (assignment section 3.1)

### 2.1 Graph

| Item | Definition |
|---|---|
| Nodes | Vertices of the graph to partition |
| Edges | Undirected, stored in both directions for message passing |
| Node weight | w(v) = 1 (default), or a random integer in [1, 4] |
| Edge weight | c(u,v) = 1 |
| Type | Static, undirected, weighted (unit), homogeneous. The *state* changes as nodes are assigned. The topology does not. |
| Environment type | **Synthetic environment** with exact objective computation. No simulator approximation is needed. |

### 2.2 Episode = sequential node assignment

- **Node order**: breadth-first search (BFS) order from a random start node, so that neighbours are
  assigned close together in time. A random order and a degree order are available for ablation.
- **Step t**: the current node v_t = order[t] is given to the agent. The agent picks a part
  a_t ∈ {0..k−1}.
- **Transition**: deterministic. π(v_t) ← a_t, load_{a_t} += w(v_t), and the neighbour→part
  counters are updated.
- **Termination**: after |V| steps, when every node is assigned. Episodes never truncate.
- **Discount**: γ = 1.0, because episodes are finite and the objective is undiscounted. GAE λ = 0.95.

### 2.3 Feasibility (action masking)

- cap = max((1+ε)·W/k, ⌈W/k⌉) for unit weights, so a feasible balanced partition always exists.
  For general weights the cap is (1+ε)·W/k + max_w.
- Action mask: part p is allowed only if load_p + w(v_t) ≤ cap.
- If every part is masked (only possible with non-unit weights), the least-loaded part is unmasked.
  The episode is then recorded as a **constraint violation**.
- The default is ε = 0.05. In the β sweep ε is raised to 0.5, so that balance becomes a soft,
  reward-driven objective instead of a hard one.

### 2.4 Reward

```
r_t      = −α · Δcut_t / C_total                 (Δcut_t = new cut edges created by placing v_t)
r_final += −β · imbalance(π)                       (added on the last step)
```

The return equals −(α·cut_ratio + β·imbalance), so **each objective is reported separately**, as the
assignment requires. Defaults: α = 1, β = 1.

### 2.5 Observation

Node features (6 per node):

| # | Feature |
|---|---|
| 0 | assigned flag |
| 1 | is-current-node flag |
| 2 | weighted degree / max degree |
| 3 | node weight / mean weight |
| 4 | fraction of the node's neighbours already assigned |
| 5 | is-neighbour-of-current flag |

Part features (5 per part p):

| # | Feature |
|---|---|
| 0 | load_p / cap |
| 1 | (cap − load_p − w(v_t)) / cap (space left if v_t is placed in p) |
| 2 | fraction of v_t's neighbour weight already in p ("local", greedy information) |
| 3 | Δcut if v_t is placed in p, divided by deg(v_t) ("local") |
| 4 | progress t / |V| |

An ablation (`local_feats: false`) zeroes features 2–3. The agent then has to infer neighbour-part
information through message passing.

---

## 3. Model

```
           node features x (N×6)
                    │
             Linear → ReLU
                    │
   ┌──── L × [ GNN layer (SAGE | GAT | GCN | GIN | MLP) + residual + LayerNorm ] ────┐
                    │                                                               
            node embeddings h (N×H)                                                 
       ┌────────────┼───────────────────────────┐                                  
   h[v_t]     mean-pool → g          mean of h over nodes already in part p → z_p  
       └────────────┴──────────────┬────────────┘                                  
            for each part p: s_p = MLP([h_v, z_p, g, part_feats_p])                 
                                   │                                                
           logits = s (masked) → Categorical      value = MLP(mean_p φ([...]))     
```

- The **policy head is shared across parts** and is equivariant to relabelling the parts, so the
  same weights work for any k.
- `encoder: mlp` = **RL without a learned GNN encoder** (no message passing). It still gets the same
  per-node and per-part features.
- Defaults: H = 64, L = 3. Parameter counts are printed at the start of training.

**RL algorithm:** PPO with a clipped objective, GAE, advantage normalisation, entropy bonus, gradient
clipping and masked categorical actions. It is implemented in `gpart/ppo.py`. Stable-Baselines3 is not
used because the observations are graphs whose size changes from episode to episode.

---

## 4. Baselines and comparisons (assignment section 3.2)

| Assignment requirement | Method in this project | File |
|---|---|---|
| Simple heuristic | **Random** feasible assignment; **LDG** (Linear Deterministic Greedy, Stanton & Kliot 2012) in the same BFS order | `gpart/baselines.py` |
| Classical baseline | **Recursive spectral bisection** (Fiedler vector); **recursive Kernighan–Lin**; **METIS** if `pymetis` is installed | `gpart/baselines.py` |
| RL without GNN | **PPO + MLP encoder** (`ppo_mlp`) | `gpart/models.py` |
| GNN without RL | **GAP-style unsupervised GNN** (Nazi et al., 2019): differentiable expected normalised cut + balance loss, then argmax + capacity repair | `gpart/gap.py` |
| Proposed | **PPO + GraphSAGE** (`ppo_sage`), **PPO + GAT** (`ppo_gat`) | `gpart/models.py`, `gpart/ppo.py` |
| Ablation (at least one) | (a) no local part features (`ppo_sage_nolocal`); (b) GNN type SAGE vs GAT vs MLP; (c) optional: random node order instead of BFS | `configs/default.yaml` → `experiments.ablations` |

---

## 5. Experimental protocol (assignment section 3.3)

### 5.1 Data splits (no leakage)

Every split is generated from its own seed, so training graphs never appear in test sets.

| Split | Content | Seed / source | Purpose |
|---|---|---|---|
| train | fresh random graph each episode; families ER, BA, SBM; n ∈ [40, 80], average degree ≈ 6 | episode RNG | training |
| val | 20 graphs, same distribution | 1000 | checkpoint selection, early stopping |
| test_iid | 50 graphs, same distribution | 2000 | main result |
| test_large | 20 graphs, n ∈ [200, 300] | 3000 | size generalisation |
| test_xl | 5 graphs, n ∈ [800, 1000] | 4000 | size generalisation + runtime |
| test_shift | 30 graphs, unseen families RGG + Watts–Strogatz | 5000 | distribution shift |
| test_noisy | test_iid graphs with 20% of edges rewired | 6000 | topology noise robustness |
| real | Karate club, Les Misérables (built into NetworkX), plus SNAP email-Eu-core and ca-GrQc if downloaded | public | real-world transfer |

### 5.2 Seeds and statistics

- 5 training seeds (0–4) for every learned method (PPO variants and GAP).
- Seeded baselines (random, Kernighan–Lin) are also run with 5 seeds. LDG and spectral are
  deterministic given the node order.
- Reporting: each seed's mean is taken over the graphs in a test set, then **mean ± std across
  seeds** is reported. `results/summary.csv` also gives a 95% confidence interval.

### 5.3 Equal budgets

- Every PPO variant gets the same number of environment steps (`ppo.total_steps`), learning rate and
  network width.
- GAP gets a comparable number of graph presentations.
- Checkpoints are chosen on **val** only.

### 5.4 Metrics

- edge cut and cut ratio (cut / |E|)
- imbalance
- violation rate (fraction of graphs with any load > cap)
- runtime per graph in seconds, including model inference on CPU
- training wall-clock time per run (`train_log.csv`)
- number of parameters

### 5.5 Robustness and generalisation

Covered by `test_large`, `test_xl`, `test_shift`, `test_noisy` and `real`.

### 5.6 Multi-objective sensitivity

`ppo_sage` is retrained with β ∈ {0, 0.5, 1, 2, 5} and ε = 0.5 (3 seeds each). The results are
plotted as cut ratio against imbalance (`fig_beta_sweep.png`).

---

## 6. Outputs and how they map to the report and slides

| Output | Produced by | Used in |
|---|---|---|
| `runs/<variant>/seed<k>/train_log.csv` | `train_ppo.py`, `train_gap.py` | Report §8 training curves |
| `runs/.../best.pt`, `config.json`, `meta.json` | training scripts | reproducibility, deliverable A |
| `results/results_raw.csv` | `evaluate.py` | appendix |
| `results/summary.csv`, `results/summary.md` | `evaluate.py` | Report §8 main tables, slide 7 |
| `results/figures/fig_training_curves.png` | `plot_results.py` | Report §8, slide 7 |
| `results/figures/fig_results.png` | `plot_results.py` | Report §8, slide 7 |
| `results/figures/fig_generalisation.png` | `plot_results.py` | Report §8, slide 8 |
| `results/figures/fig_beta_sweep.png` | `plot_results.py` | Report §8 (sensitivity), slide 8 |
| `results/figures/fig_runtime.png` | `plot_results.py` | Report §8 (computational cost) |
| `results/figures/fig_example_partition.png` | `plot_results.py` | Report §5, slide 3 (graph example) |

---

## 7. Schedule (6 weeks)

| Week | Work | Done when |
|---|---|---|
| 1 | Install, run the unit tests, run `run_all.py --quick` (about 10 minutes) | All tests pass; quick figures appear |
| 2 | Run the full main experiment (3 encoders × 5 seeds) | `runs/` filled; training curves converge |
| 3 | GAP baseline, ablation, β sweep; optionally download SNAP graphs | All runs finished |
| 4 | `evaluate.py` + `plot_results.py`; analyse results, including negative ones | Tables and figures final |
| 5 | Word report (8–15 pages), using the section outline in `docs/REPORT_OUTLINE.md` | Draft reviewed |
| 6 | Slides (10 slides) using `docs/PRESENTATION_OUTLINE.md`; rehearse | Final submission |

### Compute estimate (CPU only — PyTorch here is the CPU build)

These are guesses until the quick run is timed:

- quick config: about 5–15 minutes in total
- one full PPO run (200k steps on 40–80-node graphs): roughly 30–90 minutes on a laptop CPU
- full grid (15 main + 5 ablation + 15 sweep runs): about 1–2 days of CPU time

To cut this down:

1. lower `ppo.total_steps`;
2. reduce the sweep to 3 betas;
3. run seeds in parallel terminals with `--seeds 0` / `--seeds 1` and so on.

Your GTX 1650 can be used if you install the CUDA build of PyTorch. The code picks the GPU
automatically when one is available.

---

## 8. Risks and fallbacks

| Risk | Fallback |
|---|---|
| PPO does not beat LDG | That is a valid (negative) result: report it honestly. Then try more steps, `ent_coef` 0.005, larger H, or sampling 8 solutions and keeping the best (`--n-samples 8` in evaluate). |
| Training too slow on CPU | Use the quick config for development, fewer seeds for the sweep, or the CUDA PyTorch build |
| Kernighan–Lin only supports k a power of 2 | k = 4 by default; KL is skipped automatically otherwise |
| METIS not installable on Windows | Optional; the table omits it and the report says so |
| SNAP download blocked | Real-graph results still include Karate and Les Misérables |

---

## 9. Key references (check the details before citing)

- Kipf & Welling (2017). Semi-Supervised Classification with Graph Convolutional Networks. ICLR.
- Hamilton, Ying & Leskovec (2017). Inductive Representation Learning on Large Graphs (GraphSAGE). NeurIPS.
- Veličković et al. (2018). Graph Attention Networks. ICLR.
- Schulman et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
- Nazi et al. (2019). GAP: Generalizable Approximate Graph Partitioning Framework. arXiv:1903.00614.
- Stanton & Kliot (2012). Streaming Graph Partitioning for Large Distributed Graphs. KDD.
- Kernighan & Lin (1970). An Efficient Heuristic Procedure for Partitioning Graphs. Bell System Technical Journal.
- Karypis & Kumar (1998). A Fast and High Quality Multilevel Scheme for Partitioning Irregular Graphs (METIS). SIAM J. Sci. Comput.
- Khalil et al. (2017). Learning Combinatorial Optimization Algorithms over Graphs. NeurIPS.
- Recent RL-for-partitioning papers: search Google Scholar for "graph partitioning reinforcement
  learning" (2020–2026) and cite only papers you have opened and checked.
