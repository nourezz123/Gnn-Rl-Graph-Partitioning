# Multi-Objective Graph Partitioning with GNN + Reinforcement Learning

**Course:** Trends in AI (Semester 7) · Egypt-Japan University of Science and Technology (E-JUST)
**Student:** Nour Ezz — ID 320230072
**Assignment:** GNN + RL research project, *Project 3 — Multi-Objective Graph Partitioning Using GNN + RL*

---

## 1. Summary

The task is to split a graph into **k = 4 balanced parts** while cutting as few edges as possible.
Cut size and balance pull against each other, so the problem has two objectives.

A **PPO agent with a GNN encoder** (GraphSAGE or GAT) assigns the nodes one at a time. A
part-equivariant policy head scores each part, so the same weights work for any k. Illegal moves are
removed with an action mask, so a capacity violation cannot occur.

The agent is compared with:

| Comparison | Methods |
|---|---|
| Classical / heuristic | Random, LDG (streaming greedy), spectral bisection, Kernighan–Lin, METIS (optional) |
| RL without a GNN | PPO with an MLP encoder (`ppo_mlp`) |
| GNN without RL | GAP-style unsupervised GNN (`gap_sage`) |
| Ablations | no local part features, random node order, SAGE vs GAT vs MLP |

### Headline results

Edge-cut ratio (lower is better), k = 4, ε = 0.05, mean ± std over 5 seeds.

| Method | IID (40–80 nodes) | Large (200–300) | Unseen families | Real graphs |
|---|---|---|---|---|
| Random | 0.753 | 0.750 | 0.746 | 0.751 |
| LDG (greedy) | 0.560 | 0.525 | 0.310 | 0.427 |
| Spectral | 0.482 | 0.479 | 0.216 | 0.433 |
| Kernighan–Lin | **0.404** | **0.374** | **0.185** | **0.268** |
| GAP (GNN, no RL) | 0.624 ± 0.007 | 0.599 ± 0.012 | 0.611 ± 0.015 | 0.658 ± 0.011 |
| PPO-MLP (RL, no GNN) | 0.524 ± 0.006 | 0.471 ± 0.005 | 0.291 ± 0.011 | 0.379 ± 0.031 |
| **PPO-SAGE** | 0.497 ± 0.013 | 0.447 ± 0.014 | 0.264 ± 0.005 | 0.373 ± 0.006 |
| **PPO-GAT** | 0.486 ± 0.011 | 0.444 ± 0.012 | 0.249 ± 0.010 | 0.362 ± 0.014 |

What the numbers say:

- The GNN + PPO agent beats the streaming greedy baseline LDG on IID, large, noisy and unseen-family
  graphs (Wilcoxon signed-rank p < 0.001 for PPO-SAGE and PPO-GAT) and on the real graphs on average.
- It also beats the same agent without message passing (`ppo_mlp`).
- It does **not** beat Kernighan–Lin, which has no training cost and is still the best method.
- The GNN-without-RL baseline (GAP) is the weakest learned method here.
- A random node order is a slightly better ablation on IID graphs (0.474) but worse on unseen
  families and real graphs, so BFS order is not uniformly better. See the report for the discussion.

The full tables, ablations, β-sweep and figures are in `results/` and in the report.

---

### Figures

**Method**

![Encoder and part-equivariant policy head](results/figures/fig_architecture.png)

**Example partition (Les Misérables, k = 4, dashed red = cut edges)**

![LDG, PPO + GraphSAGE and Kernighan-Lin on Les Misérables](results/figures/fig_example_lesmis.png)

**Cut ratio on every test set**

![Cut ratio of every method](results/figures/fig_results_cut_ratio.png)

Report: [docs/Project3_Report.pdf](docs/Project3_Report.pdf) ([Word](docs/Project3_Report.docx)) ·
Slides: [docs/Project3_Presentation.pptx](docs/Project3_Presentation.pptx)

---

## 2. Repository layout

```
configs/default.yaml     every hyper-parameter of the full experiment
configs/quick.yaml       tiny settings to check that the pipeline runs (minutes)
gpart/graphs.py          graph generators (ER, BA, SBM, RGG, WS), real graphs, perturbation, node order
gpart/env.py             Gymnasium environment: state, action mask, reward
gpart/metrics.py         edge cut, imbalance, capacity violation
gpart/baselines.py       random, LDG, spectral, Kernighan–Lin, METIS
gpart/models.py          GNN encoders (SAGE / GAT / GCN / GIN / MLP) + part-equivariant actor-critic
gpart/ppo.py             PPO (GAE, clipping, masking, validation, checkpoints)
gpart/gap.py             GNN-without-RL baseline (GAP-style loss + capacity repair)
gpart/inference.py       batched and timed decoding of a trained policy
gpart/experiments.py     run grid, test sets, evaluation, summary tables, significance tests
gpart/plotting.py        report and slide figures
scripts/                 command-line entry points
tests/test_core.py       unit and sanity tests
docs/                    plan, report, slides, and the scripts that build them
results/                 tables (CSV / Markdown) and figures
runs/                    per-run logs, configs and checkpoints (`best.pt` chosen on validation)
```

---

## 3. Installation

Requires **Python 3.10+**. The saved runs were produced with Python 3.12.4 and PyTorch 2.15.0 (CPU),
as recorded in `runs/*/seed*/train_summary.json`.

```powershell
git clone https://github.com/nourezz123/Gnn-Rl-Graph-Partitioning.git
cd Gnn-Rl-Graph-Partitioning
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional:

- `pip install pymetis` adds the METIS baseline. It is skipped if it is not installed.
- For a GPU, install the CUDA build of PyTorch from https://pytorch.org. With `device: auto` the code
  uses CUDA when it is available.

---

## 4. How to run

Run every command from the project folder.

**1. Unit tests**

```powershell
python -m pytest -q tests
```

**2. Quick end-to-end check** (a few minutes on CPU; writes to `runs_quick/` and `results_quick/`)

```powershell
python scripts/run_all.py --quick
```

**3. Full experiments** (writes to `runs/` and `results/`; about 83 minutes for all 45 runs on a laptop CPU)

```powershell
python scripts/run_all.py
```

Finished runs are skipped, so you can stop and restart. To run in stages or in several terminals:

```powershell
python scripts/run_all.py --stages main --seeds 0
python scripts/run_all.py --stages main --seeds 1
python scripts/run_all.py --stages ablation gap sweep
python scripts/run_all.py --stages eval plot
```

**4. Real-world SNAP graphs** (about 1 MB, downloaded into `data/snap/`)

```powershell
python scripts/download_snap.py
```

**5. Single pieces**

```powershell
python scripts/train_ppo.py --config configs/default.yaml --variant ppo_sage --seeds 0
python scripts/train_gap.py --config configs/default.yaml --seeds 0
python scripts/evaluate.py --config configs/default.yaml
python scripts/evaluate.py --config configs/default.yaml --n-samples 8
python scripts/plot_results.py --config configs/default.yaml
python scripts/make_extra_figures.py
```

`--n-samples 8` keeps the best of 8 sampled PPO solutions instead of the single greedy one.

**6. Rebuild the report and the slides**

```powershell
pip install python-docx python-pptx
python docs/build_report.py
python docs/build_deck.py
```

Both read the numbers straight from `results/`, so they stay in sync with the experiments. To put the
E-JUST logo on the cover page, save it as `docs/assets/ejust_logo.png` before building.

---

## 5. Problem formulation

| Item | Definition |
|---|---|
| Graph | Undirected, static, homogeneous, unit weights; largest connected component |
| Episode | Assign nodes one by one in BFS order from a random start node; `|V|` steps |
| Action | Choose one of k parts for the current node |
| Mask | Part p is allowed only if `load_p + w(v) ≤ cap`, with `cap = max((1+ε)·W/k, ⌈W/k⌉)` |
| Reward | `r_t = −α · Δcut_t / |E|`, plus `−β · imbalance` on the last step; α = β = 1 |
| Discount | γ = 1 (finite episodes); GAE λ = 0.95 |
| Node features (6) | assigned, is-current, degree, weight, assigned-neighbour fraction, is-neighbour-of-current |
| Part features (5) | load, free space, neighbour share in part, Δcut if placed, progress |
| Environment type | Synthetic environment with exact objective computation |

Each objective (cut ratio, imbalance, violation rate) is reported separately, never only as a sum.

---

## 6. Experiment grid

| Group | Variants | Seeds |
|---|---|---|
| Baselines | random, LDG, spectral, Kernighan–Lin, (METIS) | 5 for seeded methods |
| Main | `ppo_sage`, `ppo_gat`, `ppo_mlp` (RL without GNN), `gap_sage` (GNN without RL) | 5 |
| Ablation | `ppo_sage_nolocal`, `ppo_sage_randorder` | 5 |
| Sensitivity | `sweep_beta{0, 0.5, 1, 2, 5}` with ε = 0.5 | 3 |

Every PPO variant gets the same budget: 200 000 environment steps, learning rate 3e-4, hidden size 64.
Checkpoints are selected on the validation set only.

**Test sets** — each generated from its own seed, with no overlap with training or validation:

| Set | Content |
|---|---|
| `test_iid` | 50 graphs, 40–80 nodes (ER, BA, SBM) |
| `test_large` | 20 graphs, 200–300 nodes |
| `test_xl` | 5 graphs, 800–1000 nodes |
| `test_shift` | 30 graphs from unseen families (random geometric, Watts–Strogatz) |
| `test_noisy` | `test_iid` graphs with 20% of edges rewired |
| `real` | Karate club, Les Misérables, email-Eu-core, ca-GrQc |

---

## 7. Outputs

| Path | Content |
|---|---|
| `runs/<variant>/seed<k>/` | `config.json`, `meta.json`, `train_log.csv`, `best.pt`, `last.pt`, `train_summary.json` (time, parameters, software versions) |
| `results/results_raw.csv` | one row per method × seed × graph |
| `results/summary.csv`, `summary.md` | mean ± std and 95% CI over seeds, per test set |
| `results/significance.csv` | Wilcoxon signed-rank tests against LDG |
| `results/figures/` | training curves, results, generalisation, β sweep, runtime, example partitions, architecture |
| `docs/Project3_Report.docx`, `.pdf` | the written report |
| `docs/Project3_Presentation.pptx` | the final presentation |

---

## 8. Datasets and licences

- Synthetic graphs are generated with NetworkX. No external data is needed.
- Karate club (Zachary, 1977) and Les Misérables (Knuth, 1993) ship with NetworkX.
- SNAP graphs come from the Stanford Network Analysis Project (https://snap.stanford.edu/data/), which
  publishes them openly for research use:
  - email-Eu-core (Yin et al., KDD 2017)
  - ca-GrQc (Leskovec et al., ACM TKDD 2007)
- Preprocessing for every graph: undirected simple graph, self-loops removed, largest connected
  component, unit node and edge weights. Raw SNAP files are not included; `scripts/download_snap.py`
  fetches them.

---

## 9. Reproducibility

- Every run stores its config, seed, software versions and hardware in `train_summary.json`.
- Validation and test graphs come from fixed seeds in `configs/default.yaml`.
- All streaming methods (LDG, random, PPO) use the same node order per test graph.
- Training and evaluation are separate scripts, so results can be recomputed without retraining.

---

## 10. Limitations

- Training uses small synthetic graphs (40–80 nodes) and k = 4 only.
- Kernighan–Lin beats every learned method, and METIS was not evaluated, so these results do not show
  that learned partitioners are competitive with strong classical tools.
- PPO inference is slower than the heuristics (about 0.15–0.33 s against 0.005–0.01 s for a 40–80-node graph).
- Training time is 5–13 minutes per run on a laptop CPU, against none for the heuristics.
- The reward is a weighted sum. The β sweep shows the trade-off, but it is not a Pareto-optimal
  multi-objective method.

---

## 11. Reused code, libraries and AI assistance

- **Code base:** the training and evaluation code in `gpart/` and `scripts/` was taken from an open-source
  GitHub repository, *Gnn-Rl-Graph-Partitioning*, and used as the starting point for this submission.
  The README, report, slides, `scripts/make_extra_figures.py` and the build scripts in `docs/` were
  written for this submission.
- **Libraries:** PyTorch, PyTorch Geometric (GNN layers), Gymnasium (environment API), NetworkX
  (generators, Kernighan–Lin), SciPy (eigen-solvers, statistics), pandas, Matplotlib, python-docx,
  python-pptx.
- **Baseline methods:** LDG (Stanton & Kliot, 2012), Kernighan–Lin (1970), spectral bisection, GAP
  (Nazi et al., 2019, re-implemented in `gpart/gap.py`).
- **AI assistance:** Claude (Anthropic) was used to write the documentation, the report text, the slides
  and the extra figure script. The numbers in those documents are read from the experiment outputs in
  `results/`.
