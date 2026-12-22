"""PPO (clipped objective + GAE) for the graph-partitioning environment.

Written from scratch rather than using Stable-Baselines3, because observations are graphs whose
size changes between episodes. Several environments run in lockstep and their states are batched
with PyG.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from torch_geometric.data import Batch

from .env import NODE_DIM, PART_DIM, make_env_from_cfg
from .graphs import make_graph_set, sample_graph
from .inference import solve_many
from .models import PartitionPolicy, graph_tensors, obs_to_data, save_policy
from .utils import count_parameters, environment_info, get_device, save_json, set_seed


def env_kwargs_from_cfg(cfg: dict) -> dict:
    e = cfg["env"]
    return dict(eps=e["eps"], alpha=e["alpha"], beta=e["beta"],
                node_order=e.get("node_order", "bfs"), local_feats=e.get("local_feats", True))


class PPOTrainer:
    LOG_FIELDS = ["iteration", "env_steps", "episodes", "train_return", "train_cut_ratio",
                  "train_imbalance", "val_cut_ratio", "val_imbalance", "val_objective",
                  "policy_loss", "value_loss", "entropy", "approx_kl", "elapsed_s"]

    def __init__(self, cfg: dict, run_dir: str | Path, seed: int, log=print):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.seed = int(seed)
        self.log = log
        self.device = get_device(cfg.get("device", "auto"))
        self.k = int(cfg["k"])
        m = cfg["model"]
        set_seed(self.seed)
        self.policy = PartitionPolicy(NODE_DIM, PART_DIM, hidden=m["hidden"], layers=m["layers"],
                                      encoder=m["encoder"]).to(self.device)
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=float(cfg["ppo"]["lr"]))
        v = cfg["val"]
        self.val_graphs = make_graph_set(cfg["train_graphs"], v["count"], v["seed"], self.k)

    # ---------------------------------------------------------------------------------------
    def _new_episode(self, env, i):
        obs, _ = env.reset()
        t = graph_tensors(obs)
        return obs, t

    def validate(self) -> dict:
        res = solve_many(self.policy, self.val_graphs, self.k, env_kwargs_from_cfg(self.cfg),
                         seeds=list(range(len(self.val_graphs))), greedy=True, device=self.device)
        cut = float(np.mean([r["cut_ratio"] for r in res]))
        imb = float(np.mean([r["imbalance"] for r in res]))
        e = self.cfg["env"]
        return {"val_cut_ratio": cut, "val_imbalance": imb,
                "val_objective": e["alpha"] * cut + e["beta"] * imb}

    def train(self) -> dict:
        cfg, p = self.cfg, self.cfg["ppo"]
        self.run_dir.mkdir(parents=True, exist_ok=True)
        save_json(cfg, self.run_dir / "config.json")
        n_envs, T = int(p["n_envs"]), int(p["rollout_len"])
        iterations = max(1, int(p["total_steps"]) // (n_envs * T))
        gamma, lam = float(p["gamma"]), float(p["gae_lambda"])

        dist_cfg = cfg["train_graphs"]
        envs = []
        for i in range(n_envs):
            env = make_env_from_cfg(cfg, graph_sampler=lambda rng: sample_graph(dist_cfg, rng, self.k))
            env.reset(seed=self.seed * 10_000 + i)  # seeds the env RNG once
            envs.append(env)
        cur_obs, cur_t = [], []
        for env in envs:
            obs, t = self._new_episode(env, 0)
            cur_obs.append(obs)
            cur_t.append(t)
        cur_data = [obs_to_data(o, *t) for o, t in zip(cur_obs, cur_t)]

        n_params = count_parameters(self.policy)
        self.log(f"[ppo] encoder={cfg['model']['encoder']} params={n_params} iterations={iterations} "
                 f"device={self.device}")
        log_path = self.run_dir / "train_log.csv"
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.LOG_FIELDS).writeheader()

        best_obj = float("inf")
        env_steps, episodes = 0, 0
        t_start = time.perf_counter()
        ep_stats: list[dict] = []
        ep_return = np.zeros(n_envs)

        for it in range(1, iterations + 1):
            buf_data = [[] for _ in range(n_envs)]
            buf_act = np.zeros((n_envs, T), dtype=np.int64)
            buf_logp = np.zeros((n_envs, T), dtype=np.float32)
            buf_val = np.zeros((n_envs, T), dtype=np.float32)
            buf_rew = np.zeros((n_envs, T), dtype=np.float32)
            buf_done = np.zeros((n_envs, T), dtype=np.float32)

            # ---------------- rollout
            self.policy.eval()
            for t in range(T):
                with torch.no_grad():
                    batch = Batch.from_data_list(cur_data).to(self.device)
                    logits, values = self.policy(batch)
                    dist = Categorical(logits=logits)
                    actions = dist.sample()
                    logps = dist.log_prob(actions)
                actions_np = actions.cpu().numpy()
                for i, env in enumerate(envs):
                    buf_data[i].append(cur_data[i])
                    buf_act[i, t] = actions_np[i]
                    buf_logp[i, t] = float(logps[i])
                    buf_val[i, t] = float(values[i])
                    obs, r, term, _, info = env.step(int(actions_np[i]))
                    buf_rew[i, t] = r
                    ep_return[i] += r
                    if term:
                        buf_done[i, t] = 1.0
                        episodes += 1
                        ep_stats.append({"return": ep_return[i], "cut_ratio": info["cut_ratio"],
                                         "imbalance": info["imbalance"]})
                        ep_return[i] = 0.0
                        obs, cur_t[i] = self._new_episode(env, i)
                    cur_data[i] = obs_to_data(obs, *cur_t[i])
            env_steps += n_envs * T

            with torch.no_grad():
                _, last_val = self.policy(Batch.from_data_list(cur_data).to(self.device))
            last_val = last_val.cpu().numpy()

            # ---------------- GAE
            adv = np.zeros_like(buf_rew)
            for i in range(n_envs):
                gae = 0.0
                for t in reversed(range(T)):
                    next_v = last_val[i] if t == T - 1 else buf_val[i, t + 1]
                    nonterm = 1.0 - buf_done[i, t]
                    delta = buf_rew[i, t] + gamma * next_v * nonterm - buf_val[i, t]
                    gae = delta + gamma * lam * nonterm * gae
                    adv[i, t] = gae
            ret = adv + buf_val

            flat_data = [d for row in buf_data for d in row]
            f_act = torch.as_tensor(buf_act.reshape(-1))
            f_logp = torch.as_tensor(buf_logp.reshape(-1))
            f_adv = torch.as_tensor(adv.reshape(-1))
            f_ret = torch.as_tensor(ret.reshape(-1))

            # ---------------- update
            self.policy.train()
            N = len(flat_data)
            mb = int(p["minibatch_size"])
            stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": []}
            for _ in range(int(p["epochs"])):
                perm = np.random.permutation(N)
                for s in range(0, N, mb):
                    idx = perm[s:s + mb]
                    batch = Batch.from_data_list([flat_data[j] for j in idx]).to(self.device)
                    logits, values = self.policy(batch)
                    dist = Categorical(logits=logits)
                    a = f_act[idx].to(self.device)
                    new_logp = dist.log_prob(a)
                    old_logp = f_logp[idx].to(self.device)
                    A = f_adv[idx].to(self.device)
                    A = (A - A.mean()) / (A.std() + 1e-8) if len(idx) > 1 else A
                    ratio = torch.exp(new_logp - old_logp)
                    clip = float(p["clip"])
                    pl = -torch.min(ratio * A, torch.clamp(ratio, 1 - clip, 1 + clip) * A).mean()
                    vl = F.mse_loss(values, f_ret[idx].to(self.device))
                    ent = dist.entropy().mean()
                    loss = pl + float(p["vf_coef"]) * vl - float(p["ent_coef"]) * ent
                    self.opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.policy.parameters(), float(p["max_grad_norm"]))
                    self.opt.step()
                    with torch.no_grad():
                        stats["policy_loss"].append(pl.item())
                        stats["value_loss"].append(vl.item())
                        stats["entropy"].append(ent.item())
                        stats["approx_kl"].append((old_logp - new_logp).mean().item())

            # ---------------- logging / validation
            row = {"iteration": it, "env_steps": env_steps, "episodes": episodes,
                   "elapsed_s": round(time.perf_counter() - t_start, 2)}
            recent = ep_stats[-50:]
            if recent:
                row.update({"train_return": np.mean([e["return"] for e in recent]),
                            "train_cut_ratio": np.mean([e["cut_ratio"] for e in recent]),
                            "train_imbalance": np.mean([e["imbalance"] for e in recent])})
            row.update({k_: float(np.mean(v_)) for k_, v_ in stats.items()})
            if it % int(p["val_every"]) == 0 or it == iterations:
                val = self.validate()
                row.update(val)
                if val["val_objective"] < best_obj:
                    best_obj = val["val_objective"]
                    save_policy(self.policy, self.run_dir / "best.pt",
                                {"env": cfg["env"], "k": self.k, "iteration": it, "env_steps": env_steps,
                                 "val": val})
                self.log(f"[ppo] it {it}/{iterations} steps {env_steps} "
                         f"train_cut {row.get('train_cut_ratio', float('nan')):.4f} "
                         f"val_cut {val['val_cut_ratio']:.4f} val_imb {val['val_imbalance']:.4f} "
                         f"best_obj {best_obj:.4f} ({row['elapsed_s']}s)")
            with open(log_path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self.LOG_FIELDS).writerow(
                    {k_: row.get(k_, "") for k_ in self.LOG_FIELDS})

        save_policy(self.policy, self.run_dir / "last.pt", {"env": cfg["env"], "k": self.k})
        summary = {"best_val_objective": best_obj, "env_steps": env_steps, "episodes": episodes,
                   "train_time_s": time.perf_counter() - t_start, "n_params": n_params,
                   "environment": environment_info()}
        save_json(summary, self.run_dir / "train_summary.json")
        return summary
