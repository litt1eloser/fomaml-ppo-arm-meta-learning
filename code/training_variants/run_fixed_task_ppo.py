import copy
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import random
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple
from tqdm.auto import tqdm
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from sb3_triple_arm_env import SB3TripleArmEnv
from textbeta_sb3 import FIGURE_DIR, config


# ============================================================
# 1. Meta-task definition
# ============================================================

@dataclass
class MetaTaskConfig:
    seq: List[int]
    difficulty: int
    skip_prepare: bool
    reward_mode: str
    gate_mode: str
    strict_waiting: bool
    render: bool
    render_every: int

    obstacle_motion: str
    obstacle_axis: str
    obstacle_speed: float
    obstacle_amplitude: float
    obstacle_center: List[float]
    obstacle_radius: float
    obstacle_omega: float

    collect_handoff_points: bool = False
    mix_retreat_bootstrap: bool = False
    retreat_bootstrap_prob: float = 0.0
    retreat_only: bool = False

    def to_env_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MetaTaskSampler:
    """
    First-stage meta-task sampler:
    - fix high-level logic
    - only vary dynamic obstacle parameters
    """

    def __init__(self, split: str = "train", seed: int = 42):
        self.split = split
        self.rng = np.random.default_rng(seed)

    def _sample_common(self) -> Dict[str, Any]:
        return dict(
            seq=[0, 1, 2],
            difficulty=2,
            skip_prepare=True,
            reward_mode="current",
            gate_mode="off",
            strict_waiting=True,
            render=False,
            render_every=5,
            collect_handoff_points=False,
            mix_retreat_bootstrap=False,
            retreat_bootstrap_prob=0.0,
            retreat_only=False,
        )

    def _uniform_center(self, x_range: Tuple[float, float], y_range: Tuple[float, float]) -> List[float]:
        x = float(self.rng.uniform(*x_range))
        y = float(self.rng.uniform(*y_range))
        return [x, y, 0.0]

    def sample(self) -> MetaTaskConfig:
        common = self._sample_common()
        motion = self.rng.choice(["axis_x", "axis_y", "circle"])

        if self.split == "train":
            if motion in ("axis_x", "axis_y"):
                return MetaTaskConfig(
                    **common,
                    obstacle_motion=motion,
                    obstacle_axis="x" if motion == "axis_x" else "y",
                    obstacle_speed=float(self.rng.uniform(0.006, 0.014)),
                    obstacle_amplitude=float(self.rng.uniform(0.12, 0.22)),
                    obstacle_center=self._uniform_center((0.45, 0.75), (-0.10, 0.18)),
                    obstacle_radius=0.18,
                    obstacle_omega=0.08,
                )
            return MetaTaskConfig(
                **common,
                obstacle_motion="circle",
                obstacle_axis="y",
                obstacle_speed=0.01,
                obstacle_amplitude=0.18,
                obstacle_center=self._uniform_center((0.45, 0.70), (-0.05, 0.20)),
                obstacle_radius=float(self.rng.uniform(0.10, 0.20)),
                obstacle_omega=float(self.rng.uniform(0.05, 0.10)),
            )

        if self.split == "test_interp":
            if motion in ("axis_x", "axis_y"):
                return MetaTaskConfig(
                    **common,
                    obstacle_motion=motion,
                    obstacle_axis="x" if motion == "axis_x" else "y",
                    obstacle_speed=float(self.rng.choice([0.007, 0.009, 0.011, 0.013])),
                    obstacle_amplitude=float(self.rng.choice([0.14, 0.18, 0.21])),
                    obstacle_center=self._uniform_center((0.46, 0.74), (-0.08, 0.16)),
                    obstacle_radius=0.18,
                    obstacle_omega=0.08,
                )
            return MetaTaskConfig(
                **common,
                obstacle_motion="circle",
                obstacle_axis="y",
                obstacle_speed=0.01,
                obstacle_amplitude=0.18,
                obstacle_center=self._uniform_center((0.46, 0.69), (-0.04, 0.18)),
                obstacle_radius=float(self.rng.choice([0.12, 0.16, 0.19])),
                obstacle_omega=float(self.rng.choice([0.055, 0.070, 0.085, 0.095])),
            )

        # mild extrapolation
        if motion in ("axis_x", "axis_y"):
            return MetaTaskConfig(
                **common,
                obstacle_motion=motion,
                obstacle_axis="x" if motion == "axis_x" else "y",
                obstacle_speed=float(self.rng.uniform(0.014, 0.018)),
                obstacle_amplitude=float(self.rng.uniform(0.22, 0.26)),
                obstacle_center=self._uniform_center((0.35, 0.85), (-0.18, 0.28)),
                obstacle_radius=0.18,
                obstacle_omega=0.08,
            )
        return MetaTaskConfig(
            **common,
            obstacle_motion="circle",
            obstacle_axis="y",
            obstacle_speed=0.01,
            obstacle_amplitude=0.18,
            obstacle_center=self._uniform_center((0.35, 0.80), (-0.15, 0.28)),
            obstacle_radius=float(self.rng.uniform(0.20, 0.25)),
            obstacle_omega=float(self.rng.uniform(0.10, 0.13)),
        )


# ============================================================
# 2. Environment helpers
# ============================================================


def make_env_from_task(task: MetaTaskConfig, seed: Optional[int] = None, render: bool = False) -> SB3TripleArmEnv:
    task_dict = task.to_env_dict()
    if render:
        task_dict["render"] = True
        task_dict["render_every"] = 1
    env = SB3TripleArmEnv(task_config=task_dict)
    if seed is not None:
        env.reset(seed=seed)
    return env

def build_fixed_task() -> MetaTaskConfig:
    return MetaTaskConfig(
        seq=[0, 1, 2],
        difficulty=2,
        skip_prepare=True,
        reward_mode="current",
        gate_mode="off",
        strict_waiting=True,
        render=False,
        render_every=5,

        obstacle_motion="axis_y",
        obstacle_axis="y",
        obstacle_speed=0.01,
        obstacle_amplitude=0.18,
        obstacle_center=[0.46, -0.04, 0.0],
        obstacle_radius=0.23,
        obstacle_omega=0.12,

        collect_handoff_points=False,
        mix_retreat_bootstrap=False,
        retreat_bootstrap_prob=0.0,
        retreat_only=False,
    )


# ============================================================
# 3. Actor-Critic policy (minimal PPO-style base learner)
# ============================================================

class MLPActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes=(256, 256)):
        super().__init__()
        self.actor_body = self._build_mlp(obs_dim, hidden_sizes)
        self.critic_body = self._build_mlp(obs_dim, hidden_sizes)
        self.mu_head = nn.Linear(hidden_sizes[-1], act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))
        self.v_head = nn.Linear(hidden_sizes[-1], 1)

    @staticmethod
    def _build_mlp(in_dim: int, hidden_sizes: Tuple[int, ...]) -> nn.Sequential:
        layers: List[nn.Module] = []
        prev = in_dim
        for h in hidden_sizes:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        return nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor):
        actor_h = self.actor_body(obs)
        critic_h = self.critic_body(obs)
        mu = self.mu_head(actor_h)
        std = self.log_std.exp().expand_as(mu)
        value = self.v_head(critic_h).squeeze(-1)
        return mu, std, value

    def get_dist_value(self, obs: torch.Tensor):
        mu, std, value = self.forward(obs)
        dist = Normal(mu, std)
        return dist, value

    @staticmethod
    def squash_log_prob(dist: Normal, pre_tanh: torch.Tensor) -> torch.Tensor:
        action = torch.tanh(pre_tanh)
        log_prob = dist.log_prob(pre_tanh) - torch.log(1.0 - action.pow(2) + 1e-6)
        return log_prob.sum(-1)

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        dist, value = self.get_dist_value(obs)
        if deterministic:
            pre_tanh = dist.mean
        else:
            pre_tanh = dist.rsample()

        action = torch.tanh(pre_tanh)
        log_prob = self.squash_log_prob(dist, pre_tanh)
        entropy = dist.entropy().sum(-1)
        return action, pre_tanh, log_prob, entropy, value


# ============================================================
# 4. Rollout container and helpers
# ============================================================

@dataclass
class RolloutBatch:
    obs: torch.Tensor
    actions: torch.Tensor
    pre_tanh_actions: torch.Tensor
    old_log_probs: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    values: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    entropies: torch.Tensor
    episode_rewards: List[float]
    episode_infos: List[Dict[str, Any]]


@torch.no_grad()
def collect_rollout(
    policy: MLPActorCritic,
    env: SB3TripleArmEnv,
    device: torch.device,
    n_episodes: int = 2,
    deterministic: bool = False,
) -> RolloutBatch:
    obs_buf = []
    act_buf = []
    logp_buf = []
    rew_buf = []
    done_buf = []
    val_buf = []
    ent_buf = []
    ep_rewards = []
    ep_infos = []
    pre_tanh_buf = []

    for _ in range(n_episodes):
        obs_np, info = env.reset()
        terminated = False
        truncated = False
        ep_rew = 0.0
        last_info = info

        while not (terminated or truncated):
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
            action_t, pre_tanh_t, log_prob_t, entropy_t, value_t = policy.act(
                obs_t, deterministic=deterministic
            )

            action_np = action_t.squeeze(0).cpu().numpy()
            next_obs_np, reward, terminated, truncated, info = env.step(action_np)
            done = float(terminated or truncated)

            obs_buf.append(obs_t.squeeze(0).cpu())
            act_buf.append(action_t.squeeze(0).cpu())
            logp_buf.append(log_prob_t.squeeze(0).cpu())
            pre_tanh_buf.append(pre_tanh_t.squeeze(0).cpu())
            rew_buf.append(torch.tensor(float(reward), dtype=torch.float32))
            done_buf.append(torch.tensor(done, dtype=torch.float32))
            val_buf.append(value_t.squeeze(0).cpu())
            ent_buf.append(entropy_t.squeeze(0).cpu())

            ep_rew += float(reward)
            obs_np = next_obs_np
            last_info = info

        ep_rewards.append(ep_rew)
        ep_infos.append(last_info)

    obs = torch.stack(obs_buf).to(device)
    actions = torch.stack(act_buf).to(device)
    old_log_probs = torch.stack(logp_buf).to(device)
    rewards = torch.stack(rew_buf).to(device)
    dones = torch.stack(done_buf).to(device)
    values = torch.stack(val_buf).to(device)
    entropies = torch.stack(ent_buf).to(device)
    pre_tanh_actions = torch.stack(pre_tanh_buf).to(device)

    returns, advantages = compute_gae(
        rewards=rewards,
        values=values,
        dones=dones,
        gamma=0.99,
        gae_lambda=0.95,
    )

    return RolloutBatch(
        obs=obs,
        actions=actions,
        pre_tanh_actions=pre_tanh_actions,
        old_log_probs=old_log_probs,
        rewards=rewards,
        dones=dones,
        values=values,
        returns=returns,
        advantages=advantages,
        entropies=entropies,
        episode_rewards=ep_rewards,
        episode_infos=ep_infos,
    )


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    advantages = torch.zeros_like(rewards)
    last_adv = 0.0
    next_value = 0.0

    for t in reversed(range(len(rewards))):
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        last_adv = delta + gamma * gae_lambda * nonterminal * last_adv
        advantages[t] = last_adv
        next_value = values[t]

    returns = advantages + values
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    return returns, advantages


# ============================================================
# 5. PPO-style losses
# ============================================================

@dataclass
class PPOConfig:
    clip_range: float = 0.2
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

    inner_lr: float = 1e-4
    outer_lr: float = 1e-4

    inner_epochs: int = 3
    support_episodes: int = 4
    query_episodes: int = 4

    meta_batch_size: int = 5
    meta_iters: int = 200
    eval_every: int = 10

    # Standard FOMAML baseline: no extra entropy regularization
    support_entropy_coef: float = 0.0
    query_entropy_coef: float = 0.0

@dataclass
class FixedTaskPPOConfig:
    clip_range: float = 0.2
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

    lr: float = 1e-4
    update_epochs: int = 10
    minibatch_size: int = 256

    rollout_episodes: int = 8
    train_iters: int = 200
    eval_every: int = 10

    entropy_coef: float = 0.0

def compute_ppo_loss(
    policy: MLPActorCritic,
    batch: RolloutBatch,
    clip_range: float,
    vf_coef: float,
    extra_entropy_coef: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    dist, new_values = policy.get_dist_value(batch.obs)
    new_log_probs = policy.squash_log_prob(dist, batch.pre_tanh_actions)
    entropy = dist.entropy().sum(-1).mean()

    ratio = (new_log_probs - batch.old_log_probs).exp()
    unclipped = ratio * batch.advantages
    clipped = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range) * batch.advantages
    policy_loss = -torch.min(unclipped, clipped).mean()

    value_loss = F.mse_loss(new_values, batch.returns)
    loss = policy_loss + vf_coef * value_loss - extra_entropy_coef * entropy

    info = {
        "policy_loss": float(policy_loss.detach().cpu()),
        "value_loss": float(value_loss.detach().cpu()),
        "entropy": float(entropy.detach().cpu()),
        "total_loss": float(loss.detach().cpu()),

        "ratio_mean": float(ratio.mean().detach().cpu()),
        "ratio_min": float(ratio.min().detach().cpu()),
        "ratio_max": float(ratio.max().detach().cpu()),

        "adv_mean": float(batch.advantages.mean().detach().cpu()),
        "adv_std": float(batch.advantages.std().detach().cpu()),
        "adv_min": float(batch.advantages.min().detach().cpu()),
        "adv_max": float(batch.advantages.max().detach().cpu()),
    }

    return loss, info

def slice_rollout_batch(batch: RolloutBatch, idx: np.ndarray) -> RolloutBatch:
    idx_t = torch.as_tensor(idx, dtype=torch.long, device=batch.obs.device)
    return RolloutBatch(
        obs=batch.obs[idx_t],
        actions=batch.actions[idx_t],
        pre_tanh_actions=batch.pre_tanh_actions[idx_t],
        old_log_probs=batch.old_log_probs[idx_t],
        rewards=batch.rewards[idx_t],
        dones=batch.dones[idx_t],
        values=batch.values[idx_t],
        returns=batch.returns[idx_t],
        advantages=batch.advantages[idx_t],
        entropies=batch.entropies[idx_t],
        episode_rewards=batch.episode_rewards,
        episode_infos=batch.episode_infos,
    )

def ppo_update(
    policy: MLPActorCritic,
    optimizer: torch.optim.Optimizer,
    batch: RolloutBatch,
    ppo_cfg: FixedTaskPPOConfig,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    n = batch.obs.shape[0]
    mb = min(ppo_cfg.minibatch_size, n)

    all_infos = []
    last_loss = None

    for _ in range(ppo_cfg.update_epochs):
        perm = np.random.permutation(n)

        for start in range(0, n, mb):
            idx = perm[start:start + mb]
            mini_batch = slice_rollout_batch(batch, idx)

            optimizer.zero_grad()
            loss, info = compute_ppo_loss(
                policy,
                mini_batch,
                clip_range=ppo_cfg.clip_range,
                vf_coef=ppo_cfg.vf_coef,
                extra_entropy_coef=ppo_cfg.entropy_coef,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), ppo_cfg.max_grad_norm)
            optimizer.step()

            last_loss = loss.detach()
            all_infos.append(info)

    mean_info = {
        k: float(np.mean([x[k] for x in all_infos]))
        for k in all_infos[0].keys()
    }
    return last_loss, mean_info

# ============================================================
# 6. FOMAML helpers
# ============================================================


def clone_policy(policy: MLPActorCritic) -> MLPActorCritic:
    return copy.deepcopy(policy)


def inner_adapt(
    meta_policy: MLPActorCritic,
    support_batch: RolloutBatch,
    ppo_cfg: PPOConfig,
    device: torch.device,
) -> Tuple[MLPActorCritic, Dict[str, float]]:
    """
    Standard FOMAML inner update baseline.
    No extra support entropy regularization in this run.
    """
    task_policy = clone_policy(meta_policy).to(device)
    optimizer = torch.optim.Adam(task_policy.parameters(), lr=ppo_cfg.inner_lr)

    last_info = {}
    for _ in range(ppo_cfg.inner_epochs):
        optimizer.zero_grad()
        loss, info = compute_ppo_loss(
            task_policy,
            support_batch,
            clip_range=ppo_cfg.clip_range,
            vf_coef=ppo_cfg.vf_coef,
            extra_entropy_coef=ppo_cfg.support_entropy_coef,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(task_policy.parameters(), ppo_cfg.max_grad_norm)
        optimizer.step()
        last_info = info

    return task_policy, last_info


def compute_query_objective(
    adapted_policy: MLPActorCritic,
    query_batch: RolloutBatch,
    ppo_cfg: PPOConfig,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    return compute_ppo_loss(
        adapted_policy,
        query_batch,
        clip_range=ppo_cfg.clip_range,
        vf_coef=ppo_cfg.vf_coef,
        extra_entropy_coef=ppo_cfg.query_entropy_coef,
    )


# ============================================================
# 7. Evaluation and visualization helpers
# ============================================================

@torch.no_grad()
def run_eval_episode(
    policy: MLPActorCritic,
    env: SB3TripleArmEnv,
    device: torch.device,
    deterministic: bool = True,
    save_traj: bool = False,
):
    obs, info = env.reset()
    terminated = False
    truncated = False
    ep_reward = 0.0
    trajs = None
    min_goal_dist = float("inf")

    if save_traj:
        trajs = [[env.base_env.arm_positions[i, :2].copy()] for i in range(3)]

    last_info = info
    while not (terminated or truncated):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        action_t = policy.act(obs_t, deterministic=deterministic)[0]
        action_np = action_t.squeeze(0).cpu().numpy()
        obs, reward, terminated, truncated, info = env.step(action_np)
        ep_reward += float(reward)
        last_info = info
        base_env = env.base_env
        active_arm, active_goal, goal_mode = base_env._get_active_goal()
        if active_arm is not None and active_goal is not None:
            curr_goal_dist = float(np.linalg.norm(base_env.arm_positions[active_arm] - active_goal))
            min_goal_dist = min(min_goal_dist, curr_goal_dist)

        if save_traj:
            for i in range(3):
                trajs[i].append(env.base_env.arm_positions[i, :2].copy())

    base_env = env.base_env
    success = bool(last_info.get("success_terminal", False) or base_env.sequence_idx >= len(base_env.task_sequence))
    collision = bool(last_info.get("is_collision", False))

    if min_goal_dist == float("inf"):
        min_goal_dist = float(np.min(base_env.distances))


    result = {
        "reward": ep_reward,
        "success": success,
        "collision": collision,
        "truncation": bool(truncated),
        "min_goal_dist": float(min_goal_dist),
        "info": last_info,
        "trajs": trajs,
    }

    return result


def evaluate_meta_policy(
    policy: MLPActorCritic,
    sampler: MetaTaskSampler,
    ppo_cfg: PPOConfig,
    device: torch.device,
    n_tasks: int = 10,
    adaptation_steps: int = 1,
) -> Dict[str, float]:
    rewards_0 = []
    rewards_k = []
    success_0 = []
    success_k = []
    collision_0 = []
    collision_k = []
    truncation_0 = []
    truncation_k = []
    min_goal_dist_0 = []
    min_goal_dist_k = []
    delta_rewards = []
    delta_success = []

    for idx in range(n_tasks):
        task = sampler.sample()

        env0 = make_env_from_task(task, seed=1000 + idx)
        result0 = run_eval_episode(policy, env0, device=device, deterministic=True, save_traj=False)
        rewards_0.append(result0["reward"])
        success_0.append(float(result0["success"]))
        collision_0.append(float(result0["collision"]))
        truncation_0.append(float(result0["truncation"]))
        min_goal_dist_0.append(float(result0["min_goal_dist"]))
        env0.close()

        adapted = clone_policy(policy).to(device)
        for step in range(adaptation_steps):
            env_support = make_env_from_task(task, seed=2000 + idx * 10 + step)
            support_batch = collect_rollout(adapted, env_support, device=device, n_episodes=ppo_cfg.support_episodes)
            adapted, _ = inner_adapt(adapted, support_batch, ppo_cfg, device)
            env_support.close()

        envk = make_env_from_task(task, seed=3000 + idx)
        resultk = run_eval_episode(adapted, envk, device=device, deterministic=True, save_traj=False)
        rewards_k.append(resultk["reward"])
        success_k.append(float(resultk["success"]))
        collision_k.append(float(resultk["collision"]))
        truncation_k.append(float(resultk["truncation"]))
        min_goal_dist_k.append(float(resultk["min_goal_dist"]))
        envk.close()

        delta_rewards.append(resultk["reward"] - result0["reward"])
        delta_success.append(float(resultk["success"]) - float(result0["success"]))

    return {
        "avg_reward_0step": float(np.mean(rewards_0)) if rewards_0 else 0.0,
        "avg_reward_1step": float(np.mean(rewards_k)) if rewards_k else 0.0,
        "success_rate_0step": float(np.mean(success_0)) if success_0 else 0.0,
        "success_rate_1step": float(np.mean(success_k)) if success_k else 0.0,
        "collision_rate_0step": float(np.mean(collision_0)) if collision_0 else 0.0,
        "collision_rate_1step": float(np.mean(collision_k)) if collision_k else 0.0,
        "delta_reward": float(np.mean(delta_rewards)) if delta_rewards else 0.0,
        "delta_success": float(np.mean(delta_success)) if delta_success else 0.0,
        "truncation_rate_0step": float(np.mean(truncation_0)) if truncation_0 else 0.0,
        "truncation_rate_1step": float(np.mean(truncation_k)) if truncation_k else 0.0,
        "min_goal_dist_0step": float(np.mean(min_goal_dist_0)) if min_goal_dist_0 else np.nan,
        "min_goal_dist_1step": float(np.mean(min_goal_dist_k)) if min_goal_dist_k else np.nan,

    }

def evaluate_fixed_task_policy(
    policy: MLPActorCritic,
    task: MetaTaskConfig,
    device: torch.device,
    n_eval_episodes: int = 10,
) -> Dict[str, float]:
    rewards = []
    success = []
    collision = []
    truncation = []
    min_goal_dist = []

    for ep_idx in range(n_eval_episodes):
        env = make_env_from_task(task, seed=1000 + ep_idx)
        result = run_eval_episode(
            policy,
            env,
            device=device,
            deterministic=True,
            save_traj=False,
        )
        env.close()

        rewards.append(result["reward"])
        success.append(float(result["success"]))
        collision.append(float(result["collision"]))
        truncation.append(float(result["truncation"]))
        min_goal_dist.append(float(result["min_goal_dist"]))

    return {
        "avg_reward": float(np.mean(rewards)) if rewards else 0.0,
        "success_rate": float(np.mean(success)) if success else 0.0,
        "collision_rate": float(np.mean(collision)) if collision else 0.0,
        "truncation_rate": float(np.mean(truncation)) if truncation else 0.0,
        "min_goal_dist": float(np.mean(min_goal_dist)) if min_goal_dist else np.nan,
    }

def save_history_npz(history: List[Dict[str, Any]], save_dir: str, prefix: str = "fixed_task_ppo"):
    def maybe_get_nested(logs, key1, key2=None, default=np.nan):
        vals = []
        for item in logs:
            if key2 is None:
                vals.append(item.get(key1, default))
            else:
                vals.append(item.get(key1, {}).get(key2, default))
        return np.asarray(vals, dtype=np.float32)

    os.makedirs(save_dir, exist_ok=True)
    np.savez(
        os.path.join(save_dir, f"{prefix}_histories.npz"),

        # training-level logs
        ppo_loss=maybe_get_nested(history, "ppo_loss"),
        avg_train_reward=maybe_get_nested(history, "avg_train_reward"),

        ratio_mean=maybe_get_nested(history, "ratio_mean"),
        ratio_min=maybe_get_nested(history, "ratio_min"),
        ratio_max=maybe_get_nested(history, "ratio_max"),

        adv_mean=maybe_get_nested(history, "adv_mean"),
        adv_std=maybe_get_nested(history, "adv_std"),
        adv_min=maybe_get_nested(history, "adv_min"),
        adv_max=maybe_get_nested(history, "adv_max"),

        # fixed-task eval logs
        eval_reward=maybe_get_nested(history, "eval", "avg_reward"),
        eval_success=maybe_get_nested(history, "eval", "success_rate"),
        eval_collision=maybe_get_nested(history, "eval", "collision_rate"),
        eval_truncation=maybe_get_nested(history, "eval", "truncation_rate"),
        eval_min_goal_dist=maybe_get_nested(history, "eval", "min_goal_dist"),
    )

def plot_fixed_task_ppo_panels(history: List[Dict[str, Any]], save_dir: str, prefix: str = "fixed_task_ppo"):
    os.makedirs(save_dir, exist_ok=True)

    train_x = np.arange(len(history))
    eval_points = [i for i, h in enumerate(history) if "eval" in h]

    # panel 1: ppo loss and train reward
    fig1 = plt.figure(figsize=(8, 5), dpi=220)
    plt.plot(train_x, [h.get("ppo_loss", np.nan) for h in history], label="ppo_loss")
    plt.plot(train_x, [h.get("avg_train_reward", np.nan) for h in history], label="avg_train_reward")
    plt.xlabel("Train Iter")
    plt.title("Fixed-Task PPO: Loss / Train Reward")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig1.savefig(os.path.join(save_dir, f"{prefix}_panel1_loss_reward.png"), dpi=220)
    plt.close(fig1)

    # panel 2: eval success / collision / truncation
    fig2 = plt.figure(figsize=(8, 5), dpi=220)
    plt.plot(eval_points, [history[i]["eval"]["success_rate"] for i in eval_points], label="eval_success")
    plt.plot(eval_points, [history[i]["eval"]["collision_rate"] for i in eval_points], label="eval_collision")
    plt.plot(eval_points, [history[i]["eval"]["truncation_rate"] for i in eval_points], label="eval_truncation")
    plt.xlabel("Train Iter")
    plt.ylabel("Rate")
    plt.ylim(0.0, 1.05)
    plt.title("Fixed-Task PPO: Eval Success / Collision / Truncation")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig2.savefig(os.path.join(save_dir, f"{prefix}_panel2_eval_rates.png"), dpi=220)
    plt.close(fig2)

    # panel 3: eval reward + min_goal_dist (split axes)
    fig3, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), dpi=220, sharex=True)

    eval_reward = [history[i]["eval"]["avg_reward"] for i in eval_points]
    eval_goal_dist = [history[i]["eval"]["min_goal_dist"] for i in eval_points]

    ax1.plot(eval_points, eval_reward, label="eval_reward")
    ax1.set_ylabel("Reward")
    ax1.set_title("Fixed-Task PPO: Eval Reward")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(eval_points, eval_goal_dist, label="eval_min_goal_dist")
    ax2.set_xlabel("Train Iter")
    ax2.set_ylabel("Distance")
    ax2.set_title("Fixed-Task PPO: Eval Min Goal Distance")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    fig3.savefig(
        os.path.join(save_dir, f"{prefix}_panel3_eval_reward_goaldist.png"),
        dpi=220,
    )
    plt.close(fig3)

    # panel 4: ratio stats
    fig4 = plt.figure(figsize=(8, 5), dpi=220)
    plt.plot(train_x, [h.get("ratio_mean", np.nan) for h in history], label="ratio_mean")
    plt.plot(train_x, [h.get("ratio_max", np.nan) for h in history], label="ratio_max")
    plt.plot(train_x, [h.get("ratio_min", np.nan) for h in history], label="ratio_min")
    plt.xlabel("Train Iter")
    plt.title("Fixed-Task PPO: Ratio Statistics")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig4.savefig(os.path.join(save_dir, f"{prefix}_panel4_ratio_stats.png"), dpi=220)
    plt.close(fig4)

    # panel 5: advantage stats
    fig5 = plt.figure(figsize=(8, 5), dpi=220)
    plt.plot(train_x, [h.get("adv_std", np.nan) for h in history], label="adv_std")
    plt.plot(train_x, [h.get("adv_max", np.nan) for h in history], label="adv_max")
    plt.plot(train_x, [h.get("adv_min", np.nan) for h in history], label="adv_min")
    plt.xlabel("Train Iter")
    plt.title("Fixed-Task PPO: Advantage Statistics")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig5.savefig(os.path.join(save_dir, f"{prefix}_panel5_adv_stats.png"), dpi=220)
    plt.close(fig5)

def save_fixed_task_trajectory_figure(
    policy: MLPActorCritic,
    task: MetaTaskConfig,
    device: torch.device,
    save_path: str,
    seed: int = 1234,
):
    env = make_env_from_task(task, seed=seed)
    result = run_eval_episode(policy, env, device=device, deterministic=True, save_traj=True)

    obs_circle_center = env.base_env.obs_pos.copy()
    obs_circle_radius = float(env.base_env.obs_radius)
    start_positions = env.base_env.start_positions.copy() if getattr(env.base_env, "start_positions", None) is not None else None
    env.close()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig = plt.figure(figsize=(6, 6), dpi=220)
    ax = plt.gca()
    ax.set_aspect("equal", adjustable="box")

    for i in range(3):
        traj = np.asarray(result["trajs"][i], dtype=np.float32)
        ax.plot(traj[:, 0], traj[:, 1], label=f"arm{i}")
        ax.scatter(traj[0, 0], traj[0, 1], marker="o", s=30)
        ax.scatter(traj[-1, 0], traj[-1, 1], marker="x", s=40)

    ax.scatter([0.0], [0.0], marker="x", s=80)
    target_circle = plt.Circle((0.0, 0.0), float(config.TARGET_THRESHOLD), fill=False, linestyle="--")
    ax.add_patch(target_circle)

    obs_circle = plt.Circle((float(obs_circle_center[0]), float(obs_circle_center[1])), obs_circle_radius, fill=False)
    ax.add_patch(obs_circle)

    if start_positions is not None:
        for i in range(3):
            ax.scatter(start_positions[i, 0], start_positions[i, 1], marker="s", s=20)

    ax.set_title(
        f"Fixed-Task PPO Trajectory\n"
        f"reward={result['reward']:.2f}, success={result['success']}, "
        f"collision={result['collision']}, trunc={result['truncation']}\n"
        f"min_goal_dist={result['min_goal_dist']:.3f}"
    )
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.6, 1.6)
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close(fig)


def plot_standard_fomaml_panels(history: List[Dict[str, Any]], save_dir: str, prefix: str = "standard_fomaml"):
    os.makedirs(save_dir, exist_ok=True)

    meta_x = np.arange(len(history))
    eval_points = [i for i, h in enumerate(history) if "interp" in h and "extrap" in h]

    # panel 1: meta / support / query losses
    fig1 = plt.figure(figsize=(8, 5), dpi=220)
    plt.plot(meta_x, [h.get("meta_loss", np.nan) for h in history], label="meta_loss")
    plt.plot(meta_x, [h.get("support_loss_mean", np.nan) for h in history], label="support_loss_mean")
    plt.plot(meta_x, [h.get("query_loss_mean", np.nan) for h in history], label="query_loss_mean")
    plt.xlabel("Meta Iter")
    plt.ylabel("Loss")
    plt.title("Standard FOMAML: Training Losses")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig1.savefig(os.path.join(save_dir, f"{prefix}_panel1_losses.png"), dpi=220)
    plt.close(fig1)

    # panel 2: interpolation reward 0 vs 1 step
    fig2 = plt.figure(figsize=(8, 5), dpi=220)
    plt.plot(eval_points, [history[i]["interp"]["avg_reward_0step"] for i in eval_points], label="interp_reward_0step")
    plt.plot(eval_points, [history[i]["interp"]["avg_reward_1step"] for i in eval_points], label="interp_reward_1step")
    plt.xlabel("Meta Iter")
    plt.ylabel("Reward")
    plt.title("Interpolation: Reward 0-step vs 1-step")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig2.savefig(os.path.join(save_dir, f"{prefix}_panel2_interp_reward.png"), dpi=220)
    plt.close(fig2)

    # panel 3: interpolation success / collision 0 vs 1 step
    fig3 = plt.figure(figsize=(8, 5), dpi=220)
    plt.plot(eval_points, [history[i]["interp"]["success_rate_0step"] for i in eval_points], label="interp_success_0step")
    plt.plot(eval_points, [history[i]["interp"]["success_rate_1step"] for i in eval_points], label="interp_success_1step")
    plt.plot(eval_points, [history[i]["interp"]["collision_rate_0step"] for i in eval_points], label="interp_collision_0step")
    plt.plot(eval_points, [history[i]["interp"]["collision_rate_1step"] for i in eval_points], label="interp_collision_1step")
    plt.xlabel("Meta Iter")
    plt.ylabel("Rate")
    plt.ylim(0.0, 1.05)
    plt.title("Interpolation: Success / Collision 0-step vs 1-step")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig3.savefig(os.path.join(save_dir, f"{prefix}_panel3_interp_rates.png"), dpi=220)
    plt.close(fig3)

    # panel 4: extrapolation reward / delta reward
    fig4 = plt.figure(figsize=(8, 5), dpi=220)
    plt.plot(eval_points, [history[i]["extrap"]["avg_reward_0step"] for i in eval_points], label="extrap_reward_0step")
    plt.plot(eval_points, [history[i]["extrap"]["avg_reward_1step"] for i in eval_points], label="extrap_reward_1step")
    plt.plot(eval_points, [history[i]["extrap"]["delta_reward"] for i in eval_points], label="extrap_delta_reward")
    plt.xlabel("Meta Iter")
    plt.ylabel("Reward")
    plt.title("Extrapolation: Reward and Delta Reward")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig4.savefig(os.path.join(save_dir, f"{prefix}_panel4_extrap_reward.png"), dpi=220)
    plt.close(fig4)

    # panel 5: delta success / delta reward
    fig5 = plt.figure(figsize=(8, 5), dpi=220)
    plt.plot(eval_points, [history[i]["interp"]["delta_reward"] for i in eval_points], label="interp_delta_reward")
    plt.plot(eval_points, [history[i]["interp"]["delta_success"] for i in eval_points], label="interp_delta_success")
    plt.plot(eval_points, [history[i]["extrap"]["delta_reward"] for i in eval_points], label="extrap_delta_reward")
    plt.plot(eval_points, [history[i]["extrap"]["delta_success"] for i in eval_points], label="extrap_delta_success")
    plt.xlabel("Meta Iter")
    plt.title("Adaptation Gain: Delta Reward / Delta Success")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig5.savefig(os.path.join(save_dir, f"{prefix}_panel5_delta_metrics.png"), dpi=220)
    plt.close(fig5)

    fig6 = plt.figure(figsize=(8, 5), dpi=220)
    plt.plot(eval_points, [history[i]["interp"]["truncation_rate_0step"] for i in eval_points], label="interp_trunc_0step")
    plt.plot(eval_points, [history[i]["interp"]["truncation_rate_1step"] for i in eval_points], label="interp_trunc_1step")
    plt.plot(eval_points, [history[i]["interp"]["min_goal_dist_0step"] for i in eval_points], label="interp_min_goal_dist_0step")
    plt.plot(eval_points, [history[i]["interp"]["min_goal_dist_1step"] for i in eval_points], label="interp_min_goal_dist_1step")
    plt.xlabel("Meta Iter")
    plt.title("Debug Metrics: Truncation / Min Goal Distance")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig6.savefig(os.path.join(save_dir, f"{prefix}_panel6_debug_task_metrics.png"), dpi=220)
    plt.close(fig6)

    fig7 = plt.figure(figsize=(8, 5), dpi=220)
    plt.plot(meta_x, [h.get("support_ratio_mean", np.nan) for h in history], label="support_ratio_mean")
    plt.plot(meta_x, [h.get("query_ratio_mean", np.nan) for h in history], label="query_ratio_mean")
    plt.plot(meta_x, [h.get("support_adv_std", np.nan) for h in history], label="support_adv_std")
    plt.plot(meta_x, [h.get("query_adv_std", np.nan) for h in history], label="query_adv_std")
    plt.xlabel("Meta Iter")
    plt.title("Debug Metrics: Ratio / Advantage")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig7.savefig(os.path.join(save_dir, f"{prefix}_panel7_debug_ppo_metrics.png"), dpi=220)
    plt.close(fig7)


def save_adaptation_trajectory_figure(
    policy: MLPActorCritic,
    sampler: MetaTaskSampler,
    ppo_cfg: PPOConfig,
    device: torch.device,
    save_path: str,
    seed: int = 1234,
):
    """
    Save one task's 0-step vs 1-step adaptation trajectories for qualitative inspection.
    """
    task = sampler.sample()

    env0 = make_env_from_task(task, seed=seed)
    result0 = run_eval_episode(policy, env0, device=device, deterministic=True, save_traj=True)
    obs_circle_center = env0.base_env.obs_pos.copy()
    obs_circle_radius = float(env0.base_env.obs_radius)
    start_positions = env0.base_env.start_positions.copy() if getattr(env0.base_env, "start_positions", None) is not None else None
    env0.close()

    adapted = clone_policy(policy).to(device)
    env_support = make_env_from_task(task, seed=seed + 1)
    support_batch = collect_rollout(adapted, env_support, device=device, n_episodes=ppo_cfg.support_episodes)
    adapted, _ = inner_adapt(adapted, support_batch, ppo_cfg, device)
    env_support.close()

    env1 = make_env_from_task(task, seed=seed + 2)
    result1 = run_eval_episode(adapted, env1, device=device, deterministic=True, save_traj=True)
    env1.close()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig = plt.figure(figsize=(12, 5), dpi=220)

    for panel_idx, (title, result) in enumerate([
        ("0-step (before adaptation)", result0),
        ("1-step (after adaptation)", result1),
    ]):
        ax = plt.subplot(1, 2, panel_idx + 1)
        ax.set_aspect("equal", adjustable="box")
        for i in range(3):
            traj = np.asarray(result["trajs"][i], dtype=np.float32)
            ax.plot(traj[:, 0], traj[:, 1], label=f"arm{i}")
            ax.scatter(traj[0, 0], traj[0, 1], marker="o", s=30)
            ax.scatter(traj[-1, 0], traj[-1, 1], marker="x", s=40)

        ax.scatter([0.0], [0.0], marker="x", s=80)
        target_circle = plt.Circle((0.0, 0.0), float(config.TARGET_THRESHOLD), fill=False, linestyle="--")
        ax.add_patch(target_circle)

        obs_circle = plt.Circle((float(obs_circle_center[0]), float(obs_circle_center[1])), obs_circle_radius, fill=False)
        ax.add_patch(obs_circle)

        if start_positions is not None:
            for i in range(3):
                ax.scatter(start_positions[i, 0], start_positions[i, 1], marker="s", s=20)

        ax.set_title(f"{title}\nreward={result['reward']:.2f}, success={result['success']}, collision={result['collision']}")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.6, 1.6)
        ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close(fig)


# ============================================================
# 8. Main meta-training loop
# ============================================================


def run_fomaml_ppo_experiment(
    save_dir: Optional[str] = None,
    seed: int = 42,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    device = torch.device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if save_dir is None:
        save_dir = os.path.join(FIGURE_DIR, "standard_fomaml_baseline")
    os.makedirs(save_dir, exist_ok=True)

    warmup_task = MetaTaskSampler(split="train", seed=seed).sample()
    warmup_env = make_env_from_task(warmup_task, seed=seed)
    obs, _ = warmup_env.reset(seed=seed)
    obs_dim = int(np.asarray(obs).shape[0])
    act_dim = int(warmup_env.action_space.shape[0])
    warmup_env.close()

    meta_policy = MLPActorCritic(obs_dim=obs_dim, act_dim=act_dim).to(device)
    meta_optimizer = torch.optim.Adam(meta_policy.parameters(), lr=1e-4)
    ppo_cfg = PPOConfig()

    train_sampler = MetaTaskSampler(split="train", seed=seed + 1)
    test_interp_sampler = MetaTaskSampler(split="test_interp", seed=seed + 2)
    test_extrap_sampler = MetaTaskSampler(split="test_extrap", seed=seed + 3)

    history: List[Dict[str, Any]] = []

    progress_bar = tqdm(
        range(1, ppo_cfg.meta_iters + 1),
        desc="Standard FOMAML",
        total=ppo_cfg.meta_iters,
        dynamic_ncols=True,
    )

    for meta_iter in progress_bar:
        meta_optimizer.zero_grad()
        meta_losses = []
        iter_log: Dict[str, Any] = {"meta_iter": meta_iter}
        support_loss_logs = []
        query_loss_logs = []

        for task_idx in range(ppo_cfg.meta_batch_size):
            task = train_sampler.sample()

            support_env = make_env_from_task(task, seed=seed + meta_iter * 100 + task_idx)
            query_env = make_env_from_task(task, seed=seed + meta_iter * 1000 + task_idx)

            support_batch = collect_rollout(
                meta_policy,
                support_env,
                device=device,
                n_episodes=ppo_cfg.support_episodes,
                deterministic=False,
            )

            adapted_policy, support_info = inner_adapt(meta_policy, support_batch, ppo_cfg, device)
            support_loss_logs.append(support_info)

            query_batch = collect_rollout(
                adapted_policy,
                query_env,
                device=device,
                n_episodes=ppo_cfg.query_episodes,
                deterministic=False,
            )

            query_loss, query_info = compute_query_objective(adapted_policy, query_batch, ppo_cfg)
            query_loss_logs.append(query_info)
            meta_losses.append(query_loss)

            support_env.close()
            query_env.close()

        meta_loss = torch.stack(meta_losses).mean()
        meta_loss.backward()
        torch.nn.utils.clip_grad_norm_(meta_policy.parameters(), ppo_cfg.max_grad_norm)
        meta_optimizer.step()

        iter_log["meta_loss"] = float(meta_loss.detach().cpu())
        iter_log["support_loss_mean"] = float(np.mean([x["total_loss"] for x in support_loss_logs]))
        iter_log["query_loss_mean"] = float(np.mean([x["total_loss"] for x in query_loss_logs]))
        iter_log["support_ratio_mean"] = float(np.mean([x["ratio_mean"] for x in support_loss_logs]))
        iter_log["support_ratio_min"] = float(np.mean([x["ratio_min"] for x in support_loss_logs]))
        iter_log["support_ratio_max"] = float(np.mean([x["ratio_max"] for x in support_loss_logs]))

        iter_log["query_ratio_mean"] = float(np.mean([x["ratio_mean"] for x in query_loss_logs]))
        iter_log["query_ratio_min"] = float(np.mean([x["ratio_min"] for x in query_loss_logs]))
        iter_log["query_ratio_max"] = float(np.mean([x["ratio_max"] for x in query_loss_logs]))

        iter_log["support_adv_mean"] = float(np.mean([x["adv_mean"] for x in support_loss_logs]))
        iter_log["support_adv_std"] = float(np.mean([x["adv_std"] for x in support_loss_logs]))
        iter_log["support_adv_min"] = float(np.mean([x["adv_min"] for x in support_loss_logs]))
        iter_log["support_adv_max"] = float(np.mean([x["adv_max"] for x in support_loss_logs]))

        iter_log["query_adv_mean"] = float(np.mean([x["adv_mean"] for x in query_loss_logs]))
        iter_log["query_adv_std"] = float(np.mean([x["adv_std"] for x in query_loss_logs]))
        iter_log["query_adv_min"] = float(np.mean([x["adv_min"] for x in query_loss_logs]))
        iter_log["query_adv_max"] = float(np.mean([x["adv_max"] for x in query_loss_logs]))


        progress_bar.set_postfix(
            meta=f"{iter_log['meta_loss']:.4f}",
            sup=f"{iter_log['support_loss_mean']:.4f}",
            qry=f"{iter_log['query_loss_mean']:.4f}",
        )



        if meta_iter % ppo_cfg.eval_every == 0:
            interp_result = evaluate_meta_policy(
                meta_policy,
                sampler=test_interp_sampler,
                ppo_cfg=ppo_cfg,
                device=device,
                n_tasks=10,
                adaptation_steps=1,
            )
            extrap_result = evaluate_meta_policy(
                meta_policy,
                sampler=test_extrap_sampler,
                ppo_cfg=ppo_cfg,
                device=device,
                n_tasks=10,
                adaptation_steps=1,
            )
            iter_log["interp"] = interp_result
            iter_log["extrap"] = extrap_result
            print(
                f"[meta_iter={meta_iter}] standard_fomaml | "
                f"meta_loss={iter_log['meta_loss']:.4f} | "
                f"interp reward 0->1 = {interp_result['avg_reward_0step']:.2f}->{interp_result['avg_reward_1step']:.2f} | "
                f"interp success 0->1 = {interp_result['success_rate_0step']:.3f}->{interp_result['success_rate_1step']:.3f}"
            )
        else:
            print(
                f"[meta_iter={meta_iter}] standard_fomaml | "
                f"meta_loss={iter_log['meta_loss']:.4f} | "
                f"support={iter_log['support_loss_mean']:.4f} | query={iter_log['query_loss_mean']:.4f}"
            )

        history.append(iter_log)

        if meta_iter % 20 == 0:
            ckpt_path = os.path.join(save_dir, f"meta_policy_iter_{meta_iter}.pt")
            torch.save(
                {
                    "meta_iter": meta_iter,
                    "model_state_dict": meta_policy.state_dict(),
                    "optimizer_state_dict": meta_optimizer.state_dict(),
                    "history": history,
                    "ppo_cfg": asdict(ppo_cfg),
                },
                ckpt_path,
            )

    progress_bar.close()
    save_history_npz(history, save_dir, prefix="standard_fomaml")
    plot_standard_fomaml_panels(history, save_dir, prefix="standard_fomaml")
    save_adaptation_trajectory_figure(
        meta_policy,
        sampler=test_interp_sampler,
        ppo_cfg=ppo_cfg,
        device=device,
        save_path=os.path.join(save_dir, "standard_fomaml_adaptation_traj.png"),
        seed=seed + 999,
    )

    final_path = os.path.join(save_dir, "meta_policy_final.pt")
    torch.save(
        {
            "model_state_dict": meta_policy.state_dict(),
            "optimizer_state_dict": meta_optimizer.state_dict(),
            "history": history,
            "ppo_cfg": asdict(ppo_cfg),
        },
        final_path,
    )

    return meta_policy, history, save_dir

def run_fixed_task_ppo_experiment(
    save_dir: Optional[str] = None,
    seed: int = 42,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    device = torch.device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if save_dir is None:
        save_dir = os.path.join(FIGURE_DIR, "fixed_task_ppo_sanity")
    os.makedirs(save_dir, exist_ok=True)

    fixed_task = build_fixed_task()

    warmup_env = make_env_from_task(fixed_task, seed=seed)
    obs, _ = warmup_env.reset(seed=seed)
    obs_dim = int(np.asarray(obs).shape[0])
    act_dim = int(warmup_env.action_space.shape[0])
    warmup_env.close()

    policy = MLPActorCritic(obs_dim=obs_dim, act_dim=act_dim).to(device)
    ppo_cfg = FixedTaskPPOConfig()
    optimizer = torch.optim.Adam(policy.parameters(), lr=ppo_cfg.lr)

    train_env = make_env_from_task(fixed_task, seed=seed + 1)

    history: List[Dict[str, Any]] = []

    progress_bar = tqdm(
        range(1, ppo_cfg.train_iters + 1),
        desc="FixedTask PPO",
        total=ppo_cfg.train_iters,
        dynamic_ncols=True,
    )

    for train_iter in progress_bar:
        rollout_batch = collect_rollout(
            policy,
            train_env,
            device=device,
            n_episodes=ppo_cfg.rollout_episodes,
            deterministic=False,
        )

        loss, train_info = ppo_update(
            policy,
            optimizer,
            rollout_batch,
            ppo_cfg,
        )

        iter_log: Dict[str, Any] = {
            "train_iter": train_iter,
            "ppo_loss": float(loss.detach().cpu()),
            "avg_train_reward": float(np.mean(rollout_batch.episode_rewards)),
            "ratio_mean": train_info["ratio_mean"],
            "ratio_min": train_info["ratio_min"],
            "ratio_max": train_info["ratio_max"],
            "adv_mean": train_info["adv_mean"],
            "adv_std": train_info["adv_std"],
            "adv_min": train_info["adv_min"],
            "adv_max": train_info["adv_max"],
        }

        progress_bar.set_postfix(
            loss=f"{iter_log['ppo_loss']:.4f}",
            rew=f"{iter_log['avg_train_reward']:.2f}",
            ratio=f"{iter_log['ratio_mean']:.3f}",
        )

        if train_iter % ppo_cfg.eval_every == 0:
            eval_result = evaluate_fixed_task_policy(
                policy,
                fixed_task,
                device=device,
                n_eval_episodes=10,
            )
            iter_log["eval"] = eval_result

            tqdm.write(
                f"[train_iter={train_iter}] fixed_task_ppo | "
                f"reward={eval_result['avg_reward']:.2f} | "
                f"success={eval_result['success_rate']:.3f} | "
                f"collision={eval_result['collision_rate']:.3f} | "
                f"trunc={eval_result['truncation_rate']:.3f} | "
                f"min_goal_dist={eval_result['min_goal_dist']:.3f}"
            )

        history.append(iter_log)

        if train_iter % 20 == 0:
            ckpt_path = os.path.join(save_dir, f"policy_iter_{train_iter}.pt")
            torch.save(
                {
                    "train_iter": train_iter,
                    "model_state_dict": policy.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "history": history,
                    "ppo_cfg": asdict(ppo_cfg),
                    "task": fixed_task.to_env_dict(),
                },
                ckpt_path,
            )

    progress_bar.close()
    train_env.close()

    final_path = os.path.join(save_dir, "policy_final.pt")
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "ppo_cfg": asdict(ppo_cfg),
            "task": fixed_task.to_env_dict(),
        },
        final_path,
    )

    save_history_npz(history, save_dir, prefix="fixed_task_ppo")
    plot_fixed_task_ppo_panels(history, save_dir, prefix="fixed_task_ppo")
    save_fixed_task_trajectory_figure(
        policy,
        task=fixed_task,
        device=device,
        save_path=os.path.join(save_dir, "fixed_task_ppo_traj.png"),
        seed=seed + 999,
    )

    return policy, history, save_dir

def load_fixed_task_policy(checkpoint_path: str, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
    device = torch.device(device)
    ckpt = torch.load(checkpoint_path, map_location=device)

    task_dict = ckpt["task"]
    task = MetaTaskConfig(**task_dict)

    warmup_env = make_env_from_task(task, seed=42)
    obs, _ = warmup_env.reset(seed=42)
    obs_dim = int(np.asarray(obs).shape[0])
    act_dim = int(warmup_env.action_space.shape[0])
    warmup_env.close()

    policy = MLPActorCritic(obs_dim=obs_dim, act_dim=act_dim).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    return policy, ckpt, task

def render_fixed_task_policy(
    checkpoint_path: str,
    seed: int = 2026,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    device = torch.device(device)
    policy, ckpt, task = load_fixed_task_policy(checkpoint_path, device=str(device))

    env = make_env_from_task(task, seed=seed, render=True)
    result = run_eval_episode(policy, env, device=device, deterministic=True, save_traj=False)
    env.close()

    print(
        f"[fixed-task eval] reward={result['reward']:.3f}, "
        f"success={result['success']}, collision={result['collision']}, "
        f"trunc={result['truncation']}, min_goal_dist={result['min_goal_dist']:.3f}"
    )

if __name__ == "__main__":
    # 1) train fixed-task PPO sanity check
    policy, history, save_dir = run_fixed_task_ppo_experiment()
    print(f"Training finished. Results saved to: {save_dir}")

    # 2) optional render after training
    render_after_train =False
    if render_after_train:
        render_fixed_task_policy(
            checkpoint_path=os.path.join( "experiments/2026-04-01_12-28-09/figure/fixed_task_ppo_sanity/policy_final.pt"),
        )