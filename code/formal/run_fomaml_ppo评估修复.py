import copy
import os
import json
import random
from dataclasses import dataclass, asdict, replace
from typing import Any, Dict, List, Optional, Tuple
from tqdm.auto import tqdm
import matplotlib
from collections import defaultdict
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import datetime
from sb3_triple_arm_env import SB3TripleArmEnv
from textbeta_sb3 import FIGURE_DIR, config
from types import SimpleNamespace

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

        obstacle_motion="circle",
        obstacle_axis="y",
        obstacle_speed=0.01,
        obstacle_amplitude=0.18,
        obstacle_center=[0.60, 0.10, 0.0],
        obstacle_radius=0.18,
        obstacle_omega=0.08,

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
    action_masks: Optional[torch.Tensor] = None


def get_action_mask_from_env(env: SB3TripleArmEnv) -> np.ndarray:
    """Return the currently effective action dimensions; used for logging only."""
    base = env.base_env
    mask = np.zeros((3, 3), dtype=np.float32)
    if base.phase == "prepare":
        mask[:, 0:2] = 1.0
    elif base.phase == "alternate":
        active_arm, active_goal, _ = base._get_active_goal()
        if active_arm is not None and active_goal is not None:
            mask[active_arm, 0:2] = 1.0
    return mask.reshape(-1)

@torch.no_grad()
def collect_rollout(
    policy: MLPActorCritic,
    env: SB3TripleArmEnv,
    device: torch.device,
    n_episodes: int = 2,
    deterministic: bool = False,
    record_action_masks: bool = False,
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
    mask_buf = []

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
            if record_action_masks:
                mask_buf.append(torch.as_tensor(get_action_mask_from_env(env), dtype=torch.float32))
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
    action_masks = torch.stack(mask_buf).to(device) if mask_buf else None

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
        action_masks=action_masks,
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

def build_inner_ppo_cfg(ppo_cfg):
    """
    把 FOMAML 的 PPOConfig 映射成 fixed-task ppo_update() 能直接用的字段。
    这是最小改法：不改 ppo_update() 主体，只做字段适配。
    """
    return SimpleNamespace(
        clip_range=ppo_cfg.clip_range,
        vf_coef=ppo_cfg.vf_coef,
        max_grad_norm=ppo_cfg.max_grad_norm,
        lr=ppo_cfg.inner_lr,                     # inner loop 学习率
        update_epochs=ppo_cfg.update_epochs,    # 直接复用 fixed-task 的轮数
        minibatch_size=ppo_cfg.minibatch_size,
        entropy_coef=ppo_cfg.support_entropy_coef,
    )
# ============================================================
# 5. PPO-style losses
# ============================================================

@dataclass
class PPOConfig:
    clip_range: float = 0.2
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

    # ===== inner PPO =====
    inner_lr: float = 1e-4
    update_epochs: int = 10
    minibatch_size: int = 256

    support_episodes: int = 18
    query_episodes: int = 6

    # ===== outer meta =====
    outer_lr: float = 2e-4
    meta_batch_size: int = 4
    meta_iters: int = 200
    eval_every: int = 10

    # 一个 task 上做几次 support-adaptation
    inner_adapt_steps: int = 1

    # 通常先都关掉，和 fixed-task 保持一致
    support_entropy_coef: float = 0.0
    query_entropy_coef: float = 0.0

    # ===== compatibility aliases =====
    @property
    def lr(self) -> float:
        return self.inner_lr

    @property
    def inner_epochs(self) -> int:
        return self.update_epochs

    @property
    def entropy_coef(self) -> float:
        return self.support_entropy_coef

    @property
    def rollout_episodes(self) -> int:
        return self.support_episodes

def build_inner_ppo_cfg(ppo_cfg: PPOConfig) -> PPOConfig:
    """
    给 meta 内循环单独造一个“更轻”的 PPO 配置。
    目的：不要把 fixed-task 那套较重更新强度原封不动搬进 FOMAML 内循环。
    """
    return replace(
        ppo_cfg,
        update_epochs=3,       # 先从 10 降到 3
        inner_adapt_steps=1,   # 保持一步适应
    )

@dataclass
class FixedTaskPPOConfig:
    clip_range: float = 0.2
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

    lr: float = 1e-4
    update_epochs: int = 10
    minibatch_size: int =  256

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
    collect_diagnostics: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    dist, new_values = policy.get_dist_value(batch.obs)

    if hasattr(batch, "pre_tanh_actions"):
        new_log_probs = policy.squash_log_prob(dist, batch.pre_tanh_actions)
    else:
        new_log_probs = dist.log_prob(batch.actions).sum(-1)

    entropy_per_dim = dist.entropy()
    entropy = entropy_per_dim.sum(-1).mean()

    ratio = (new_log_probs - batch.old_log_probs).exp()
    unclipped = ratio * batch.advantages
    clipped = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range) * batch.advantages
    policy_loss = -torch.min(unclipped, clipped).mean()

    value_loss = F.mse_loss(new_values, batch.returns)
    loss = policy_loss + vf_coef * value_loss - extra_entropy_coef * entropy

    if not collect_diagnostics:
        return loss, {}

    approx_kl = (batch.old_log_probs - new_log_probs).mean()
    clip_fraction = ((ratio - 1.0).abs() > clip_range).float().mean()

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

        "approx_kl": float(approx_kl.detach().cpu()),
        "clip_fraction": float(clip_fraction.detach().cpu()),
        "value_pred_mean": float(new_values.mean().detach().cpu()),
        "return_mean": float(batch.returns.mean().detach().cpu()),
    }
    if batch.action_masks is not None:
        valid_entropy = (entropy_per_dim * batch.action_masks).sum(-1).mean()
        invalid_entropy = (entropy_per_dim * (1.0 - batch.action_masks)).sum(-1).mean()
        info["valid_entropy"] = float(valid_entropy.detach().cpu())
        info["invalid_entropy"] = float(invalid_entropy.detach().cpu())
        info["mask_active_dims"] = float(batch.action_masks.sum(-1).mean().detach().cpu())
    else:
        info["valid_entropy"] = np.nan
        info["invalid_entropy"] = np.nan
        info["mask_active_dims"] = np.nan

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
        action_masks=(batch.action_masks[idx_t] if batch.action_masks is not None else None),
    )

def ppo_update(
    policy: MLPActorCritic,
    optimizer: torch.optim.Optimizer,
    batch: RolloutBatch,
    ppo_cfg: PPOConfig,
    collect_diagnostics: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    n = batch.obs.shape[0]
    if n == 0:
        raise RuntimeError("ppo_update got an empty batch.")

    mb = min(ppo_cfg.minibatch_size, n)

    all_infos = []
    all_total_losses = []
    last_loss = None

    for _ in range(ppo_cfg.update_epochs):
        perm = np.random.permutation(n)

        for start in range(0, n, mb):
            idx = perm[start:start + mb]
            mini_batch = slice_rollout_batch(batch, idx)

            optimizer.zero_grad()
            loss, info = compute_ppo_loss(
                policy=policy,
                batch=mini_batch,
                clip_range=ppo_cfg.clip_range,
                vf_coef=ppo_cfg.vf_coef,
                extra_entropy_coef=ppo_cfg.support_entropy_coef,
                collect_diagnostics=collect_diagnostics,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), ppo_cfg.max_grad_norm)
            optimizer.step()

            last_loss = loss.detach()
            if collect_diagnostics:
                all_infos.append(info)
                all_total_losses.append(float(loss.detach().cpu().item()))

    if collect_diagnostics:
        mean_info = {
            k: float(np.mean([x[k] for x in all_infos]))
            for k in all_infos[0].keys()
        }
        mean_info["total_loss"] = float(np.mean(all_total_losses))
    else:
        mean_info = {}

    return last_loss, mean_info

# ============================================================
# 6. FOMAML helpers
# ============================================================

def clone_policy(policy: MLPActorCritic) -> MLPActorCritic:
    return copy.deepcopy(policy)

def build_inner_cfg_from_meta(ppo_cfg: PPOConfig, entropy_coef: float) -> FixedTaskPPOConfig:
    return FixedTaskPPOConfig(
        clip_range=ppo_cfg.clip_range,
        vf_coef=ppo_cfg.vf_coef,
        max_grad_norm=ppo_cfg.max_grad_norm,
        lr=ppo_cfg.inner_lr,
        update_epochs=ppo_cfg.update_epochs,
        minibatch_size=ppo_cfg.minibatch_size,
        rollout_episodes=ppo_cfg.support_episodes,   # 这里只是占位，不直接参与 ppo_update
        train_iters=1,                               # 占位
        eval_every=1,                                # 占位
        entropy_coef=entropy_coef,
    )

def mean_info_dict(info_list: List[Dict[str, float]]) -> Dict[str, float]:
    if len(info_list) == 0:
        return {}
    keys = info_list[0].keys()
    return {k: float(np.mean([x[k] for x in info_list])) for k in keys}

def extract_update_info(update_ret):
    """
    从 ppo_update() 的返回值里提取日志 dict。
    兼容:
      - 直接返回 dict
      - 返回 tuple，其中某一项是 dict
    """
    if isinstance(update_ret, dict):
        return update_ret

    if isinstance(update_ret, tuple):
        for item in update_ret:
            if isinstance(item, dict):
                return item

    raise TypeError(
        f"ppo_update() return type not supported: {type(update_ret)}"
    )

def inner_adapt(
    policy: MLPActorCritic,
    support_batch: RolloutBatch,
    ppo_cfg: PPOConfig,
    device=None,
    collect_diagnostics: bool = True,
) -> Tuple[MLPActorCritic, Dict[str, float]]:
    """
    support 上做“轻量”PPO适应。
    注意：这里不要直接用原始 ppo_cfg，而要用更轻的 inner_cfg。
    """

    inner_cfg = build_inner_ppo_cfg(ppo_cfg)
    inner_optimizer = torch.optim.Adam(policy.parameters(), lr=inner_cfg.inner_lr)

    before_params = [p.detach().clone() for p in policy.parameters()] if collect_diagnostics else []

    last_loss = None
    last_info: Dict[str, float] = {}

    for _ in range(inner_cfg.inner_adapt_steps):
        last_loss, last_info = ppo_update(
            policy=policy,
            optimizer=inner_optimizer,
            batch=support_batch,
            ppo_cfg=inner_cfg,
            collect_diagnostics=collect_diagnostics,
        )

    if not collect_diagnostics:
        return policy, {}

    last_info = dict(last_info)

    sq = 0.0
    max_abs = 0.0
    with torch.no_grad():
        for p_before, p_after in zip(before_params, policy.parameters()):
            delta = p_after - p_before
            sq += torch.sum(delta ** 2).item()
            max_abs = max(max_abs, delta.abs().max().item())

    last_info["param_delta_norm"] = float(np.sqrt(sq))
    last_info["param_delta_max"] = float(max_abs)

    if last_loss is not None:
        last_info["last_loss"] = float(last_loss.detach().cpu().item())

    return policy, last_info

def compute_query_objective(
    adapted_policy: MLPActorCritic,
    query_batch: RolloutBatch,
    ppo_cfg: PPOConfig,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    query 上只算 loss，不 step。
    """
    return compute_ppo_loss(
        policy=adapted_policy,
        batch=query_batch,
        clip_range=ppo_cfg.clip_range,
        vf_coef=ppo_cfg.vf_coef,
        extra_entropy_coef=ppo_cfg.query_entropy_coef,
    )

def accumulate_first_order_grads(
    meta_policy: MLPActorCritic,
    adapted_policy: MLPActorCritic,
    scale: float = 1.0,
):
    """
    FOMAML: 用 adapted_policy 在 query 上得到的一阶梯度，
    直接累加到 meta_policy.grad 上。
    """
    for p_meta, p_fast in zip(meta_policy.parameters(), adapted_policy.parameters()):
        if p_fast.grad is None:
            continue

        g = p_fast.grad.detach().clone() * scale

        if p_meta.grad is None:
            p_meta.grad = g
        else:
            p_meta.grad.add_(g)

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
    step_count = 0

    if save_traj:
        trajs = [[env.base_env.arm_positions[i, :2].copy()] for i in range(3)]

    last_info = info
    while not (terminated or truncated):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        action_t = policy.act(obs_t, deterministic=deterministic)[0]
        action_np = action_t.squeeze(0).cpu().numpy()

        obs, reward, terminated, truncated, info = env.step(action_np)
        ep_reward += float(reward)
        step_count += 1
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
    success = bool(
        last_info.get("success_terminal", False)
        or base_env.sequence_idx >= len(base_env.task_sequence)
    )
    collision = bool(last_info.get("is_collision", False))

    if min_goal_dist == float("inf"):
        min_goal_dist = float(np.min(base_env.distances))

    final_sequence_idx = int(base_env.sequence_idx)
    task_len = max(int(len(base_env.task_sequence)), 1)
    completion_ratio = float(min(final_sequence_idx / task_len, 1.0))

    active_arm, active_goal, goal_mode = base_env._get_active_goal()
    if active_arm is not None and active_goal is not None:
        final_goal_dist = float(np.linalg.norm(base_env.arm_positions[active_arm] - active_goal))
    else:
        final_goal_dist = float(np.min(base_env.distances))

    result = {
        "reward": ep_reward,
        "success": success,
        "collision": collision,
        "truncation": bool(truncated),
        "min_goal_dist": float(min_goal_dist),
        "final_goal_dist": float(final_goal_dist),
        "episode_len": int(step_count),
        "final_sequence_idx": final_sequence_idx,
        "completion_ratio": completion_ratio,
        "info": last_info,
        "trajs": trajs,
    }

    return result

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
    episode_len_0 = []
    episode_len_k = []
    final_seq_0 = []
    final_seq_k = []
    completion_0 = []
    completion_k = []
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
        episode_len_0.append(float(result0["episode_len"]))
        final_seq_0.append(float(result0["final_sequence_idx"]))
        completion_0.append(float(result0["completion_ratio"]))
        env0.close()

        adapted = clone_policy(policy).to(device)
        for step in range(adaptation_steps):
            env_support = make_env_from_task(task, seed=2000 + idx * 10 + step)
            support_batch = collect_rollout(
                adapted,
                env_support,
                device=device,
                n_episodes=ppo_cfg.support_episodes,
            )
            adapted, _ = inner_adapt(adapted, support_batch, ppo_cfg, device)
            env_support.close()

        envk = make_env_from_task(task, seed=3000 + idx)
        resultk = run_eval_episode(adapted, envk, device=device, deterministic=True, save_traj=False)
        rewards_k.append(resultk["reward"])
        success_k.append(float(resultk["success"]))
        collision_k.append(float(resultk["collision"]))
        truncation_k.append(float(resultk["truncation"]))
        min_goal_dist_k.append(float(resultk["min_goal_dist"]))
        episode_len_k.append(float(resultk["episode_len"]))
        final_seq_k.append(float(resultk["final_sequence_idx"]))
        completion_k.append(float(resultk["completion_ratio"]))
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

        "episode_len_0step": float(np.mean(episode_len_0)) if episode_len_0 else 0.0,
        "episode_len_1step": float(np.mean(episode_len_k)) if episode_len_k else 0.0,
        "final_sequence_idx_0step": float(np.mean(final_seq_0)) if final_seq_0 else 0.0,
        "final_sequence_idx_1step": float(np.mean(final_seq_k)) if final_seq_k else 0.0,
        "completion_ratio_0step": float(np.mean(completion_0)) if completion_0 else 0.0,
        "completion_ratio_1step": float(np.mean(completion_k)) if completion_k else 0.0,
    }


def build_fixed_eval_tasks(
    split: str,
    n_tasks: int,
    task_seed: int,
) -> List[MetaTaskConfig]:
    sampler = MetaTaskSampler(split=split, seed=task_seed)
    return [sampler.sample() for _ in range(n_tasks)]


def save_eval_tasks_json(tasks: List[MetaTaskConfig], path: str):
    dir_name = os.path.dirname(path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    payload = [task.to_env_dict() for task in tasks]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def load_eval_tasks_json(path: str) -> List[MetaTaskConfig]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return [MetaTaskConfig(**item) for item in payload]


def load_policy_from_checkpoint(
    policy: MLPActorCritic,
    checkpoint_path: str,
    device: torch.device,
) -> MLPActorCritic:
    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict):
        for key in ("policy_state_dict", "model_state_dict", "state_dict"):
            if key in ckpt:
                state_dict = ckpt[key]
                break
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt

    if not isinstance(state_dict, dict):
        raise TypeError(f"Unsupported checkpoint format: {type(ckpt)}")

    policy.load_state_dict(state_dict)
    return policy


def _mean_eval_metric(results: List[Dict[str, Any]], key: str, default: float = np.nan) -> float:
    vals = [float(item.get(key, default)) for item in results]
    return float(np.mean(vals)) if vals else float(default)


def evaluate_one_task_adaptation_curve(
    policy: MLPActorCritic,
    task: MetaTaskConfig,
    ppo_cfg: PPOConfig,
    device: torch.device,
    task_idx: int,
    adaptation_steps_to_eval: List[int],
    support_seed_base: int,
    eval_seed_base: int,
    n_eval_episodes: int,
) -> List[Dict[str, Any]]:
    steps_to_eval = sorted(set(int(k) for k in adaptation_steps_to_eval))
    if len(steps_to_eval) == 0:
        return []
    max_step = max(steps_to_eval)

    adapted = clone_policy(policy).to(device)
    rows: List[Dict[str, Any]] = []

    def eval_at_step(adapt_step: int) -> Dict[str, Any]:
        eval_results = []
        for ep_idx in range(n_eval_episodes):
            eval_seed = eval_seed_base + task_idx * 10000 + ep_idx
            env_eval = make_env_from_task(task, seed=eval_seed)
            result = run_eval_episode(
                adapted,
                env_eval,
                device=device,
                deterministic=True,
                save_traj=False,
            )
            env_eval.close()
            eval_results.append(result)

        return {
            "task_idx": int(task_idx),
            "adapt_step": int(adapt_step),
            "success_rate": _mean_eval_metric(eval_results, "success", 0.0),
            "collision_rate": _mean_eval_metric(eval_results, "collision", 0.0),
            "truncation_rate": _mean_eval_metric(eval_results, "truncation", 0.0),
            "avg_reward": _mean_eval_metric(eval_results, "reward", 0.0),
            "completion_ratio": _mean_eval_metric(eval_results, "completion_ratio", 0.0),
            "min_goal_dist": _mean_eval_metric(eval_results, "min_goal_dist", np.nan),
            "final_goal_dist": _mean_eval_metric(eval_results, "final_goal_dist", np.nan),
            "episode_len": _mean_eval_metric(eval_results, "episode_len", 0.0),
            "final_sequence_idx": _mean_eval_metric(eval_results, "final_sequence_idx", 0.0),
            "n_eval_episodes": int(n_eval_episodes),
        }

    if 0 in steps_to_eval:
        rows.append(eval_at_step(0))

    for step in range(1, max_step + 1):
        env_support = make_env_from_task(
            task,
            seed=support_seed_base + task_idx * 10000 + step,
        )
        support_batch = collect_rollout(
            adapted,
            env_support,
            device=device,
            n_episodes=ppo_cfg.support_episodes,
            deterministic=False,
        )
        adapted, _ = inner_adapt(adapted, support_batch, ppo_cfg, device)
        env_support.close()

        if step in steps_to_eval:
            rows.append(eval_at_step(step))

    return rows


def _first_step_at_threshold(summary_curve: pd.DataFrame, threshold: float) -> Optional[int]:
    hit = summary_curve[summary_curve["success_rate_mean"] >= threshold]
    if hit.empty:
        return None
    return int(hit.sort_values("adapt_step").iloc[0]["adapt_step"])


def evaluate_checkpoint_fixed_tasks(
    checkpoint_path: str,
    method_name: str,
    tasks: List[MetaTaskConfig],
    ppo_cfg: PPOConfig,
    device: torch.device,
    adaptation_steps_to_eval: List[int],
    support_seed_base: int,
    eval_seed_base: int,
    n_eval_episodes: int,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if len(tasks) == 0:
        raise ValueError("evaluate_checkpoint_fixed_tasks requires at least one task.")

    env = make_env_from_task(tasks[0], seed=eval_seed_base)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    env.close()

    policy = MLPActorCritic(obs_dim, act_dim).to(device)
    policy = load_policy_from_checkpoint(policy, checkpoint_path, device)

    all_rows: List[Dict[str, Any]] = []
    for task_idx, task in enumerate(tasks):
        rows = evaluate_one_task_adaptation_curve(
            policy=policy,
            task=task,
            ppo_cfg=ppo_cfg,
            device=device,
            task_idx=task_idx,
            adaptation_steps_to_eval=adaptation_steps_to_eval,
            support_seed_base=support_seed_base,
            eval_seed_base=eval_seed_base,
            n_eval_episodes=n_eval_episodes,
        )
        for row in rows:
            row["method_name"] = method_name
            row["checkpoint_path"] = checkpoint_path
        all_rows.extend(rows)

    detailed_df = pd.DataFrame(all_rows)
    metric_cols = [
        "success_rate",
        "collision_rate",
        "truncation_rate",
        "avg_reward",
        "completion_ratio",
        "min_goal_dist",
        "final_goal_dist",
        "episode_len",
        "final_sequence_idx",
    ]
    summary_curve = (
        detailed_df.groupby(["method_name", "adapt_step"], as_index=False)[metric_cols]
        .mean()
        .rename(columns={col: f"{col}_mean" for col in metric_cols})
        .sort_values("adapt_step")
    )

    final_step = int(max(sorted(set(int(k) for k in adaptation_steps_to_eval))))
    final_rows = summary_curve[summary_curve["adapt_step"] == final_step]
    final_row = final_rows.iloc[0].to_dict() if not final_rows.empty else {}

    summary_info: Dict[str, Any] = {
        "method": method_name,
        "checkpoint_path": checkpoint_path,
        "step_to_100_success": _first_step_at_threshold(summary_curve, 1.0),
        "step_to_90_success": _first_step_at_threshold(summary_curve, 0.9),
        "step_to_80_success": _first_step_at_threshold(summary_curve, 0.8),
        "success_auc": float(summary_curve["success_rate_mean"].mean()) if not summary_curve.empty else np.nan,
        "final_success_rate": float(final_row.get("success_rate_mean", np.nan)),
        "final_collision_rate": float(final_row.get("collision_rate_mean", np.nan)),
        "final_completion_ratio": float(final_row.get("completion_ratio_mean", np.nan)),
        "final_avg_reward": float(final_row.get("avg_reward_mean", np.nan)),
        "summary_curve": summary_curve.to_dict(orient="records"),
    }

    return detailed_df, summary_info


def evaluate_multiple_checkpoints_fixed_seed(
    checkpoint_map: Dict[str, str],
    split: str = "test_interp",
    n_tasks: int = 10,
    task_seed: int = 20260528,
    support_seed_base: int = 200000,
    eval_seed_base: int = 300000,
    n_eval_episodes: int = 10,
    adaptation_steps_to_eval: Optional[List[int]] = None,
    device_str: str = "cuda:0",
    save_dir: Optional[str] = None,
):
    if adaptation_steps_to_eval is None:
        adaptation_steps_to_eval = [0, 1, 2, 4, 8, 11, 14, 16, 20, 21, 24, 28]
    adaptation_steps_to_eval = sorted(set(int(k) for k in adaptation_steps_to_eval))

    if save_dir is None:
        save_dir = os.path.join(FIGURE_DIR, "fixed_seed_checkpoint_eval")
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device(device_str)
    tasks = build_fixed_eval_tasks(split=split, n_tasks=n_tasks, task_seed=task_seed)
    tasks_path = os.path.join(save_dir, f"eval_tasks_{split}_seed{task_seed}.json")
    save_eval_tasks_json(tasks, tasks_path)

    ppo_cfg = PPOConfig()
    detailed_parts = []
    summary_rows = []
    summary_json = []

    for method_name, checkpoint_path in checkpoint_map.items():
        detailed_df, summary_info = evaluate_checkpoint_fixed_tasks(
            checkpoint_path=checkpoint_path,
            method_name=method_name,
            tasks=tasks,
            ppo_cfg=ppo_cfg,
            device=device,
            adaptation_steps_to_eval=adaptation_steps_to_eval,
            support_seed_base=support_seed_base,
            eval_seed_base=eval_seed_base,
            n_eval_episodes=n_eval_episodes,
        )
        detailed_parts.append(detailed_df)

        row = {
            "method": method_name,
            "checkpoint_path": checkpoint_path,
            "split": split,
            "n_tasks": int(n_tasks),
            "n_eval_episodes": int(n_eval_episodes),
            "task_seed": int(task_seed),
            "support_seed_base": int(support_seed_base),
            "eval_seed_base": int(eval_seed_base),
            "step_to_100_success": summary_info["step_to_100_success"],
            "step_to_90_success": summary_info["step_to_90_success"],
            "step_to_80_success": summary_info["step_to_80_success"],
            "success_auc": summary_info["success_auc"],
            "final_success_rate": summary_info["final_success_rate"],
            "final_collision_rate": summary_info["final_collision_rate"],
            "final_completion_ratio": summary_info["final_completion_ratio"],
            "final_avg_reward": summary_info["final_avg_reward"],
        }
        summary_rows.append(row)
        summary_json.append({**row, "summary_curve": summary_info["summary_curve"]})

    detailed_all = pd.concat(detailed_parts, ignore_index=True) if detailed_parts else pd.DataFrame()
    summary_df = pd.DataFrame(summary_rows)

    detailed_path = os.path.join(save_dir, f"fixed_eval_detailed_{split}.csv")
    summary_csv_path = os.path.join(save_dir, f"fixed_eval_summary_{split}.csv")
    summary_json_path = os.path.join(save_dir, f"fixed_eval_summary_{split}.json")
    detailed_all.to_csv(detailed_path, index=False)
    summary_df.to_csv(summary_csv_path, index=False)
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    print(summary_df[[
        "method",
        "step_to_100_success",
        "step_to_90_success",
        "success_auc",
        "final_success_rate",
        "final_collision_rate",
        "final_completion_ratio",
    ]].to_string(index=False))

    return detailed_all, summary_df, summary_json


def evaluate_multiple_checkpoints_interp_extrap(
    checkpoint_map: Dict[str, str],
    n_tasks: int = 10,
    task_seed_interp: int = 20260528,
    task_seed_extrap: int = 20260529,
    support_seed_base: int = 200000,
    eval_seed_base: int = 300000,
    n_eval_episodes: int = 10,
    adaptation_steps_to_eval: Optional[List[int]] = None,
    device_str: str = "cuda:0",
    save_dir: Optional[str] = None,
):
    if save_dir is None:
        save_dir = os.path.join(FIGURE_DIR, "fixed_seed_checkpoint_eval")

    interp_result = evaluate_multiple_checkpoints_fixed_seed(
        checkpoint_map=checkpoint_map,
        split="test_interp",
        n_tasks=n_tasks,
        task_seed=task_seed_interp,
        support_seed_base=support_seed_base,
        eval_seed_base=eval_seed_base,
        n_eval_episodes=n_eval_episodes,
        adaptation_steps_to_eval=adaptation_steps_to_eval,
        device_str=device_str,
        save_dir=save_dir,
    )
    extrap_result = evaluate_multiple_checkpoints_fixed_seed(
        checkpoint_map=checkpoint_map,
        split="test_extrap",
        n_tasks=n_tasks,
        task_seed=task_seed_extrap,
        support_seed_base=support_seed_base,
        eval_seed_base=eval_seed_base,
        n_eval_episodes=n_eval_episodes,
        adaptation_steps_to_eval=adaptation_steps_to_eval,
        device_str=device_str,
        save_dir=save_dir,
    )
    return {"test_interp": interp_result, "test_extrap": extrap_result}


def save_history_npz(history: List[Dict[str, Any]], save_dir: str, prefix: str = "standard_fomaml"):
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

        meta_loss=maybe_get_nested(history, "meta_loss"),

        support_entropy_coef=maybe_get_nested(history, "support_entropy_coef"),
        query_entropy_coef=maybe_get_nested(history, "query_entropy_coef"),

        support_loss_mean=maybe_get_nested(history, "support_loss_mean"),
        support_policy_loss_mean=maybe_get_nested(history, "support_policy_loss_mean"),
        support_value_loss_mean=maybe_get_nested(history, "support_value_loss_mean"),
        support_entropy_mean=maybe_get_nested(history, "support_entropy_mean"),
        support_all_entropy_mean=maybe_get_nested(history, "support_all_entropy_mean"),
        support_valid_entropy_mean=maybe_get_nested(history, "support_valid_entropy_mean"),
        support_invalid_entropy_mean=maybe_get_nested(history, "support_invalid_entropy_mean"),
        support_mask_active_dims_mean=maybe_get_nested(history, "support_mask_active_dims_mean"),
        support_entropy_weighted_mean=maybe_get_nested(history, "support_entropy_weighted_mean"),
        support_entropy_relative_strength=maybe_get_nested(history, "support_entropy_relative_strength"),
        support_ratio_mean=maybe_get_nested(history, "support_ratio_mean"),
        support_ratio_min=maybe_get_nested(history, "support_ratio_min"),
        support_ratio_max=maybe_get_nested(history, "support_ratio_max"),
        support_approx_kl_mean=maybe_get_nested(history, "support_approx_kl_mean"),
        support_clip_fraction_mean=maybe_get_nested(history, "support_clip_fraction_mean"),
        support_value_pred_mean=maybe_get_nested(history, "support_value_pred_mean"),
        support_return_mean=maybe_get_nested(history, "support_return_mean"),
        support_param_delta_norm_mean=maybe_get_nested(history, "support_param_delta_norm_mean"),
        support_param_delta_max_mean=maybe_get_nested(history, "support_param_delta_max_mean"),

        query_loss_mean=maybe_get_nested(history, "query_loss_mean"),
        query_policy_loss_mean=maybe_get_nested(history, "query_policy_loss_mean"),
        query_value_loss_mean=maybe_get_nested(history, "query_value_loss_mean"),
        query_entropy_mean=maybe_get_nested(history, "query_entropy_mean"),
        query_ratio_mean=maybe_get_nested(history, "query_ratio_mean"),
        query_ratio_min=maybe_get_nested(history, "query_ratio_min"),
        query_ratio_max=maybe_get_nested(history, "query_ratio_max"),
        query_approx_kl_mean=maybe_get_nested(history, "query_approx_kl_mean"),
        query_clip_fraction_mean=maybe_get_nested(history, "query_clip_fraction_mean"),
        query_value_pred_mean=maybe_get_nested(history, "query_value_pred_mean"),
        query_return_mean=maybe_get_nested(history, "query_return_mean"),

        interp_reward_0step=maybe_get_nested(history, "interp", "avg_reward_0step"),
        interp_reward_1step=maybe_get_nested(history, "interp", "avg_reward_1step"),
        interp_success_0step=maybe_get_nested(history, "interp", "success_rate_0step"),
        interp_success_1step=maybe_get_nested(history, "interp", "success_rate_1step"),
        interp_collision_0step=maybe_get_nested(history, "interp", "collision_rate_0step"),
        interp_collision_1step=maybe_get_nested(history, "interp", "collision_rate_1step"),
        interp_delta_reward=maybe_get_nested(history, "interp", "delta_reward"),
        interp_delta_success=maybe_get_nested(history, "interp", "delta_success"),
        interp_truncation_0step=maybe_get_nested(history, "interp", "truncation_rate_0step"),
        interp_truncation_1step=maybe_get_nested(history, "interp", "truncation_rate_1step"),
        interp_min_goal_dist_0step=maybe_get_nested(history, "interp", "min_goal_dist_0step"),
        interp_min_goal_dist_1step=maybe_get_nested(history, "interp", "min_goal_dist_1step"),
        interp_episode_len_0step=maybe_get_nested(history, "interp", "episode_len_0step"),
        interp_episode_len_1step=maybe_get_nested(history, "interp", "episode_len_1step"),
        interp_final_sequence_idx_0step=maybe_get_nested(history, "interp", "final_sequence_idx_0step"),
        interp_final_sequence_idx_1step=maybe_get_nested(history, "interp", "final_sequence_idx_1step"),
        interp_completion_ratio_0step=maybe_get_nested(history, "interp", "completion_ratio_0step"),
        interp_completion_ratio_1step=maybe_get_nested(history, "interp", "completion_ratio_1step"),

        extrap_reward_0step=maybe_get_nested(history, "extrap", "avg_reward_0step"),
        extrap_reward_1step=maybe_get_nested(history, "extrap", "avg_reward_1step"),
        extrap_success_0step=maybe_get_nested(history, "extrap", "success_rate_0step"),
        extrap_success_1step=maybe_get_nested(history, "extrap", "success_rate_1step"),
        extrap_collision_0step=maybe_get_nested(history, "extrap", "collision_rate_0step"),
        extrap_collision_1step=maybe_get_nested(history, "extrap", "collision_rate_1step"),
        extrap_delta_reward=maybe_get_nested(history, "extrap", "delta_reward"),
        extrap_delta_success=maybe_get_nested(history, "extrap", "delta_success"),
        extrap_truncation_0step=maybe_get_nested(history, "extrap", "truncation_rate_0step"),
        extrap_truncation_1step=maybe_get_nested(history, "extrap", "truncation_rate_1step"),
        extrap_min_goal_dist_0step=maybe_get_nested(history, "extrap", "min_goal_dist_0step"),
        extrap_min_goal_dist_1step=maybe_get_nested(history, "extrap", "min_goal_dist_1step"),
        extrap_episode_len_0step=maybe_get_nested(history, "extrap", "episode_len_0step"),
        extrap_episode_len_1step=maybe_get_nested(history, "extrap", "episode_len_1step"),
        extrap_final_sequence_idx_0step=maybe_get_nested(history, "extrap", "final_sequence_idx_0step"),
        extrap_final_sequence_idx_1step=maybe_get_nested(history, "extrap", "final_sequence_idx_1step"),
        extrap_completion_ratio_0step=maybe_get_nested(history, "extrap", "completion_ratio_0step"),
        extrap_completion_ratio_1step=maybe_get_nested(history, "extrap", "completion_ratio_1step"),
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
    plt.plot(
        eval_points,
        [history[i]["interp"]["completion_ratio_0step"] for i in eval_points],
        label="interp_completion_0step",
    )
    plt.plot(
        eval_points,
        [history[i]["interp"]["completion_ratio_1step"] for i in eval_points],
        label="interp_completion_1step",
    )
    plt.plot(
        eval_points,
        [history[i]["interp"]["success_rate_0step"] for i in eval_points],
        label="interp_success_0step",
    )
    plt.plot(
        eval_points,
        [history[i]["interp"]["success_rate_1step"] for i in eval_points],
        label="interp_success_1step",
    )
    plt.xlabel("Meta Iter")
    plt.ylabel("Rate")
    plt.ylim(0.0, 1.05)
    plt.title("Interpolation: Task Completion / Success")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig6.savefig(os.path.join(save_dir, f"{prefix}_panel6_task_progress.png"), dpi=220)
    plt.close(fig6)

    fig7 = plt.figure(figsize=(8, 5), dpi=220)
    plt.plot(meta_x, [h.get("support_approx_kl_mean", np.nan) for h in history], label="support_approx_kl")
    plt.plot(meta_x, [h.get("query_approx_kl_mean", np.nan) for h in history], label="query_approx_kl")
    plt.plot(meta_x, [h.get("support_clip_fraction_mean", np.nan) for h in history], label="support_clip_fraction")
    plt.plot(meta_x, [h.get("support_param_delta_norm_mean", np.nan) for h in history], label="support_param_delta_norm")
    plt.xlabel("Meta Iter")
    plt.title("Debug Metrics: PPO Update Strength")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig7.savefig(os.path.join(save_dir, f"{prefix}_panel7_update_strength.png"), dpi=220)
    plt.close(fig7)

    fig8 = plt.figure(figsize=(8, 5), dpi=220)
    plt.plot(
        eval_points,
        [history[i]["interp"]["min_goal_dist_0step"] for i in eval_points],
        label="interp_min_goal_dist_0step",
    )
    plt.plot(
        eval_points,
        [history[i]["interp"]["min_goal_dist_1step"] for i in eval_points],
        label="interp_min_goal_dist_1step",
    )
    plt.plot(
        eval_points,
        [history[i]["extrap"]["min_goal_dist_0step"] for i in eval_points],
        label="extrap_min_goal_dist_0step",
    )
    plt.plot(
        eval_points,
        [history[i]["extrap"]["min_goal_dist_1step"] for i in eval_points],
        label="extrap_min_goal_dist_1step",
    )
    plt.xlabel("Meta Iter")
    plt.ylabel("Distance")
    plt.title("Adaptation: Min Goal Distance (0-step vs 1-step)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig8.savefig(os.path.join(save_dir, f"{prefix}_panel8_min_goal_dist.png"), dpi=220)
    plt.close(fig8)

    fig9 = plt.figure(figsize=(8, 5), dpi=220)
    plt.plot(meta_x, [h.get("support_entropy_mean", np.nan) for h in history], label="support_entropy_mean")
    plt.plot(meta_x, [h.get("query_entropy_mean", np.nan) for h in history], label="query_entropy_mean")
    plt.plot(meta_x, [h.get("support_entropy_coef", np.nan) for h in history], "--", label="support_entropy_coef")
    plt.plot(meta_x, [h.get("query_entropy_coef", np.nan) for h in history], "--", label="query_entropy_coef")
    plt.xlabel("Meta Iter")
    plt.ylabel("Entropy / Coef")
    plt.title("Debug Metrics: Entropy")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig9.savefig(os.path.join(save_dir, f"{prefix}_panel9_entropy.png"), dpi=220)
    plt.close(fig9)

    fig10 = plt.figure(figsize=(8, 5), dpi=220)
    plt.plot(meta_x, [h.get("support_policy_loss_mean", np.nan) for h in history], label="support_policy_loss")
    plt.plot(meta_x, [h.get("support_value_loss_mean", np.nan) for h in history], label="support_value_loss")
    plt.plot(meta_x, [h.get("query_policy_loss_mean", np.nan) for h in history], label="query_policy_loss")
    plt.plot(meta_x, [h.get("query_value_loss_mean", np.nan) for h in history], label="query_value_loss")
    plt.xlabel("Meta Iter")
    plt.ylabel("Loss")
    plt.title("Debug Metrics: Policy / Value Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig10.savefig(os.path.join(save_dir, f"{prefix}_panel10_policy_value.png"), dpi=220)
    plt.close(fig10)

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
    start_positions = (
        env0.base_env.start_positions.copy()
        if getattr(env0.base_env, "start_positions", None) is not None
        else None
    )
    env0.close()

    adapted = clone_policy(policy).to(device)
    env_support = make_env_from_task(task, seed=seed + 1)
    support_batch = collect_rollout(
        adapted,
        env_support,
        device=device,
        n_episodes=ppo_cfg.support_episodes,
    )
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

        obs_circle = plt.Circle(
            (float(obs_circle_center[0]), float(obs_circle_center[1])),
            obs_circle_radius,
            fill=False,
        )
        ax.add_patch(obs_circle)

        if start_positions is not None:
            for i in range(3):
                ax.scatter(start_positions[i, 0], start_positions[i, 1], marker="s", s=20)

        ax.set_title(
            f"{title}\n"
            f"reward={result['reward']:.2f}, success={result['success']}, "
            f"collision={result['collision']}, trunc={result['truncation']}\n"
            f"min_goal_dist={result['min_goal_dist']:.3f}, "
            f"final_goal_dist={result['final_goal_dist']:.3f}, "
            f"completion={result['completion_ratio']:.3f}"
        )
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
    ppo_overrides: Optional[Dict[str, Any]] = None,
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
    ppo_cfg = PPOConfig(**dict(ppo_overrides or {}))
    meta_optimizer = torch.optim.Adam(meta_policy.parameters(), lr=ppo_cfg.outer_lr)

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
        meta_optimizer.zero_grad(set_to_none=True)

        iter_log: Dict[str, Any] = {"meta_iter": meta_iter}
        iter_log["support_entropy_coef"] = float(ppo_cfg.support_entropy_coef)
        iter_log["query_entropy_coef"] = float(ppo_cfg.query_entropy_coef)

        support_loss_logs = []
        query_loss_logs = []
        query_loss_values = []

        for task_idx in range(ppo_cfg.meta_batch_size):
            task = train_sampler.sample()

            support_env = make_env_from_task(task, seed=seed + meta_iter * 100 + task_idx)
            query_env = make_env_from_task(task, seed=seed + meta_iter * 1000 + task_idx)

            # ===== 1) support rollout on meta init =====
            support_batch = collect_rollout(
                policy=meta_policy,
                env=support_env,
                device=device,
                n_episodes=ppo_cfg.support_episodes,
                deterministic=False,
                record_action_masks=True,
            )
            support_env.close()

            # ===== 2) clone + inner adapt =====
            adapted_policy = clone_policy(meta_policy).to(device)
            adapted_policy, support_info = inner_adapt(
                adapted_policy,
                support_batch,
                ppo_cfg,
                device,
            )
            support_loss_logs.append(support_info)

            # ===== 3) query rollout with adapted policy =====
            query_batch = collect_rollout(
                policy=adapted_policy,
                env=query_env,
                device=device,
                n_episodes=ppo_cfg.query_episodes,
                deterministic=False,
                record_action_masks=True,
            )
            query_env.close()

            # ===== 4) query loss on adapted policy =====
            adapted_policy.zero_grad(set_to_none=True)
            query_loss, query_info = compute_query_objective(
                adapted_policy=adapted_policy,
                query_batch=query_batch,
                ppo_cfg=ppo_cfg,
            )
            query_loss.backward()

            # ===== 5) FOMAML: fast grad -> meta grad =====
            accumulate_first_order_grads(
                meta_policy=meta_policy,
                adapted_policy=adapted_policy,
                scale=1.0 / float(ppo_cfg.meta_batch_size),
            )

            query_loss_logs.append(query_info)
            query_loss_values.append(float(query_loss.detach().cpu()))

        # ===== 6) outer update =====
        iter_log["meta_loss"] = float(np.mean(query_loss_values)) if len(query_loss_values) > 0 else 0.0
        grad_norm = torch.nn.utils.clip_grad_norm_(
            meta_policy.parameters(),
            ppo_cfg.max_grad_norm,
        )
        
        iter_log["outer_grad_norm"] = float(grad_norm.detach().cpu()) if torch.is_tensor(grad_norm) else float(grad_norm)

        meta_optimizer.step()

        iter_log["support_loss_mean"] = float(np.mean([x["total_loss"] for x in support_loss_logs]))
        iter_log["support_policy_loss_mean"] = float(np.mean([x["policy_loss"] for x in support_loss_logs]))
        iter_log["support_value_loss_mean"] = float(np.mean([x["value_loss"] for x in support_loss_logs]))
        iter_log["support_entropy_mean"] = float(np.mean([x["entropy"] for x in support_loss_logs]))
        iter_log["support_all_entropy_mean"] = iter_log["support_entropy_mean"]
        iter_log["support_valid_entropy_mean"] = float(np.mean([x["valid_entropy"] for x in support_loss_logs]))
        iter_log["support_invalid_entropy_mean"] = float(np.mean([x["invalid_entropy"] for x in support_loss_logs]))
        iter_log["support_mask_active_dims_mean"] = float(np.mean([x["mask_active_dims"] for x in support_loss_logs]))
        iter_log["support_entropy_weighted_mean"] = float(
            ppo_cfg.support_entropy_coef * iter_log["support_entropy_mean"]
        )
        entropy_denominator = (
            abs(iter_log["support_policy_loss_mean"])
            + abs(ppo_cfg.vf_coef * iter_log["support_value_loss_mean"])
            + 1e-8
        )
        iter_log["support_entropy_relative_strength"] = float(
            abs(iter_log["support_entropy_weighted_mean"]) / entropy_denominator
        )
        iter_log["support_ratio_mean"] = float(np.mean([x["ratio_mean"] for x in support_loss_logs]))
        iter_log["support_ratio_min"] = float(np.mean([x["ratio_min"] for x in support_loss_logs]))
        iter_log["support_ratio_max"] = float(np.mean([x["ratio_max"] for x in support_loss_logs]))
        iter_log["support_approx_kl_mean"] = float(np.mean([x["approx_kl"] for x in support_loss_logs]))
        iter_log["support_clip_fraction_mean"] = float(np.mean([x["clip_fraction"] for x in support_loss_logs]))
        iter_log["support_value_pred_mean"] = float(np.mean([x["value_pred_mean"] for x in support_loss_logs]))
        iter_log["support_return_mean"] = float(np.mean([x["return_mean"] for x in support_loss_logs]))
        iter_log["support_param_delta_norm_mean"] = float(
            np.mean([x.get("param_delta_norm", 0.0) for x in support_loss_logs])
        )
        iter_log["support_param_delta_max_mean"] = float(np.mean([x["param_delta_max"] for x in support_loss_logs]))

        iter_log["query_loss_mean"] = float(np.mean([x["total_loss"] for x in query_loss_logs]))
        iter_log["query_policy_loss_mean"] = float(np.mean([x["policy_loss"] for x in query_loss_logs]))
        iter_log["query_value_loss_mean"] = float(np.mean([x["value_loss"] for x in query_loss_logs]))
        iter_log["query_entropy_mean"] = float(np.mean([x["entropy"] for x in query_loss_logs]))
        iter_log["query_ratio_mean"] = float(np.mean([x["ratio_mean"] for x in query_loss_logs]))
        iter_log["query_ratio_min"] = float(np.mean([x["ratio_min"] for x in query_loss_logs]))
        iter_log["query_ratio_max"] = float(np.mean([x["ratio_max"] for x in query_loss_logs]))
        iter_log["query_approx_kl_mean"] = float(np.mean([x["approx_kl"] for x in query_loss_logs]))
        iter_log["query_clip_fraction_mean"] = float(np.mean([x["clip_fraction"] for x in query_loss_logs]))
        iter_log["query_value_pred_mean"] = float(np.mean([x["value_pred_mean"] for x in query_loss_logs]))
        iter_log["query_return_mean"] = float(np.mean([x["return_mean"] for x in query_loss_logs]))

        progress_bar.set_postfix(
            meta=f"{iter_log['meta_loss']:.4f}",
            sup=f"{iter_log['support_loss_mean']:.4f}",
            qry=f"{iter_log['query_loss_mean']:.4f}",
        )

        if meta_iter % ppo_cfg.eval_every == 0:
            interp_result = evaluate_meta_policy(
                policy=meta_policy,
                sampler=test_interp_sampler,
                ppo_cfg=ppo_cfg,
                device=device,
                n_tasks=10,
                adaptation_steps=1,
            )
            extrap_result = evaluate_meta_policy(
                policy=meta_policy,
                sampler=test_extrap_sampler,
                ppo_cfg=ppo_cfg,
                device=device,
                n_tasks=10,
                adaptation_steps=1,
            )
            iter_log["interp"] = interp_result
            iter_log["extrap"] = extrap_result

            tqdm.write(
                f"[meta_iter={meta_iter}] fomaml | "
                f"meta_loss={iter_log['meta_loss']:.4f} | "
                f"interp reward 0->1 = {interp_result['avg_reward_0step']:.2f}->{interp_result['avg_reward_1step']:.2f} | "
                f"interp success 0->1 = {interp_result['success_rate_0step']:.3f}->{interp_result['success_rate_1step']:.3f}"
            )
        else:
            tqdm.write(
                f"[meta_iter={meta_iter}] fomaml | "
                f"meta_loss={iter_log['meta_loss']:.4f} | "
                f"support={iter_log['support_loss_mean']:.4f} | "
                f"query={iter_log['query_loss_mean']:.4f}"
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
                    "train_seed": int(seed),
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
            "train_seed": int(seed),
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

def load_meta_policy(checkpoint_path: str, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
    device = torch.device(device)
    ckpt = torch.load(checkpoint_path, map_location=device)

    sampler = MetaTaskSampler(split="train", seed=42)
    warmup_task = sampler.sample()
    warmup_env = make_env_from_task(warmup_task, seed=42)
    obs, _ = warmup_env.reset(seed=42)
    obs_dim = int(np.asarray(obs).shape[0])
    act_dim = int(warmup_env.action_space.shape[0])
    warmup_env.close()

    policy = MLPActorCritic(obs_dim=obs_dim, act_dim=act_dim).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    return policy, ckpt

def render_meta_policy_adaptation2(
    checkpoint_path: str,
    split: str = "test_interp",
    seed: int = 2026,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    device = torch.device(device)
    policy, ckpt = load_meta_policy(checkpoint_path, device=str(device))
    ppo_cfg = PPOConfig(**ckpt.get("ppo_cfg", {})) if "ppo_cfg" in ckpt else PPOConfig()
    sampler = MetaTaskSampler(split=split, seed=seed)
    task = sampler.sample()

    # 0-step render
    env0 = make_env_from_task(task, seed=seed, render=True)
    result0 = run_eval_episode(policy, env0, device=device, deterministic=True, save_traj=False)
    env0.close()
    print(
        f"[0-step] reward={result0['reward']:.3f}, "
        f"success={result0['success']}, collision={result0['collision']}, "
        f"trunc={result0['truncation']}, "
        f"min_goal_dist={result0['min_goal_dist']:.3f}, "
        f"final_goal_dist={result0['final_goal_dist']:.3f}, "
        f"completion={result0['completion_ratio']:.3f}"
    )

    # adapt once
    adapted = clone_policy(policy).to(device)
    env_support = make_env_from_task(task, seed=seed + 1, render=False)
    support_batch = collect_rollout(
        adapted,
        env_support,
        device=device,
        n_episodes=ppo_cfg.support_episodes,
    )
    adapted, _ = inner_adapt(adapted, support_batch, ppo_cfg, device)
    env_support.close()

    env1 = make_env_from_task(task, seed=seed + 2, render=True)
    result1 = run_eval_episode(adapted, env1, device=device, deterministic=True, save_traj=False)
    env1.close()
    print(
        f"[1-step] reward={result1['reward']:.3f}, "
        f"success={result1['success']}, collision={result1['collision']}, "
        f"trunc={result1['truncation']}, "
        f"min_goal_dist={result1['min_goal_dist']:.3f}, "
        f"final_goal_dist={result1['final_goal_dist']:.3f}, "
        f"completion={result1['completion_ratio']:.3f}"
    )

def render_meta_policy_adaptation1(
    checkpoint_path: str,
    split: str = "test_interp",
    seed: int = 2026,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    k_steps: int = 1,                     # 新增：适应步数
    render_final: bool = True,            # 是否渲染最终策略
):
    device = torch.device(device)
    policy, ckpt = load_meta_policy(checkpoint_path, device=str(device))
    ppo_cfg = PPOConfig(**ckpt.get("ppo_cfg", {})) if "ppo_cfg" in ckpt else PPOConfig()
    sampler = MetaTaskSampler(split=split, seed=seed)
    task = sampler.sample()

    # 0-step evaluation (without adaptation)
    env0 = make_env_from_task(task, seed=seed, render=render_final)   # 如果不需要渲染0-step可以设False，但保持原行为
    result0 = run_eval_episode(policy, env0, device=device, deterministic=True, save_traj=False)
    env0.close()
    print(
        f"[0-step] reward={result0['reward']:.3f}, "
        f"success={result0['success']}, collision={result0['collision']}, "
        f"min_goal_dist={result0['min_goal_dist']:.3f}"
    )

    # Start adaptation
    adapted = clone_policy(policy).to(device)
    for step in range(k_steps):
        # Collect a fresh support set with the current adapted policy
        env_support = make_env_from_task(task, seed=seed + step + 1, render=False)
        support_batch = collect_rollout(
            adapted,
            env_support,
            device=device,
            n_episodes=ppo_cfg.support_episodes,
            deterministic=False,   # 适应过程中使用随机探索
        )
        adapted, _ = inner_adapt(adapted, support_batch, ppo_cfg, device)
        env_support.close()

        # Optionally print intermediate performance (without rendering)
        if step < k_steps - 1 or not render_final:
            eval_env = make_env_from_task(task, seed=seed + 1000 + step, render=False)
            eval_result = run_eval_episode(adapted, eval_env, device=device, deterministic=True, save_traj=False)
            eval_env.close()
            print(
                f"[step={step+1}] reward={eval_result['reward']:.3f}, "
                f"success={eval_result['success']}, collision={eval_result['collision']}, "
                f"min_goal_dist={eval_result['min_goal_dist']:.3f}"
            )

    # Final evaluation with rendering (if requested)
    if render_final:
        env_final = make_env_from_task(task, seed=seed + k_steps + 100, render=True)
        result_final = run_eval_episode(adapted, env_final, device=device, deterministic=True, save_traj=False)
        env_final.close()
        print(
            f"[final after {k_steps} step(s)] reward={result_final['reward']:.3f}, "
            f"success={result_final['success']}, collision={result_final['collision']}, "
            f"min_goal_dist={result_final['min_goal_dist']:.3f}"
        )
    else:
        # Still print final metrics without rendering
        eval_env = make_env_from_task(task, seed=seed + k_steps + 200, render=False)
        result_final = run_eval_episode(adapted, eval_env, device=device, deterministic=True, save_traj=False)
        eval_env.close()
        print(
            f"[final after {k_steps} step(s)] reward={result_final['reward']:.3f}, "
            f"success={result_final['success']}, collision={result_final['collision']}, "
            f"min_goal_dist={result_final['min_goal_dist']:.3f}"
        )

    return adapted, result_final

def render_meta_policy_adaptation(
    checkpoint_path: str,
    split: str = "test_interp",
    seed: int = 2026,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    k_steps: int = 1,
    render_final: bool = True,
    render_0step: bool = False,          # 新增：是否渲染 0-step
    eval_seed: int | None = None,        # 新增：固定评估种子，保证可比
):
    device = torch.device(device)

    policy, ckpt = load_meta_policy(checkpoint_path, device=str(device))
    ppo_cfg = PPOConfig(**ckpt.get("ppo_cfg", {})) if "ppo_cfg" in ckpt else PPOConfig()

    sampler = MetaTaskSampler(split=split, seed=seed)
    task = sampler.sample()

    if eval_seed is None:
        eval_seed = seed + 9999   # 固定一个独立评估种子

    step_logs = []

    # =========================
    # 0-step evaluation
    # =========================
    env0 = make_env_from_task(task, seed=eval_seed, render=render_0step)
    result0 = run_eval_episode(
        policy,
        env0,
        device=device,
        deterministic=True,
        save_traj=False,
    )
    env0.close()

    step_logs.append({
        "step": 0,
        "reward": float(result0.get("reward", np.nan)),
        "success": float(result0.get("success", 0.0)),
        "collision": float(result0.get("collision", 0.0)),
        "min_goal_dist": float(result0.get("min_goal_dist", np.nan)),
        "final_goal_dist": float(result0.get("final_goal_dist", np.nan)),
        "completion": float(result0.get("completion", np.nan)),
    })

    print(
        f"[0-step] reward={result0['reward']:.3f}, "
        f"success={result0['success']}, collision={result0['collision']}, "
        f"min_goal_dist={result0['min_goal_dist']:.3f}"
    )

    # =========================
    # Start adaptation
    # =========================
    adapted = clone_policy(policy).to(device)

    for step in range(k_steps):
        # 每一步重新采 fresh support（这个做法是对的）
        env_support = make_env_from_task(
            task,
            seed=seed + 100 + step,
            render=False,
        )
        support_batch = collect_rollout(
            policy=adapted,
            env=env_support,
            device=device,
            n_episodes=ppo_cfg.support_episodes,
            deterministic=False,
        )
        env_support.close()

        adapted, support_info = inner_adapt(
            adapted,
            support_batch,
            ppo_cfg,
            device,
        )

        # 每一步都用同一个 eval_seed 评估，保证横向可比
        do_render = render_final and (step == k_steps - 1)

        eval_env = make_env_from_task(
            task,
            seed=eval_seed,
            render=do_render,
        )
        eval_result = run_eval_episode(
            adapted,
            eval_env,
            device=device,
            deterministic=True,
            save_traj=False,
        )
        eval_env.close()

        step_logs.append({
            "step": step + 1,
            "reward": float(eval_result.get("reward", np.nan)),
            "success": float(eval_result.get("success", 0.0)),
            "collision": float(eval_result.get("collision", 0.0)),
            "min_goal_dist": float(eval_result.get("min_goal_dist", np.nan)),
            "final_goal_dist": float(eval_result.get("final_goal_dist", np.nan)),
            "completion": float(eval_result.get("completion", np.nan)),
            "support_total_loss": float(support_info.get("total_loss", np.nan)),
            "support_param_delta_norm": float(support_info.get("param_delta_norm", np.nan)),
            "support_param_delta_max": float(support_info.get("param_delta_max", np.nan)),
            "support_approx_kl": float(support_info.get("approx_kl", np.nan)),
            "support_clip_fraction": float(support_info.get("clip_fraction", np.nan)),
        })

        print(
            f"[step={step+1}] reward={eval_result['reward']:.3f}, "
            f"success={eval_result['success']}, collision={eval_result['collision']}, "
            f"min_goal_dist={eval_result['min_goal_dist']:.3f}"
        )

    result_final = step_logs[-1]
    return adapted, result_final, step_logs

def _append_eval_result(bucket, k, result_dict):
    bucket[k]["reward"].append(float(result_dict.get("reward", np.nan)))
    bucket[k]["success"].append(float(result_dict.get("success", 0.0)))
    bucket[k]["collision"].append(float(result_dict.get("collision", 0.0)))
    bucket[k]["truncation"].append(float(result_dict.get("truncation", 0.0)))

    if "min_goal_dist" in result_dict:
        bucket[k]["min_goal_dist"].append(float(result_dict["min_goal_dist"]))
    if "final_goal_dist" in result_dict:
        bucket[k]["final_goal_dist"].append(float(result_dict["final_goal_dist"]))
    if "completion" in result_dict:
        bucket[k]["completion"].append(float(result_dict["completion"]))

def _summarize_bucket(bucket, k_list):
    stats = {}
    for k in k_list:
        stats[k] = {}
        for metric_name, values in bucket[k].items():
            arr = np.asarray(values, dtype=np.float64)
            stats[k][f"{metric_name}_mean"] = float(np.nanmean(arr))
            stats[k][f"{metric_name}_std"] = float(np.nanstd(arr))
            stats[k][f"{metric_name}_n"] = int(np.sum(~np.isnan(arr)))
    return stats

def _plot_batch_adaptation_stats(stats, split_name, save_path):
    k_list = sorted(stats.keys())

    def get_curve(metric):
        mean = [stats[k].get(f"{metric}_mean", np.nan) for k in k_list]
        std = [stats[k].get(f"{metric}_std", 0.0) for k in k_list]
        return np.asarray(mean, dtype=np.float64), np.asarray(std, dtype=np.float64)

    reward_mean, reward_std = get_curve("reward")
    success_mean, success_std = get_curve("success")
    collision_mean, collision_std = get_curve("collision")
    trunc_mean, trunc_std = get_curve("truncation")
    min_goal_mean, min_goal_std = get_curve("min_goal_dist")
    final_goal_mean, final_goal_std = get_curve("final_goal_dist")
    completion_mean, completion_std = get_curve("completion")

    fig, axes = plt.subplots(4, 1, figsize=(10, 16), sharex=True)

    # 1) reward
    ax = axes[0]
    ax.plot(k_list, reward_mean, marker="o", label="reward_mean")
    ax.fill_between(k_list, reward_mean - reward_std, reward_mean + reward_std, alpha=0.2)
    ax.set_title(f"{split_name}: Average Adaptation Reward")
    ax.set_ylabel("Reward")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 2) distances
    ax = axes[1]
    if not np.all(np.isnan(min_goal_mean)):
        ax.plot(k_list, min_goal_mean, marker="o", label="min_goal_dist_mean")
        ax.fill_between(k_list, min_goal_mean - min_goal_std, min_goal_mean + min_goal_std, alpha=0.2)
    if not np.all(np.isnan(final_goal_mean)):
        ax.plot(k_list, final_goal_mean, marker="o", label="final_goal_dist_mean")
        ax.fill_between(k_list, final_goal_mean - final_goal_std, final_goal_mean + final_goal_std, alpha=0.2)
    ax.set_title(f"{split_name}: Distance Metrics")
    ax.set_ylabel("Distance")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 3) success / collision / truncation
    ax = axes[2]
    ax.plot(k_list, success_mean, marker="o", label="success_rate")
    ax.plot(k_list, collision_mean, marker="o", label="collision_rate")
    ax.plot(k_list, trunc_mean, marker="o", label="truncation_rate")
    ax.set_title(f"{split_name}: Success / Collision / Truncation")
    ax.set_ylabel("Rate")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 4) completion
    ax = axes[3]
    if not np.all(np.isnan(completion_mean)):
        ax.plot(k_list, completion_mean, marker="o", label="completion_mean")
        ax.fill_between(
            k_list,
            completion_mean - completion_std,
            completion_mean + completion_std,
            alpha=0.2
        )
        ax.legend()
    else:
        ax.text(0.5, 0.5, "completion unavailable", ha="center", va="center", transform=ax.transAxes)

    ax.set_title(f"{split_name}: Completion")
    ax.set_xlabel("Adaptation Step")
    ax.set_ylabel("Completion")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def evaluate_adaptation_curve_on_split(
    checkpoint_path: str,
    split: str = "test_interp",
    n_tasks: int = 20,
    k_list=(0, 1, 2, 4, 8, 16),
    seed: int = 2026,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    override_support_episodes: Optional[int] = None,
):
    """
    在一个 split 上随机抽 n_tasks 个任务，
    对每个任务统计 0/1/2/4/8/16 步适应后的平均表现。
    """
    device = torch.device(device)
    meta_policy, ckpt = load_meta_policy(checkpoint_path, device=str(device))
    ppo_cfg = PPOConfig(**ckpt.get("ppo_cfg", {})) if "ppo_cfg" in ckpt else PPOConfig()

    if override_support_episodes is not None:
        ppo_cfg.support_episodes = override_support_episodes

    k_list = sorted(set(int(k) for k in k_list))
    assert k_list[0] == 0, "k_list 里最好包含 0-step"
    max_k = max(k_list)

    sampler = MetaTaskSampler(split=split, seed=seed)

    bucket = {k: defaultdict(list) for k in k_list}
    raw_records = []

    print(f"\n===== Batch Meta-Test on {split} | n_tasks={n_tasks} | k_list={k_list} =====")

    for task_idx in range(n_tasks):
        task = sampler.sample()

        # 每个 task 都从同一个 meta init 出发
        base_policy = clone_policy(meta_policy).to(device)

        # 为了公平比较：同一 task 的各个 k-step 评估共用同一个 eval seed
        base_seed = seed + task_idx * 10000
        eval_seed = base_seed + 999

        # -------- 0-step --------
        env_eval0 = make_env_from_task(task, seed=eval_seed, render=False)
        result0 = run_eval_episode(
            base_policy,
            env_eval0,
            device=device,
            deterministic=True,
            save_traj=False,
        )
        env_eval0.close()

        _append_eval_result(bucket, 0, result0)
        raw_records.append({
            "task_idx": task_idx,
            "split": split,
            "k": 0,
            **{k: (float(v) if isinstance(v, (int, float, np.floating, np.integer, bool)) else v)
               for k, v in result0.items()}
        })

        adapted_policy = base_policy

        # -------- 1..max_k step adaptation --------
        for step in range(1, max_k + 1):
            # fresh support rollout
            env_support = make_env_from_task(task, seed=base_seed + step, render=False)
            support_batch = collect_rollout(
                policy=adapted_policy,
                env=env_support,
                device=device,
                n_episodes=ppo_cfg.support_episodes,
                deterministic=False,
            )
            env_support.close()

            adapted_policy, _ = inner_adapt(
                adapted_policy,
                support_batch,
                ppo_cfg,
                device,
            )

            if step in k_list:
                env_eval = make_env_from_task(task, seed=eval_seed, render=False)
                result = run_eval_episode(
                    adapted_policy,
                    env_eval,
                    device=device,
                    deterministic=True,
                    save_traj=False,
                )
                env_eval.close()

                _append_eval_result(bucket, step, result)
                raw_records.append({
                    "task_idx": task_idx,
                    "split": split,
                    "k": step,
                    **{k: (float(v) if isinstance(v, (int, float, np.floating, np.integer, bool)) else v)
                       for k, v in result.items()}
                })

        print(f"[{split}] task {task_idx + 1}/{n_tasks} done")

    stats = _summarize_bucket(bucket, k_list)

    print(f"\n===== Summary: {split} =====")
    for k in k_list:
        reward_mean = stats[k].get("reward_mean", np.nan)
        success_mean = stats[k].get("success_mean", np.nan)
        collision_mean = stats[k].get("collision_mean", np.nan)
        min_goal_mean = stats[k].get("min_goal_dist_mean", np.nan)
        final_goal_mean = stats[k].get("final_goal_dist_mean", np.nan)
        completion_mean = stats[k].get("completion_mean", np.nan)

        print(
            f"k={k:>2d} | "
            f"reward={reward_mean:>8.3f} | "
            f"success={success_mean:>6.3f} | "
            f"collision={collision_mean:>6.3f} | "
            f"min_goal_dist={min_goal_mean:>6.3f} | "
            f"final_goal_dist={final_goal_mean:>6.3f} | "
            f"completion={completion_mean:>6.3f}"
        )

    return stats, raw_records

def batch_meta_test_20tasks(
    checkpoint_path: str,
    n_tasks: int = 20,
    k_list=(0, 1, 2, 4, 8, 16),
    seed: int = 2026,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    override_support_episodes: Optional[int] = None,
    save_dir: Optional[str] = None,
):
    """
    同时在 test_interp / test_extrap 上各抽 n_tasks 个任务做批量元测试。
    """
    if save_dir is None:
        ckpt_dir = os.path.dirname(checkpoint_path)
        save_dir = os.path.join(ckpt_dir, "batch_meta_test_20tasks")

    os.makedirs(save_dir, exist_ok=True)

    all_results = {}

    for split in ["test_interp", "test_extrap"]:
        stats, raw_records = evaluate_adaptation_curve_on_split(
            checkpoint_path=checkpoint_path,
            split=split,
            n_tasks=n_tasks,
            k_list=k_list,
            seed=seed,
            device=device,
            override_support_episodes=override_support_episodes,
        )

        fig_path = os.path.join(save_dir, f"{split}_adaptation_curve_mean.png")
        _plot_batch_adaptation_stats(stats, split, fig_path)

        json_path = os.path.join(save_dir, f"{split}_raw_records.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(raw_records, f, ensure_ascii=False, indent=2)

        summary_path = os.path.join(save_dir, f"{split}_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        all_results[split] = {
            "stats": stats,
            "raw_records": raw_records,
            "figure_path": fig_path,
            "summary_path": summary_path,
        }

        print(f"[Saved] {split} figure -> {fig_path}")
        print(f"[Saved] {split} raw    -> {json_path}")
        print(f"[Saved] {split} summary-> {summary_path}")

    return all_results

def plot_meta_adaptation_curve(step_logs, save_path=None):
    steps = [x["step"] for x in step_logs]
    rewards = [x.get("reward", np.nan) for x in step_logs]
    min_goal_dists = [x.get("min_goal_dist", np.nan) for x in step_logs]
    final_goal_dists = [x.get("final_goal_dist", np.nan) for x in step_logs]
    completions = [x.get("completion", np.nan) for x in step_logs]
    successes = [x.get("success", np.nan) for x in step_logs]
    collisions = [x.get("collision", np.nan) for x in step_logs]

    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    # 1) reward
    axes[0].plot(steps, rewards, marker="o", label="reward")
    axes[0].set_ylabel("Reward")
    axes[0].set_title("Adaptation Curve: Reward")
    axes[0].grid(True)
    axes[0].legend()

    # 2) distance
    axes[1].plot(steps, min_goal_dists, marker="o", label="min_goal_dist")
    axes[1].plot(steps, final_goal_dists, marker="o", label="final_goal_dist")
    axes[1].plot(steps, completions, marker="o", label="completion")
    axes[1].set_ylabel("Distance / Completion")
    axes[1].set_title("Adaptation Curve: Distance / Completion")
    axes[1].grid(True)
    axes[1].legend()

    # 3) success/collision
    axes[2].plot(steps, successes, marker="o", label="success")
    axes[2].plot(steps, collisions, marker="o", label="collision")
    axes[2].set_xlabel("Adaptation Step")
    axes[2].set_ylabel("Rate")
    axes[2].set_title("Adaptation Curve: Success / Collision")
    axes[2].grid(True)
    axes[2].legend()

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")

    plt.show()

if __name__ == "__main__":
    # 1) train fixed-task PPO sanity check
    # policy, history, save_dir = run_fomaml_ppo_experiment()
    # times= datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # print(f"训练结束，保存在: {save_dir}，训练结束时间：{times}，当前训练内容：baseline")

    # 2) optional render after training
    render_after_train = True
    if render_after_train:
        adapted, result_final, step_logs = render_meta_policy_adaptation(
            checkpoint_path="experiments/2026-05-28_16-23-22_baseline/figure/standard_fomaml_baseline/meta_policy_final.pt",
            split="test_interp",
            seed=2026,
            k_steps=30,
            render_final=True,
            render_0step=False,
        )
        print(f"baseline")
        plot_meta_adaptation_curve(
            step_logs,
            save_path=FIGURE_DIR,
        )

        # checkpoint_path = "experiments/2026-04-03_23-57-01/figure/standard_fomaml_baseline/meta_policy_final.pt"

        # batch_results = batch_meta_test_20tasks(
        #     checkpoint_path=checkpoint_path,
        #     n_tasks=20,
        #     k_list=(0, 1, 2, 4, 8, 16),
        #     seed=2026,
        #     device="cuda" if torch.cuda.is_available() else "cpu",
        #     override_support_episodes=None,   # 想强行改 support_episodes 就填整数，比如 18
        # )
