# Agent Change Report — v1_actor_dominant_query

## Task
按照 FOMAML_PPO_快速适应改造指令书.md，对 `run_fomaml_ppo.py` 实施改造：
- 拆分 support/query 的 VF 权重（query_vf_coef=0.05）
- 新增 actor/critic 分离诊断日志
- 加入 PPO KL early stop（target_kl=0.03）
- 新增 panel11 Actor/Critic Adaptation Strength 图

## Files Changed
- `run_fomaml_ppo.py`: +128/-4 行，涉及 PPOConfig、ppo_update、compute_query_objective、inner_adapt、主训练循环、save_history_npz、plot_standard_fomaml_panels

## Key Code Changes
| 位置 | 修改内容 |
|------|---------|
| PPOConfig | 新增 support_vf_coef(0.5), query_vf_coef(0.05), query_entropy_coef(1e-4), target_kl(0.03), eval_adaptation_steps, multi-step 字段 |
| ppo_update | vf_coef → support_vf_coef；加入 KL early stop（双层 break + early_stop 日志） |
| compute_query_objective | vf_coef → query_vf_coef, query_entropy_coef |
| 参数分组函数（新增） | actor_named_parameters, critic_named_parameters, param_delta_stats |
| inner_adapt | 新增 actor_delta_norm, critic_delta_norm, mu_shift_mean, log_std_mean 等 8 个诊断指标 |
| 训练循环 iter_log | 新增 4 个 actor/critic 聚合均值字段 |
| save_history_npz | 新增 4 个 npz 字段 |
| plot_standard_fomaml_panels | 新增 panel11 (Actor/Critic Adaptation Strength) |

## Verification Run
实验 1：`2026-05-26_20-07-04` —— 基于 v1_actor_dominant_query 分支的完整训练（200 meta iters）
实验 2：`2026-05-26_22-28-42` —— 只有一张 figure.png，无 npz/checkpoint，训练未完整完成

## Results

### 实验 1 完整结果

#### 1. 是否报错
训练 200 个 meta iteration 完整完成，未报错。输出了 200 步的完整 npz 和 11 张 panel 图。

#### 2. 核心指标（最后 5 个 eval point）

| 指标 | 0-step（适应前） | 1-step（适应后） | 变化 |
|------|-----------------|-----------------|------|
| Interp Success | 0.0% | 0.0% | ❌ 完全无改善 |
| Extrap Success | 0.0% | 0.0% | ❌ 完全无改善 |
| Interp Completion Ratio | 0.0 | 0.0 | ❌ 无进展 |
| Extrap Completion Ratio | 0.0 | 0.0 | ❌ 无进展 |
| Interp Reward | -194.3 | -117.7 | 有改善但仍为负 |
| Extrap Reward | -134.6 | -28.8 | 有改善但仍为负 |
| Interp Collision | 50% | 20% | ✅ 碰撞下降 |
| Extrap Collision | 50% | 10% | ✅ 碰撞下降 |
| Interp Truncation | 50% | 80% | ⚠️ 截断率上升（可能因为存活更久） |
| Interp Min Goal Dist | 0.44 | 0.61 | ❌ 反而变差 |

#### 3. Actor/Critic 诊断（关键发现）

| 诊断指标 | 全程范围 | 含义 |
|---------|---------|------|
| actor_delta_norm_mean | 0.14 ~ 0.28 | ✅ actor 在动，但幅度很小 |
| critic_delta_norm_mean | 0.45 ~ 1.38 | ❌ critic 变动是 actor 的 3~5 倍 |
| 比例 critic/actor | **3x ~ 5x** | ⚠️ inner adaptation 偏好动 critic |
| mu_shift_mean | 0.09 ~ 0.17 | 动作均值有一定偏移 |
| log_std_mean | -0.0006 ~ 0.0008 | ❌ **几乎为 0**，方差未被有效塑造 |

#### 4. Query Loss 分解（⚠️ 核心问题）

| 指标 | 最终值 | 说明 |
|------|-------|------|
| query_policy_loss_mean | ~0.0 | ❌ Policy 梯度几乎为 0 |
| query_value_loss_mean | 155.1 | ❌ Value loss 是 policy loss 的 **万倍级** |
| meta_loss （= policy + 0.05×value） | 7.75 | 其中 96%+ 来自 value loss 的残差 |
| meta loss 中 policy 贡献占比 | **约 0.04%** | ⚠️ Actor 在 meta loss 中几乎没有有效的梯度信号 |

#### 5. KL / Clip 诊断

| 指标 | 范围 | 含义 |
|------|------|------|
| support_approx_kl_mean | 0.004~0.009 | ✅ 远低于 target_kl=0.03，KL early stop 未触发 |
| support_clip_fraction_mean | 0.04~0.12 | ✅ 正常范围的 PPO clipping |

### 6. 实验 2
训练数据不完整，只有一张 figure.png（无法直接查看内容），无 npz / checkpoint 产出。

## Open Problems

### 问题 1（严重）：query_vf_coef=0.05 未能让 actor 主导 meta loss
即使 query_vf_coef 降到 0.05，query_policy_loss 约等于 0，而 value loss 约 100+。经过 0.05 缩放后，meta loss 中 policy 的贡献仍不足 1%。本质原因：
- PPO 的 policy loss 在 **adapted policy** 上做 query rollout 时，old_log_prob 和 new_log_prob 来自**同一个 adapted policy**（不是在 meta init 上），所以 ratio ≈ 1，policy loss ≈ 0
- 也就是说，`compute_query_objective()` 当前的 `compute_ppo_loss()` 调用方式，无法产生有效的 actor 梯度

### 问题 2（中）：actor 仅在 support/inner update 中变化，而非 meta/outer update
actor_delta_norm 显示 support inner update 确实改变了 actor，但这个改变是通过 inner PPO 驱动的，而非 meta 梯度。meta 梯度本身（通过 FOMAML 从 query loss 反传）对 actor 几乎无贡献。

### 问题 3（中）：log_std 未被有效更新
log_std_mean 在 -0.0006~0.0008 之间波动，说明 log_std 参数几乎不变化，可能导致探索不足。

### 问题 4（轻）：实验 2 训练未完整完成
原因不明，需检查是否运行时被中断或报错。

## Next Suggested Step

**方案 A（推荐）：修改 query objective 的计算方式**

当前 `compute_query_objective()` = `compute_ppo_loss()` 在 adapted policy 上计算 PPO loss。但 adapted policy 在 query rollout 时已经固定，old_log_prob == new_log_prob，导致 policy loss ≈ 0。

建议改为：
1. 在 query rollout 时同时保留 meta_init policy 的 log_prob
2. 用 meta_init 的 log_prob 作为 old_log_prob 计算 PPO loss
3. 这样 query loss 的 policy gradient 可以直接反映"adapted policy 相对于原策略的改进"

或者在 query 上也计算**策略梯度（REINFORCE）** 而非 PPO：
```python
query_loss = -(adapted_log_prob * advantage).mean()
```

**方案 B：完全去除 query value loss**
设置 `query_vf_coef=0.0`，meta loss 只保留策略梯度部分。

**方案 C：换个 meta 方法**
考虑 Reptile（直接做参数插值，不依赖 query loss 的梯度结构），或 MAML 二阶梯度。

**方案 D：回退诊断**
先确认现有代码在 baseline（不改任何东西）下是否也存在 policy loss ≈ 0 的问题。如果是，可能问题出在 `collect_rollout` + `ppo_update` 的交互方式本身。

我认为先做 **方案 D → 方案 A** 的顺序最稳妥。
