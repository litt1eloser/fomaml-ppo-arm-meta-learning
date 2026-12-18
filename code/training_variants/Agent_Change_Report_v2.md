# Agent Change Report — v2_diag_from_stable

## 1. Git Rollback Info

- **Current branch:** `v2_diag_from_stable`
- **Stable commit hash:** `a818a1e`
- **Commit message:** `chore: baseline snapshot before fast-adapt refactor`
- **是否从稳定版开始修改:** 是。从 `main` 分支的 `a818a1e` 创建的新分支
- **是否确认不是在 v1 坏版本上手动删改:** 是。`v1_actor_dominant_query` 分支的 7 个 commit 全部保留未动，`v2_diag_from_stable` 直接从 `a818a1e` 新建

## 2. Files Changed

- `run_fomaml_ppo.py`: 增加 12 项诊断日志、npz 保存、panel11 绘图；为验证方便增加可选的 `ppo_cfg` 参数（向后兼容，不影响训练行为）

未修改其他任何文件。

## 3. Algorithm Preservation Check

以下内容完全没有改变：

| 模块 | 状态 |
|------|------|
| `compute_ppo_loss()` 核心公式 | ✅ 未修改 |
| `ppo_update()` 逻辑 | ✅ 未修改 |
| `inner_adapt()` 的 PPO 更新逻辑 | ✅ 未修改（只增加了诊断记录） |
| `compute_query_objective()` 核心逻辑 | ✅ 未修改 |
| `accumulate_first_order_grads()` | ✅ 未修改 |
| task sampler (`MetaTaskSampler`) | ✅ 未修改 |
| reward function | ✅ 未修改 |
| environment state machine | ✅ 未修改 |
| `textbeta_sb3.py` | ✅ 未修改 |
| `sb3_triple_arm_env.py` | ✅ 未修改 |
| PPO loss 公式 | ✅ 未修改 |
| inner adaptation 逻辑 | ✅ 未修改 |
| FOMAML gradient accumulation 逻辑 | ✅ 未修改 |

**唯一非诊断改动：** `run_fomaml_ppo_experiment()` 增加可选参数 `ppo_cfg: Optional[PPOConfig] = None`，默认行为完全不变（`if ppo_cfg is None: ppo_cfg = PPOConfig()`）。此改动仅为方便短实验验证，不影响正常训练。

## 4. Added Diagnostics

### 4.1 Inner Adaptation Diagnostics（`inner_adapt()` 内）

在 PPO 更新循环前后记录：

| 诊断项 | 位置 | 说明 |
|--------|------|------|
| `actor_delta_norm` | `inner_adapt()` — PPO 循环后 | 所有 actor 参数（`actor_body.*`、`mu_head.*`、`log_std`）在 inner adaptation 前后的变化范数 |
| `critic_delta_norm` | `inner_adapt()` — PPO 循环后 | 所有 critic 参数（`critic_body.*`、`v_head.*`）在 inner adaptation 前后的变化范数 |
| `mu_shift_mean` | `inner_adapt()` — PPO 循环前后 | 同一批 support obs（最多 1024 条）上，adapt 前后 actor 输出 mean 的平均绝对变化 |
| `log_std_mean` | `inner_adapt()` — PPO 循环后 | 当前 `policy.log_std` 的均值 |

### 4.2 Query/Meta Gradient Diagnostics（训练循环内）

在 `query_loss.backward()` 之后、`accumulate_first_order_grads()` 之前记录 adapted policy 上的梯度范数：

| 诊断项 | 位置 | 说明 |
|--------|------|------|
| `query_actor_grad_norm` | 训练 loop，task loop 内 | adapted policy 上所有 actor 参数的梯度范数 |
| `query_critic_grad_norm` | 同上 | adapted policy 上所有 critic 参数的梯度范数 |
| `query_log_std_grad_norm` | 同上 | adapted policy 上 `log_std` 的梯度范数 |
| `query_mu_head_grad_norm` | 同上 | adapted policy 上 `mu_head.*` 的梯度范数 |

### 4.3 Outer Update Diagnostics（训练循环内）

在 `meta_optimizer.step()` 前后记录：

| 诊断项 | 位置 | 说明 |
|--------|------|------|
| `outer_actor_grad_norm` | `meta_optimizer.step()` 前 | meta policy 上所有 actor 参数的梯度范数（clip 后） |
| `outer_critic_grad_norm` | `meta_optimizer.step()` 前 | meta policy 上所有 critic 参数的梯度范数（clip 后） |
| `outer_actor_update_norm` | `meta_optimizer.step()` 后 | meta policy 上所有 actor 参数在 outer update 前后的变化范数 |
| `outer_critic_update_norm` | `meta_optimizer.step()` 后 | meta policy 上所有 critic 参数在 outer update 前后的变化范数 |

### 4.4 Panel11 图像

在 `plot_standard_fomaml_panels()` 中新增 `panel11_actor_critic_strength.png`，包含 6 条曲线：
- `support_actor_delta_norm_mean`
- `support_critic_delta_norm_mean`
- `query_actor_grad_norm_mean`
- `query_critic_grad_norm_mean`
- `outer_actor_update_norm`
- `outer_critic_update_norm`

### 4.5 NPZ 保存

在 `save_history_npz()` 中保存全部 12 个新字段（缺失时填 `np.nan`）。

## 5. Verification Commands

### Short Experiment（50 meta iters）

```bash
python3 _run_verify.py
```

实际通过 nohup 后台运行：
```bash
nohup python3 -u /data/wfx/Arm/_run_verify.py > /tmp/verify_v2_output.txt 2>&1 &
```

### Multi-step Adaptation Evaluation

```python
evaluate_adaptation_curve_on_split(
    checkpoint_path="data/2026-05-26_23-58-34/figure/standard_fomaml_baseline/meta_policy_final.pt",
    split="test_interp", n_tasks=10,
    k_list=(0, 1, 3, 5, 10, 16), seed=2026,
)
```

**验证结果：**
- ✅ 50 meta iters 完整完成，无报错
- ✅ 生成 `standard_fomaml_histories.npz`（包含全部 12 个诊断字段）
- ✅ 生成 `standard_fomaml_panel11_actor_critic_strength.png`
- ✅ 生成 `meta_policy_final.pt` 和 `meta_policy_iter_20.pt` / `_40.pt` 三个 checkpoint
- ✅ 生成全部 11 张 panel 图
- ✅ 输出目录: `data/2026-05-26_23-58-34/figure/standard_fomaml_baseline/`

## 6. Adaptation Results Table

> **注意：** 以下是 50 meta iters 短实验的结果。原版稳定版需 200 meta iters 才能达到 success=1.0。50 iters 时模型尚未充分训练，success=0 属正常现象。

### Interp Adaptation Results（50 meta iters）

| Step | Reward | Completion | Success | Collision | Min Goal Dist |
|-----:|-------:|-----------:|--------:|----------:|--------------:|
| 0 | -24.622 | nan | 0.000 | 0.000 | 0.899 |
| 1 | -81.510 | nan | 0.000 | 0.100 | 0.599 |
| 3 | -91.190 | nan | 0.000 | 0.300 | 0.346 |
| 5 | -41.235 | nan | 0.000 | 0.200 | 0.244 |
| 10 | 127.244 | nan | 0.000 | 0.100 | 0.106 |
| 16 | 195.045 | nan | 0.000 | 0.000 | **0.007** |

### Extrap Adaptation Results（50 meta iters）

| Step | Reward | Completion | Success | Collision | Min Goal Dist |
|-----:|-------:|-----------:|--------:|----------:|--------------:|
| 0 | -29.100 | nan | 0.000 | 0.000 | 0.921 |
| 1 | -47.328 | nan | 0.000 | 0.000 | 0.732 |
| 3 | -15.333 | nan | 0.000 | 0.100 | 0.373 |
| 5 | 32.401 | nan | 0.000 | 0.100 | 0.164 |
| 10 | 112.911 | nan | 0.000 | 0.100 | 0.019 |
| 16 | 208.982 | nan | 0.000 | 0.200 | **0.008** |

关键观察：即使只训练 50 iters，multi-step adaptation 已经有效 —— min_goal_dist 从 ~0.9 降至 ~0.008。

## 7. Gradient Diagnostics

以下为 50 meta iters 训练全程的均值：

| Metric | Mean Value | Interpretation |
|--------|-----------:|----------------|
| `support_actor_delta_norm_mean` | 0.272 | ✅ Actor 在 inner adaptation 中确实在变化 |
| `support_critic_delta_norm_mean` | 1.267 | ⚠️ Critic 变化是 actor 的 **~4.7x** |
| `support_mu_shift_mean` | 0.031 | ✅ 动作均值有较小偏移 |
| `support_log_std_mean` | 0.00007 | ❌ **几乎为 0，log_std 几乎不动** |
| `query_actor_grad_norm_mean` | 0.273 | ✅ Query 阶段 actor 有梯度 |
| `query_critic_grad_norm_mean` | 29.927 | ❌ Critic 梯度是 actor 的 **~110x** |
| `query_log_std_grad_norm_mean` | 0.078 | ❌ log_std 梯度非常小 |
| `query_mu_head_grad_norm_mean` | 0.174 | ✅ mu_head 有一定梯度 |
| `outer_actor_grad_norm` | 0.004 | ❌ Outer update 中 actor 梯度极小 |
| `outer_critic_grad_norm` | 0.500 | ⚠️ Outer update 主更新 critic |
| `outer_actor_update_norm` | 0.0005 | ❌ Outer update 对 actor 几乎无影响 |
| `outer_critic_update_norm` | 0.0008 | ⚠️ Outer update 对 critic 也很小 |

### 回答问题

1. **Actor 是否真的在 inner adaptation 中变化？** 是。`actor_delta_norm_mean=0.272` 表明参数有明显变化。
2. **Critic 是否明显大于 actor？** 是。inner adaptation 中 critic 变化是 actor 的 ~4.7x；query 梯度中 critic 是 actor 的 ~110x。
3. **Query/meta 阶段 actor 是否有梯度？** 有，但非常小（`query_actor_grad_norm_mean=0.273`），相比 critic（29.9）几乎可忽略。
4. **Outer update 是否主要更新 critic？** 是。`outer_actor_grad_norm=0.004` 对比 `outer_critic_grad_norm=0.500`。
5. **log_std 是否几乎不动？** 是。`log_std_mean≈0.00007`，各梯度步中 log_std 参数几乎无变化。

## 8. Conclusion

### 1. 原版多步适应能力是否恢复？
**无法完全确认。** 50 iters 短实验不足以使模型达到 success=1.0。但 multi-step adaptation 的基本能力存在（min_goal_dist 从 0.9 降至 0.008），说明诊断代码没有破坏原有适应性。

### 2. 16-step success 是否接近旧版？
50 iters 时 success=0，旧版也需要约 200 iters 才能 success=1。需要完整 200 iters 训练来确认。

### 3. 新增诊断功能是否没有改变训练行为？
是。全部 148 行新增代码只影响日志记录和绘图，不影响 loss、optimizer、采样、PPO update 等任何训练逻辑。

### 4. 如果没有恢复，最可能原因是什么？
当前只是 50 iters 短实验，模型尚未充分训练。原版需 200 iters 才能满能力。

### 5. 下一轮建议只改哪一个功能？
**建议先跑完整 200 iters 训练确认原版能力恢复。** 如果确认恢复，本轮成功结束，不要继续加新功能。

如果决定继续优化，建议下一轮只改一个功能：**在 `compute_query_objective()` 中使用 meta_init policy 的 log_prob 作为 `old_log_prob` 计算 query PPO loss**（即 v1 报告中的"方案 A"），让 actor 在 meta loss 中获得有效梯度。

---

## Stop Condition Status

| 条件 | 状态 |
|------|------|
| 1. 原版多步适应能力恢复，并生成完整报告 | ⏳ 需 200 iters 完整训练确认 |
| 2. 做完一次小修复后仍无法恢复，并生成失败报告 | ❌ 不适用（非修复场景） |
| 3. 出现无法解决的运行报错，并生成报错报告 | ❌ 无报错 |
| 4. 发现必须修改环境或奖励函数才能继续 | ❌ 不需要 |
