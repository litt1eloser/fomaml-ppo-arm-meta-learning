# 高熵元学习 FOMAML-PPO（三机械臂）实验数据整理报告

整理对象：`luminous:/data/wfx/Arm`　　整理时间：2026-12-18　　性质：只读盘点，未重新训练、未重新评估、未修改任何原始文件。
随附 GitHub 仓库：<https://github.com/litt1eloser/fomaml-ppo-arm-meta-learning>（本文件即仓库内 `REPORT.md`）。

---

## 0. 一句话结论

项目是**三机械臂协同避障任务的 FOMAML-PPO 快速适应**，核心自变量是熵正则化的**系数与作用位置（Support 内循环 / Query 外循环 / 全 9 维 / 仅有效动作维 / 是否线性衰减）**。正式实验为 6 个熵系数（0–0.005）× 3 个训练 seed（42/43/44）× 3 个 eval seed × 2 个 split（interp / extrap），观测最优为 **λ=0.002 全 9 维 Support 内循环熵**，MTS = 56.58 ± 8.37（λ=0 基线 43.01 ± 11.67，+13.57）；但 3 个训练 seed 中仅 2 个提升（61.46 / 46.91 / 61.37），跨训练 seed 方差大，未达统计显著。**所有脚本均不保存适应后的模型权重、不保存逐 step 轨迹、没有录制仿真视频**；现存轨迹只有训练期诊断用的单张静态图。

---

## 1. 任务与环境设置

| 项目 | 设置 | 来源 |
|---|---|---|
| 环境 | 三机械臂协同避障（`SB3TripleArmEnv` 封装自 `textbeta_sb3.py`） | `code/formal/sb3_triple_arm_env.py`、`textbeta_sb3.py` |
| 状态维度 | 50 维 = 三臂关节/末端 39 维 + 目标/障碍相关 5 维 + 阶段/顺序编码 6 维 | 正式训练脚本 `STATE_DIM = 50` |
| 动作维度 | 9 维连续（3 臂 × 3 关节），高斯策略 + tanh 压缩 | `MLPActorCritic(obs_dim=50, act_dim=9, hidden=(256,256))` |
| 单 episode 长度 | 600 步（`MAX_STEPS=600`） | `textbeta_sb3.py` |
| 成功判据 | 末端到目标距离 < `TARGET_THRESHOLD=0.07` 并完成目标序列 | `textbeta_sb3.py` |
| 任务序列 | 固定 `seq=[0,1,2]`、`difficulty=2`、`skip_prepare=True`、`strict_waiting=True`、`reward_mode="current"`、`gate_mode="off"` | `MetaTaskSampler._sample_common()` |
| 变化维度 | 只变动态障碍物参数：运动模式 `axis_x / axis_y / circle`（各 1/3 概率）、速度、振幅、圆心、半径、角速度 | `MetaTaskSampler.sample()` |
| 有效动作维 mask | 3 臂 × 3 维：`prepare` 阶段三臂的第 0:2 维有效；`alternate` 阶段仅当前激活臂的第 0:2 维有效；其余维度无效 | `get_action_mask_from_env()` |

### 1.1 任务分布（MetaTaskSampler）

| split | 轴运动（axis_x / axis_y，各 1/2） | 圆周运动 circle（1/2） |
|---|---|---|
| `train` | speed U(0.006, 0.014)；amplitude U(0.12, 0.22)；center x U(0.45,0.75) y U(-0.10,0.18)；radius 0.18；omega 0.08 | center x U(0.45,0.70) y U(-0.05,0.20)；radius U(0.10,0.20)；omega U(0.05,0.10) |
| `test_interp` | speed ∈ {0.007,0.009,0.011,0.013}；amplitude ∈ {0.14,0.18,0.21}；center x U(0.46,0.74) y U(-0.08,0.16)；radius 0.18；omega 0.08 | center x U(0.46,0.69) y U(-0.04,0.18)；radius ∈ {0.12,0.16,0.19}；omega ∈ {0.055,0.070,0.085,0.095} |
| `test_extrap` | speed U(0.014, 0.018)；amplitude U(0.22, 0.26)；center x U(0.35,0.85) y U(-0.18,0.28)；radius 0.18；omega 0.08 | center x U(0.35,0.80) y U(-0.15,0.28)；radius U(0.20,0.25)；omega U(0.10,0.13) |

### 1.2 正式评估协议（`experiment_runs/.jobs/eval__full__*.json`）

- 测试任务：每个 split 用 `task_seed=20260529` 固定采 10 个任务；每个任务在 `adapt_step` 处重复测 `n_eval_episodes=10` 个 episode（`eval_seed_base=300000 + eval_seed_id*100000 + task_idx*10000 + ep_idx`，策略 `deterministic=True`）。
- 适应过程：对每个任务从 `meta_policy_final.pt` clone 出 `adapted`，每走 1 个适应步用 `support_seed_base=200000+eval_seed_id*100000+task_idx*10000+step` 采 `support_episodes=18` 条随机策略 rollout，调用一次 `inner_adapt`（PPO 内循环，`update_epochs=3`，`inner_lr=1e-4`）；在第 0、1、2、4、8、11、14、16、20、21、24、28 步处评估（共 12 个点，`max_step=28`）。
- 测试期熵系数：`support_entropy_coef=0.0`、`query_entropy_coef=0.0`（**测试时不加任何熵正则，只衡量训练期熵的作用**）。
- 三个 eval seed（0/1/2）只改变测试任务实例与评估 episode 种子；训练 seed（42/43/44）改变元训练全过程。
- `rng_mode="per_task"`、`fast_test=True` 为 7 月“评估修复”版设置；早期 A/C 系列（5 月底）使用旧评估器，数值不完全可直接对比。

### 1.3 评分指标 MTS（`calculate_mts.py`）

对每个 split 先把 10 个任务的曲线按 `adapt_step` 求平均得到 `success_rate(k)`、`collision_rate(k)`，再算：

- `A_s = trapezoid_auc(success_rate, adapt_step) / 28`
- `V_90 = 1 - T_90/28`（第一次到达 90% 成功率的适应步数；从未达到则 0）
- `F_s = success_rate(28)`
- `Q_s = 1 - max_k collision_rate(k)`
- `U_s = 1 - (max_k success_rate(k) - F_s)`（后期稳定性）
- `M_s = 100 × (0.35·A_s + 0.20·V_90 + 0.15·F_s + 0.20·Q_s + 0.10·U_s)`
- `MTS = 0.4·M_interp + 0.6·M_extrap`

---

## 2. 算法与训练超参数

### 2.1 FOMAML-PPO 训练流程（`code/formal/run_fomaml_ppo评估修复.py`）

1. 网络 `MLPActorCritic`：Actor/Critic 各为 50→256→256→ReLU 的 MLP；Actor 输出 9 维均值 μ 与全局可学习 `log_std`（初始 0），Critic 输出 1 维 V；tanh 压缩动作。
2. 每次元迭代 `meta_iter`（共 200 次）采样 `meta_batch_size=4` 个 train 任务：
   - Support：用当前元策略 `meta_policy` 采 `support_episodes=18` 条随机 rollout；
   - 克隆 `adapted_policy = clone_policy(meta_policy)`，`inner_adapt` 在 Support 上做 PPO 内循环（`update_epochs=3`，`inner_lr=1e-4`，clip 0.2，vf_coef 0.5，max_grad_norm 0.5，γ=0.99，λ=0.95），**Support 损失中含熵奖励 `+ support_entropy_coef · H`**；
   - Query：用适应后的策略在 `query_episodes=6` 条新 episode 上采数据；
   - Query 目标 `compute_query_objective` 只算 PPO loss 不更新（`query_entropy_coef=0`）；
   - `accumulate_first_order_grads`：对 adapted_policy 的 query 梯度 `.detach().clone()` 后按 `1/meta_batch_size` 累加到 `meta_policy.grad`（一阶 MAML，无二阶图）；
   - 外层 Adam（`outer_lr=2e-4`，记录于 `run_metadata.json` 的 `ppo_overrides`），全局梯度裁剪 0.5，`meta_optimizer.step()`。
3. 结果保存：每 20 次迭代存 `meta_policy_iter_{20..200}.pt`，结束存 `meta_policy_final.pt`；同时保存 `standard_fomaml_histories.npz`、10 张训练诊断 panel、1 张 `standard_fomaml_adaptation_traj.png`。**不保存任何 adapted_policy。**

### 2.2 正式实验通用超参数（18 个 run 的 `run_metadata.json` 完全一致，仅 λ 与 seed 不同）

| 超参数 | 值 |
|---|---|
| meta_iters | 200 |
| meta_batch_size | 4 |
| support_episodes / query_episodes | 18 / 6 |
| inner_lr / outer_lr | 1e-4 / 2e-4 |
| update_epochs（内循环）/ inner_adapt_steps | 3 / 1（`build_inner_ppo_cfg` 把外层默认 10 降为 3）；minibatch_size 256 |
| clip_range / vf_coef / max_grad_norm | 0.2 / 0.5 / 0.5 |
| gamma / lam（GAE） | 0.99 / 0.95（脚本默认） |
| entropy 作用位置 | Support 内循环第 1 步 PPO 更新，训练全程固定系数；Query 熵系数 0 |
| query_entropy_coef、测试期 entropy | 0 |
| 训练设备 | NVIDIA GeForce RTX 2080 Ti（记录于元数据） |
| run_id 命名 | `A_lam{λ}_ts{train_seed}`，λ 用 `0p001`/`0p002` 等 |

---

## 3. 正式实验（7 月，`测试与训练/experiment_runs`）

### 3.1 设计

- 方法组：`A_full_support_entropy`，`entropy_scope="all_9d"`（全 9 维动作熵），`label="full 9D support entropy"`。
- 系数 λ ∈ {0, 0.001, 0.002, 0.003, 0.004, 0.005} × 训练 seed ∈ {42, 43, 44} = 18 个训练 run。
- 每个 run 在 eval_seed {0,1,2} × split {test_interp, test_extrap} 下评估 = 108 个评估单元（18×3×2），共 648 个原始评估文件，全部在 `data/formal/evaluation/full/`。

### 3.2 各熵系数结果（`data/formal/summary/full/mts_by_entropy.csv`）

| 排名 | λ | MTS | M_interp | M_extrap | interp A_s / V90 / F_s / Q_s | extrap A_s / V90 / F_s / Q_s | 相对 λ=0 |
|---:|---:|---:|---:|---:|---|---|---:|
| 1 | **0.002** | **56.581 ± 8.374** | 61.968 ± 7.235 | 52.990 ± 9.429 | 0.456 / 0.282 / 0.967 / 0.811 | 0.380 / 0.163 / 0.778 / 0.756 | **+13.571** |
| 2 | 0.005 | 48.520 ± 13.193 | 55.320 ± 15.603 | 43.986 ± 11.456 | 0.369 / 0.254 / 0.867 / 0.789 | 0.283 / 0.063 / 0.667 / 0.733 | +5.510 |
| 3 | 0.004 | 43.661 ± 8.340 | 49.754 ± 13.115 | 39.598 ± 5.015 | 0.298 / 0.175 / 0.833 / 0.811 | 0.207 / 0.016 / 0.600 / 0.711 | +0.651 |
| 4 | 0 | 43.010 ± 11.674 | 47.778 ± 5.468 | 39.831 ± 6.616 | 0.237 / 0.111 / 0.700 / 0.744 | 0.175 / 0.016 / 0.567 / 0.744 | 0 |
| 5 | 0.003 | 41.552 ± 16.227 | 46.539 ± 20.145 | 38.227 ± 13.437 | 0.286 / 0.143 / 0.733 / 0.744 | 0.200 / 0.016 / 0.600 / 0.744 | −1.458 |
| 6 | 0.001 | 40.084 ± 15.482 | 45.366 ± 11.551 | 36.564 ± 18.550 | 0.265 / 0.111 / 0.700 / 0.767 | 0.175 / 0.032 / 0.533 / 0.800 | −2.926 |

（均值为 3 个训练 seed 的等权平均，± 为跨训练 seed 的样本标准差；每个训练 seed 内部先对 3 个 eval seed 取均值。）

### 3.3 重点：λ=0.002，训练 seed 42 / 43 / 44

逐训练 seed（`data/formal/summary/full/mts_per_train_seed.csv`）：

| train seed | MTS | M_interp | M_extrap | interp A_s / V90 / F_s / Q_s | extrap A_s / V90 / F_s / Q_s |
|---:|---:|---:|---:|---|---|
| 42 | 61.460 ± 5.805 | 68.051 ± 2.553 | 57.065 ± 9.416 | 0.547 / 0.429 / 1.000 / 0.767 | 0.435 / 0.143 / 0.867 / 0.800 |
| 43 | 46.912 ± 1.687 | 53.967 ± 2.046 | 42.208 ± 3.669 | 0.278 / 0.095 / 1.000 / 0.800 | 0.196 / 0.000 / 0.767 / 0.733 |
| 44 | 61.373 ± 5.136 | 63.887 ± 4.647 | 59.696 ± 5.553 | 0.542 / 0.321 / 0.900 / 0.867 | 0.508 / 0.345 / 0.700 / 0.733 |
| **3 seed 均值 ± std** | **56.581 ± 8.374** | 61.968 ± 7.235 | 52.990 ± 9.429 | 0.456 / 0.282 / 0.967 / 0.811 | 0.380 / 0.163 / 0.778 / 0.756 |

#### 3.3.1 适应步 16 / 20 / 28 的成功率（由原始 `fixed_eval_curve_test_*.csv` 计算，3 eval seed 平均）

| 训练 run | split | k=16 | k=20 | k=28 |
|---|---|---:|---:|---:|
| A_lam0p002_ts42 | interp | 0.867 | 1.000 | 1.000 |
| | extrap | 0.600 | 0.733 | 0.867 |
| A_lam0p002_ts43 | interp | 0.067 | 0.467 | 1.000 |
| | extrap | 0.033 | 0.433 | 0.667 |
| A_lam0p002_ts44 | interp | 0.833 | 0.867 | 0.900 |
| | extrap | 0.767 | 0.867 | 0.800 |
| **λ=0.002 三 seed 汇总** | interp | **0.589** | **0.778** | **0.967** |
| | extrap | **0.467** | **0.678** | **0.778** |
| λ=0 三 seed 汇总（对照） | interp | 0.144 | 0.533 | 0.700 |
| | extrap | 0.122 | 0.378 | 0.567 |

（也可看 k=24：λ=0.002 interp 0.933 / extrap 0.756；k=28 的数值与 `final_success_rate` 一致。）

#### 3.3.2 λ=0.002 对应文件（远端路径 + 仓库路径）

| 内容 | 远端路径（`luminous:/data/wfx/Arm/...`） | 仓库路径 |
|---|---|---|
| 训练脚本 | `测试与训练/run_fomaml_ppo评估修复.py` | `code/formal/run_fomaml_ppo评估修复.py` |
| 3 个最终权重 | `测试与训练/experiment_runs/training/A_lam0p002_ts{42,43,44}/meta_policy_final.pt` | `data/formal/weights/A_lam0p002_ts{42,43,44}/meta_policy_final.pt` |
| λ=0.002 全部中间权重 | `.../training/A_lam0p002_ts{42,43,44}/meta_policy_iter_{20,40,...,200}.pt`（每 run 10 个） | `data/formal/weights/A_lam0p002_ts{42,43,44}/meta_policy_iter_*.pt` |
| 训练历史 npz | `.../training/A_lam0p002_ts*/standard_fomaml_histories.npz` | `data/formal/training/A_lam0p002_ts*/standard_fomaml_histories.npz` |
| 训练元数据 | `.../training/A_lam0p002_ts*/run_metadata.json`、`.complete_train.json` | `data/formal/training/A_lam0p002_ts*/` |
| 训练轨迹静态图 | `.../training/A_lam0p002_ts*/standard_fomaml_adaptation_traj.png` | `data/formal/training/A_lam0p002_ts*/` |
| 原始评估（3 eval_seed × 2 split） | `.../evaluation/full/A_lam0p002_ts*/eval_seed_{0,1,2}/fixed_eval_{detailed,curve,summary}_test_{interp,extrap}.csv` + `.complete_*.json` | `data/formal/evaluation/full/A_lam0p002_ts*/...` |
| 评估 job 配置 | `.../experiment_runs/.jobs/eval__full__A_lam0p002_ts*__s*__test_*.json` | `data/formal/jobs/...` |
| 训练/评估日志（原始） | `.../experiment_runs/logs/train__A_lam0p002_ts42.log`、`eval__full__A_lam0p002_ts42__s0__test_{interp,extrap}.log` 等 126 个共 1.79 GB | 仅代表性 4 个：`data/formal/logs_sample/*.log.gz`；全部清单 `manifest/logs_manifest.csv` |

---

## 4. 所有熵系数对应的产物清单（正式实验 18 run）

- 最终权重：每个 run 的 `meta_policy_final.pt`（约 2.0 MB/个）→ 仓库 `data/formal/weights/<run_id>/meta_policy_final.pt`；远端 `测试与训练/experiment_runs/training/<run_id>/`。
- 中间权重：每个 run 有 `meta_policy_iter_20...200.pt`（10 个，20 步间隔）；**仓库仅 λ=0.002 的 3 个 run 收录全部中间权重**，其余 15 个 run 的中间权重保留在远端原目录。
- 训练历史：18 个 `standard_fomaml_histories.npz`（含 `meta_loss/query_loss/support_entropy_coef/support_entropy_mean/valid_entropy...` 与训练期诊断成功率）→ 仓库 `data/formal/training/<run_id>/`。
- 原始评估：`data/formal/evaluation/full/<run_id>/eval_seed_{0,1,2}/fixed_eval_{detailed,curve,summary}_test_{interp,extrap}.csv`；主表 `data/formal/summary/full/{mts_by_entropy,mts_per_train_seed,mts_per_eval_seed,mts_summary,experiment_manifest}.csv` 与趋势图 `mts_entropy_trend.{png,pdf}`。
- 任务/权重哈希映射：`manifest/arm_full_manifest.csv`（远端 Arm 全量 2134 个文件的相对路径、字节数、mtime）。

---

## 5. 其他高成功率实验版本（早期 A / C 系列与 6 月前置实验）

### 5.1 版本—算法配置—权重路径对照

早期 A 系列使用 `run_fomaml_ppo{内小熵,内大熵,外循环熵,内外循环熵}.py`（全 9 维熵）；C 系列使用 `run_fomaml_ppo有效动作版本*.py`（仅有效动作维熵，mask 规则见 §1）；A5–A7 为 6/19 的三个单次 λ 试跑（200 迭代）。旧脚本默认同样为 `meta_batch_size=4, outer_lr=2e-4, support_episodes=18, query_episodes=6, inner_lr=1e-4`，内循环经 `build_inner_ppo_cfg` 降为 `update_epochs=3, inner_adapt_steps=1`；与 7 月正式实验的主要差别在评估器（legacy seed 流程 vs `rng_mode="per_task"` 评估修复版）且只训练 1 个 seed。

| 标签 | 熵配置 | 训练目录（`luminous:/data/wfx/Arm/experiments/...`） | 权重/历史/轨迹（仓库 `data/old_series/representative_runs/<标签>/`） |
|---|---|---|---|
| A0 | 无熵基线（全 9D，λ=0） | `2026-05-28_16-23-22_baseline_训练结果` | `A0_baseline_support0.0/` |
| A1 | Support 全 9D 熵 0.001 | `2026-05-28_16-25-03_内循环小熵_训练结果` | `A1_support0.001/` |
| A2 | Support 全 9D 熵 0.003 | `2026-05-28_23-36-50_内大熵训练结果` | `A2_support0.003/` |
| A3 | Query 全 9D 熵 0.001 | `2026-05-28_16-27-30_外循环熵_训练结果` | `A3_query0.001/` |
| A4 | Support 0.001 + Query 0.001 | `2026-05-28_16-28-23_内外循环熵_训练结果` | `A4_support0.001_query0.001/` |
| A5 | Support 全 9D 熵 0.004（200 迭代，6/19 试跑） | `2026-06-19_17-17-41` | `A5_lam0.004/` |
| A6 | Support 全 9D 熵 0.002（6/19 试跑，正式 λ=0.002 的前身） | `2026-06-19_17-18-30` | `A6_lam0.002/` |
| A7 | Support 全 9D 熵 0.005（6/19 试跑） | `2026-06-19_17-18-57` | `A7_lam0.005/` |
| C0 | 有效动作维 mask，无熵基线 | `2026-05-28_22-01-05_有效动作baseline训练结果` | `C0_mask_baseline/` |
| C1 | 有效动作维 Support 熵 0.001 | `2026-05-28_23-35-21_有效动作版本内小训练结果` | `C1_mask_support0.001/` |
| C2 | 有效动作维 Support 熵 0.001，线性衰减 0.001→0 | `2026-05-29_13-24-12_mask内小衰减训练结果` | `C2_mask_support0.001_decay/` |
| C3 | 有效动作维 Support 熵 0.003 | `2026-05-29_13-23-20_mask内大训练结果` | `C3_mask_support0.003/` |
| C4 | 有效动作维 Support 熵 0.003，线性衰减 0.003→0 | `2026-05-29_15-46-17_mask内大衰减训练结果` | `C4_mask_support0.003_decay/` |

> ⚠ **C2/C3 命名冲突（如实标注）**：旧单次测试目录 `experiments/2026-05-29_20-30-01` 的图里把 mask内大 标为 C2、mask内小衰减 标为 C3；而多 seed 评估脚本 `evaluate_checkpoints_fixed_seed_mask多seed版本.py`、各 `eval_seed_*/fixed_eval_summary_test_*.csv` 的 `checkpoint_path` 列以及 `mts_summary.csv` 一致采用上表标注（C2=内小衰减，C3=mask内大 0.003）。本报告以带 `checkpoint_path` 证据的映射为准；旧单目录原始文件按其历史名称原样保留在 `data/old_series/C2C3C4_single_eval_oldlabels/`。
>
> 各标签的原始训练目录中还保留全部 `meta_policy_iter_*.pt`、10 张诊断 panel（远端）。A6/A7 的本地副本历史文件曾误命名为 `standard_fomaml_histories0.004.npz`/`histories0.005.npz`，仓库中放的是从远端取回的标准命名 `standard_fomaml_histories.npz`。

### 5.2 早期 A/C 系列评分（`代码和训练结果/A和C系列的测试结果/mts_summary.csv`，单训练 seed + 3 个 eval seed）

| 排名 | 方法 | MTS | M_interp | M_extrap | interp A_s / V90 / F_s / Q_s | extrap A_s / V90 / F_s / Q_s |
|---:|---|---:|---:|---:|---|---|
| 1 | **A2** | **61.64 ± 3.18** | 70.09 ± 0.72 | 56.01 ± 5.77 | 0.549 / 0.476 / 0.933 / 0.900 | 0.437 / 0.286 / 0.733 / 0.767 |
| 2 | **C3** | **59.32 ± 3.63** | 67.54 ± 1.90 | 53.84 ± 4.84 | 0.502 / 0.381 / 1.000 / 0.867 | 0.366 / 0.143 / 0.900 / 0.733 |
| 3 | A3 | 58.70 ± 5.00 | 63.82 ± 3.00 | 55.29 ± 8.56 | 0.451 / 0.286 / 1.000 / 0.867 | 0.346 / 0.143 / 0.867 / 0.867 |
| 4 | A1 | 57.19 ± 5.77 | 63.55 ± 1.91 | 52.96 ± 8.65 | 0.448 / 0.286 / 0.967 / 0.900 | 0.332 / 0.083 / 0.867 / 0.833 |
| 5 | C1 | 56.00 ± 1.96 | 61.63 ± 4.00 | 52.25 ± 2.91 | 0.583 / 0.452 / 0.900 / 0.467 | 0.483 / 0.333 / 0.800 / 0.400 |
| 6 | C0 | 48.87 ± 3.04 | 55.47 ± 4.00 | 44.48 ± 5.06 | 0.330 / 0.179 / 1.000 / 0.767 | 0.233 / 0.000 / 0.733 / 0.767 |
| 7 | A0 | 48.71 ± 4.45 | 52.34 ± 3.21 | 46.29 ± 5.99 | 0.336 / 0.179 / 1.000 / 0.600 | 0.238 / 0.048 / 0.733 / 0.800 |
| 8 | C4 | 48.34 ± 4.59 | 53.90 ± 3.06 | 44.64 ± 7.17 | 0.325 / 0.143 / 1.000 / 0.733 | 0.229 / 0.048 / 0.733 / 0.733 |
| 9 | C2 | 47.60 ± 5.81 | 51.14 ± 3.20 | 45.24 ± 7.56 | 0.310 / 0.131 / 1.000 / 0.633 | 0.237 / 0.048 / 0.733 / 0.767 |

- A4 只有单次 eval（`data/old_series/A0A1A3A4_single_eval`），没有进入多 seed 汇总；其单次 interp AUC 0.4083、extrap AUC 0.3917、step90 20/22。
- A5/A6/A7（`data/old_series/eval_compiled_A_C/A5A6A7结果`，3 eval seed）：interp AUC 0.475±0.007 / 0.483±0.012 / 0.492±0.012，interp step90 14.0 / 17.3 / 16.7，interp final success 0.733 / 0.967 / 0.933，interp max collision 0.433 / 0.267 / 0.167（extrap 结果见原始 `multi_seed_method_summary_test_extrap.csv`）。A6（λ=0.002 前置单次 run）在旧评估器下已呈现与正式 λ=0.002 一致的最好 interp 终值。
- 解读提示：早期 A2（0.003，61.64）仅一个训练 seed；正式 3-seed 网格中 0.003 因为 seed 43/44 崩塌而均值仅 41.55，而 0.002 均值最高。两条线共同指向"小熵 0.002–0.003 区间可能有利、但高度依赖训练 seed"。
- 原始评估文件：`data/old_series/eval_compiled_A_C/`（含 A系列/C系列/A5A6A7结果 逐 seed CSV+图+汇总）、`data/old_series/multi_seed_eval_C_series/`、`data/old_series/{A0A1A3A4_single_eval,A2_single_eval,C0C1_single_eval,C2C3C4_single_eval_oldlabels}/`；远端对应 `测试与训练/A和C系列的测试结果/`、`data/multi_seed_eval_C_series/`、`data/multi_seed_eval_A567_series/`、`experiments/2026-05-28_23-31-24_A0A1A3A4测试结果/` 等。

### 5.3 早期其它实验目录（不完整/低成功率，仅登记）

`Arm/experiments` 与 `Arm/data` 下还有 5/26–5/29 的探索性目录（如 `2026-05-27_09-00-24_快速验证训练结果`、`2026-05-27_14-16-13_测试结果`、`2026-05-27_14-33-37_16轮测试结果`、`2026-05-27_22-35-50_100轮训练结果`、`2026-05-28_16-23-22_baseline_训练结果` 等）与 `data/multi_seed_eval_A567_series`、`data/multi_seed_eval_C_series`、`data/models`（空）。完整路径与大小见 `manifest/arm_full_manifest.csv` 与 `manifest/old_runs_index.csv`；这些目录多只有诊断图/历史 npz，没有独立测试汇总。`测试与训练/smoke_runs`（3.2 MB）为冒烟测试，未纳入仓库。

---

## 6. 重点核查：Adapt-16 / 20 / 28 的模型权重、轨迹、视频、日志

| 查找项 | 结果 | 说明/证据 |
|---|---|---|
| 适应后（Adapt-k）模型权重 | **缺失（不存在）** | 评估代码 `evaluate_checkpoints_multi_seed.py` 在内存里 `clone_policy(meta_policy_final.pt)` 后逐步 `inner_adapt` 得到一个临时 `adapted` 对象，只输出指标 CSV/JSON，不调用 `torch.save`；全 `Arm` 目录扫描 `*adapt*.pt/pth/zip`、`adapted*` 文件数为 0。训练期的 `meta_policy_iter_*.pt` 是**元训练迭代步**而非适应步（20,40,...,200），Adapt-16/20/28 没有对应权重文件。可用替代：从 `meta_policy_final.pt` 按 `evaluate_checkpoints_multi_seed.py` 流程对指定任务复现适应（本次按要求未重评）。 |
| 运动轨迹（逐 step 状态/动作记录） | **缺失** | 评估 `run_eval_episode(..., save_traj=False)` 明确关闭保存；全目录无 `traj*.csv/npz/json`。 |
| 轨迹图（静态诊断图） | **存在（仅训练期）** | 18 个正式 run 各有 `standard_fomaml_adaptation_traj.png`（训练诊断用单任务 0-step 与适应后对比示意，不是评估集轨迹），已全部纳入 `data/formal/training/<run_id>/`；另有根目录 `meta_adaptation_curve.png` → `data/formal/trajectories/`；13 个早期代表性 run 也各有同名 png → `data/old_series/representative_runs/<label>/`。 |
| 仿真视频 | **缺失** | 全 `Arm` 扫描 `.mp4/.avi/.mov/.mkv/.webm/.gif/.mpg` 等视频后缀文件数 = 0。渲染仅通过 pygame 实时窗口（训练脚本 `render=True`，旧版有 `run_fomaml_ppo_view.py`/评估脚本) 显示，未录制。 |
| 原始日志 | **存在** | `luminous:/data/wfx/Arm/测试与训练/experiment_runs/logs/` 共 126 个 `.log`（18 个 train + 108 个 eval，共 1.79 GB，单文件 9–30 MB）。仓库只收录 4 个代表性日志（gzip 后每个 1.2–2.1 MB）：`data/formal/logs_sample/`；全量清单 `manifest/logs_manifest.csv`（文件名/字节数/kind）。全部原始日志保留在远端原目录。 |

---

## 7. 仓库结构与使用

```
README.md                         本仓库说明
REPORT.md                         本报告
code/formal/                      正式实验脚本（训练、配置、调度、评估、MTS、作图、说明）
code/training_variants/           全部历史训练/评估脚本变体（A/C 系列、6/19 试跑、有效动作衰减版等）+ Agent_Change_Report
data/formal/summary/full/         正式实验 MTS 主表与趋势图（8 个文件）
data/formal/evaluation/full/      18 run × 3 eval_seed × 2 split 原始评估 CSV/JSON（648 个文件）
data/formal/training/             18 run 的元数据 + histories.npz + adaptation_traj.png
data/formal/weights/              18 run 的 meta_policy_final.pt + λ=0.002 三 seed 的全部中间 ckpt（共 48 个 .pt，约 92 MB）
data/formal/jobs/                 126 个训练/评估 job JSON（完整超参、seed、adaptation_steps）
data/formal/logs_sample/          4 个代表性训练/评估日志（.log.gz）
data/formal/trajectories/         meta_adaptation_curve.png
data/old_series/                  A/C 系列及 A5–A7 原始评估数据、代表性权重/历史/轨迹
manifest/arm_full_manifest.csv    luminous:/data/wfx/Arm 全量文件清单（2134 条：path,size,mtime）
manifest/logs_manifest.csv        126 个原始日志清单
manifest/old_runs_index.csv       19 个旧训练目录的熵系数范围/迭代数/权重与历史路径
```

远端未纳入 GitHub 的部分：126 个完整原始日志（1.79 GB）、15 个非 λ=0.002 run 的中间 `meta_policy_iter_*.pt`（约 300 MB）、每个训练目录的 10 张诊断 panel png、`smoke_runs`、旧 `历史版本/` 与 `agent_harness_pack/` 全部文件、`experiments/` 中低价值探索目录的中间 checkpoint。已在远端 `/data/wfx/fomaml_github_bundle_20261218.tar.gz`（110,797,306 bytes，sha256 `2b252956d5a0bcf718d7a1c73d82603630025bc0630b11f6f89f9b1049342b67`）准备了一份手工回传包，内容与 GitHub 仓库一致并额外含 `manifest/` 三份清单，可手动下载。

## 8. 数据完整性、缺口与风险提示

1. **所有正式实验 18 run 均完整**：final 权重、history、metadata、3 eval_seed × 2 split 的 detailed/curve/summary 全部存在，job 完成标记 `.complete_*.json` 齐全。
2. **Adapt-k 权重 / 轨迹 / 视频缺失**为代码设计所致（从未保存），不是文件丢失；如需只能重跑适应（本次未做）。
3. 早期 A/C 结果来自**单个训练 seed**、旧评估器（legacy seed 流程），与 7 月正式 3-seed 网格不能直接做显著性比较；A/C 图表来自本地副本（与远端 `测试与训练/A和C系列的测试结果` 同源），A5–A7 已确认是 6/19 三个 λ 试跑权重。
4. C2/C3 在旧单次测试目录与多 seed 脚本间命名颠倒，见 §5.1 说明；引用时以 `checkpoint_path` 为准。
5. 日志标准输出量很大（1.79 GB），未全量上传；需要特定 run/seed 的日志可按 `manifest/logs_manifest.csv` 的命名回查远端 `测试与训练/experiment_runs/logs/<log_name>`。
6. 本报告所有指标均直接来自原始 CSV/npz/JSON 的整理与简单汇总（成功率对 eval seed 求均值），未改动数值，也未运行任何训练/评估代码。