# 高熵元学习 FOMAML-PPO（三机械臂）— 源码、原始评估数据、代表性权重与报告

本仓库整理自 `luminous:/data/wfx/Arm` 的既有实验数据（只读整理，未重训、未重评、未修改原文件），供后续分析（如 GPT）直接读取。

- **完整整理报告： [`REPORT.md`](REPORT.md)**（任务设置、算法差异、超参数、全部结果表、适应步 16/20/28 成功率、文件路径、缺失项）。
- 正式实验主表：`data/formal/summary/full/mts_by_entropy.csv`、`mts_per_train_seed.csv`、`mts_per_eval_seed.csv`、`mts_summary.csv`。
- 观测最优：**λ = 0.002，Support 内循环全 9 维动作熵**，MTS = 56.581 ± 8.374（λ=0 基线 43.010 ± 11.674）；3 个训练 seed 分别为 61.460 / 46.912 / 61.373，仅 2/3 提升，未达统计显著。
- 早期单训练 seed A/C 系列中：A2（全 9 维 Support 熵 0.003）MTS 61.64 最高，C3（有效动作维 Support 熵 0.003）59.32 次之。

## 仓库目录

| 路径 | 内容 |
|---|---|
| `REPORT.md` | 完整中文整理报告（先看这个） |
| `code/formal/` | 正式实验脚本：`run_fomaml_ppo评估修复.py`（FOMAML-PPO 训练）、`experiment_config*.json/_py`、`experiment_runner.py`、评估 `evaluate_checkpoints_multi_seed.py`、评分 `calculate_mts.py`、`result_aggregator.py`、环境封装 `sb3_triple_arm_env.py` / `textbeta_sb3.py`、`实验运行说明.md` |
| `code/training_variants/` | 全部历史训练/评估脚本变体（A 系列全 9 维熵、C 系列有效动作 mask 熵、衰减版、6/19 试跑、Agent 改动报告） |
| `data/formal/summary/full/` | 正式实验 MTS 主表与趋势图 |
| `data/formal/evaluation/full/<run_id>/eval_seed_{0,1,2}/` | 18 run × 3 eval seed × 2 split 的原始 `fixed_eval_{detailed,curve,summary}_test_*.csv`（648 个文件） |
| `data/formal/training/<run_id>/` | 18 run 的 `run_metadata.json`、`.complete_train.json`、`standard_fomaml_histories.npz`、`standard_fomaml_adaptation_traj.png` |
| `data/formal/weights/<run_id>/` | 18 run 的 `meta_policy_final.pt`；λ=0.002 的 ts42/43/44 额外含 `meta_policy_iter_20..200.pt`（共 48 个 .pt，约 92 MB） |
| `data/formal/jobs/` | 126 个 train/eval job JSON（完整 PPO 覆盖参数、task/eval seed、adaptation_steps、测试期熵=0） |
| `data/formal/logs_sample/` | 4 个代表性日志 `*.log.gz`（train λ=0.002 ts42、train λ=0 ts42、eval λ=0.002 ts42 s0 interp/extrap） |
| `data/formal/trajectories/` | `meta_adaptation_curve.png` |
| `data/old_series/` | 早期 A0–A7 / C0–C4 原始评估数据（`eval_compiled_A_C/`、`multi_seed_eval_C_series/`、单 seed 评估目录）与 13 个代表性旧 run 的权重/历史/轨迹（`representative_runs/<标签>/`） |
| `manifest/arm_full_manifest.csv` | `luminous:/data/wfx/Arm` 全量文件清单（2134 条：rel_path,size_bytes,mtime） |
| `manifest/logs_manifest.csv` | 126 个原始日志清单（1.79 GB，未全部上传） |
| `manifest/old_runs_index.csv` | 19 个旧训练目录的熵系数范围、迭代数、历史/权重路径 |

## 重要说明（缺失 / 备注）

- **Adapt-16 / 20 / 28 的适应后权重不存在**：评估代码在内存中 clone 后逐步 `inner_adapt`，只用 `save_traj=False` 记录指标，从不 `torch.save` 适应后策略；整目录扫描 `*adapt*.pt` 为 0。
- **逐 step 运动轨迹、仿真视频不存在**：无任何 `.mp4/.avi/.mov/.gif` 等文件；评估 `save_traj=False`。仅存在训练期诊断静态图 `standard_fomaml_adaptation_traj.png`（18 个正式 run + 13 个旧代表性 run）。
- **原始日志**：全量 126 个 1.79 GB 保留在远端 `测试与训练/experiment_runs/logs/`，仓库仅含 4 个代表性 `.log.gz` 与全量清单。
- **C2/C3 旧标签冲突**：多 seed 脚本及 `checkpoint_path` 证据为 C2=有效动作熵 0.001 衰减、C3=有效动作熵 0.003；旧单 seed 目录 `experiments/2026-05-29_20-30-01` 图里标签相反，该目录原样保存在 `data/old_series/C2C3C4_single_eval_oldlabels/`。详见 `REPORT.md` §5.1。
- 早期 A/C 系列为单训练 seed + 旧评估器，数值不能与 7 月正式 3-seed 网格直接做显著性比较。
- 远端手工回传包：`luminous:/data/wfx/fomaml_github_bundle_20261218.tar.gz`（106 MB，sha256 `2b252956d5a0bcf718d7a1c73d82603630025bc0630b11f6f89f9b1049342b67`），内容与本仓库一致并含三份 manifest。