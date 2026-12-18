import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"   # 只让程序看见第二张物理卡
# 非交互式后端，避免 Tk/Tcl 崩溃
os.environ["MPLBACKEND"] = "Agg"

import matplotlib
matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
plt.ioff()
from typing import Dict, Any, Optional
from textbeta_sb3 import FIGURE_DIR,config,plot_diagnostic_curves
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback,BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from sb3_triple_arm_env import SB3TripleArmEnv


def build_experiment_config(exp_mode: str = "single_current_fixed"):
    """
    exp_mode 可选：
    - single_current_fixed      : 单任务 + current + 静态固定障碍
    - single_current_randstatic : 单任务 + current + 小范围随机静止障碍
    - multi_current_no_obs      : 多任务 + current + 无障碍（当前要跑这个）
    - multi_current_dynamic_circle_collect_handoff :圆障碍物+真实点采样
    - retreat_only_from_real_handoff :真实分布测试
    - multi_current_dynamic_circle_mixed_retreat :圆障碍物最小分布状态2修正ep测试
    """
    exp_mode = str(exp_mode).lower()
    common = {
        "skip_prepare": True,
        "reward_mode": "current",
        "gate_mode": "off",
        "render": False,
        "render_every": 5,
    }
    handoff_dataset_path = os.path.join(FIGURE_DIR, "handoff_points", "real_handoff_points.npy")
    if exp_mode == "single_current_fixed":
        task_config = {
            "seq": [0],
            "difficulty": 2,
            "skip_prepare": True,
            "reward_mode": "current",
            "gate_mode": "off",
            "render": False,
            "render_every": 5,
        }
        forced_obs_pos = [0.6, 0.1, 0.0]
        random_static_obstacle = False
        obs_x_range = (0.45, 0.75)
        obs_y_range = (-0.25, 0.25)
        run_name = "single_current_fixed"

    elif exp_mode == "single_current_randstatic":
        task_config = {
            "seq": [0],
            "difficulty": 2,
            "skip_prepare": True,
            "reward_mode": "current",
            "gate_mode": "off",
            "render": False,
            "render_every": 5,
        }
        forced_obs_pos = None
        random_static_obstacle = True
        obs_x_range = (0.45, 0.75)
        obs_y_range = (-0.25, 0.25)
        run_name = "single_current_randstatic"

    elif exp_mode == "multi_current_no_obs":
        task_config = {
            "seq": [0, 1, 2],
            "difficulty": 1,          # 无障碍
            "skip_prepare": True,
            "reward_mode": "current",
            "gate_mode": "off",
            "strict_waiting": True,
            "render": False,
            "render_every": 5,
        }
        forced_obs_pos = None
        random_static_obstacle = False
        obs_x_range = (0.45, 0.75)
        obs_y_range = (-0.25, 0.25)
        run_name = "multi_current_no_obs"

    elif exp_mode == "multi_current_dynamic_axis_y":
        task_config = {
            **common,
            "seq": [0, 1, 2],
            "difficulty": 2,
            "strict_waiting": True,
            "obstacle_motion": "axis_y",
            "obstacle_axis": "y",
            "obstacle_speed": 0.01,
            "obstacle_amplitude": 0.18,
            "obstacle_center": [0.6, 0.1, 0.0],
        }
        forced_obs_pos = None
        random_static_obstacle = False
        obs_x_range = (0.45, 0.75)
        obs_y_range = (-0.25, 0.25)
        run_name = "multi_current_dynamic_axis_y"

    elif exp_mode == "multi_current_dynamic_axis_y_hard":
        task_config = {
            **common,
            "seq": [0, 1, 2],
            "difficulty": 2,
            "strict_waiting": True,
            "obstacle_motion": "axis_y",
            "obstacle_axis": "y",
            "obstacle_speed": 0.02,         # 高一点速度
            "obstacle_amplitude": 0.30,     # 大一点往返范围
            "obstacle_center": [0.6, 0.1, 0.0],
        }
        forced_obs_pos = None
        random_static_obstacle = False
        obs_x_range = (0.45, 0.75)
        obs_y_range = (-0.25, 0.25)
        run_name = "multi_current_dynamic_axis_y_hard"

    elif exp_mode == "multi_current_dynamic_axis_y_harder":
        task_config = {
            **common,
            "seq": [0, 1, 2],
            "difficulty": 2,
            "strict_waiting": True,
            "obstacle_motion": "axis_y",
            "obstacle_axis": "y",
            "obstacle_speed": 0.03,
            "obstacle_amplitude": 0.35,
            "obstacle_center": [0.6, 0.1, 0.0],
        }
        forced_obs_pos = None
        random_static_obstacle = False
        obs_x_range = (0.45, 0.75)
        obs_y_range = (-0.25, 0.25)
        run_name = "multi_current_dynamic_axis_y_harder"

    elif exp_mode == "multi_current_dynamic_circle":
        task_config = {
            **common,
            "seq": [0, 1, 2],
            "difficulty": 2,
            "strict_waiting": True,
            "obstacle_motion": "circle",
            "obstacle_center": [0.6, 0.1, 0.0],
            "obstacle_radius": 0.16,
            "obstacle_omega": 0.08,
        }
        forced_obs_pos = None
        random_static_obstacle = False
        obs_x_range = (0.45, 0.75)
        obs_y_range = (-0.25, 0.25)
        run_name = "multi_current_dynamic_circle"

    elif exp_mode == "retreat_only_fixed":
        task_config = {
            **common,
            "seq": [0],
            "difficulty": 2,
            "strict_waiting": True,
            "retreat_only": True,
            "retreat_arm": 0,
            "retreat_init_pos": [0.45, 0.45, 0.0],   # 从目标区附近开始回起点
        }
        forced_obs_pos = [0.6, 0.1, 0.0]
        random_static_obstacle = False
        obs_x_range = (0.45, 0.75)
        obs_y_range = (-0.25, 0.25)
        run_name = "retreat_only_fixed"

    elif exp_mode == "retreat_only_dynamic_axis_y":
        task_config = {
            **common,
            "seq": [0],
            "difficulty": 2,
            "strict_waiting": True,
            "retreat_only": True,
            "retreat_arm": 0,
            "retreat_init_pos": [0.0, 0.0, 0.0],
            "obstacle_motion": "axis_y",
            "obstacle_axis": "y",
            "obstacle_speed": 0.01,
            "obstacle_amplitude": 0.18,
            "obstacle_center": [0.6, 0.1, 0.0],
        }
        forced_obs_pos = None
        random_static_obstacle = False
        obs_x_range = (0.45, 0.75)
        obs_y_range = (-0.25, 0.25)
        run_name = "retreat_only_dynamic_axis_y"

    elif exp_mode == "multi_current_dynamic_circle_collect_handoff":
        task_config = {
            **common,
            "seq": [0, 1, 2],
            "difficulty": 2,
            "strict_waiting": True,

            "obstacle_motion": "circle",
            "obstacle_center": [0.6, 0.1, 0.0],
            "obstacle_radius": 0.16,
            "obstacle_omega": 0.08,

            "collect_handoff_points": True,
            "use_handoff_dataset": False,
            "handoff_dataset_path": handoff_dataset_path,
        }
        forced_obs_pos = None
        random_static_obstacle = False
        obs_x_range = (0.45, 0.75)
        obs_y_range = (-0.25, 0.25)
        run_name = "multi_current_dynamic_circle_collect_handoff"

    elif exp_mode == "retreat_only_from_real_handoff":
        task_config = {
            **common,
            "seq": [0],
            "difficulty": 2,
            "strict_waiting": True,

            "retreat_only": True,
            "retreat_arm": 0,
            "retreat_init_pos": [0.45, 0.45, 0.0],  # 兜底，只有没采到 handoff 点时才用

            "collect_handoff_points": False,
            "use_handoff_dataset": True,
            "handoff_dataset_path": handoff_dataset_path,

            # 你可以先配静态或动态，先给一个静态障碍版本
            # 如果你想测动态，可以再换成 axis_y / circle
        }
        forced_obs_pos = [0.6, 0.1, 0.0]
        random_static_obstacle = False
        obs_x_range = (0.45, 0.75)
        obs_y_range = (-0.25, 0.25)
        run_name = "retreat_only_from_real_handoff"

    elif exp_mode == "multi_current_dynamic_circle_mixed_retreat":
        task_config = {
            **common,
            "seq": [0, 1, 2],
            "difficulty": 2,
            "strict_waiting": True,

            "obstacle_motion": "circle",
            "obstacle_center": [0.6, 0.1, 0.0],
            "obstacle_radius": 0.15,
            "obstacle_omega": 0.08,

            # 最小可用版 mixed training
            "collect_handoff_points": True,
            "mix_retreat_bootstrap": True,
            "retreat_bootstrap_prob": 0.4,
            "min_handoff_samples": 50,
            "max_handoff_buffer": 1000,
        }
        forced_obs_pos = None
        random_static_obstacle = False
        obs_x_range = (0.45, 0.75)
        obs_y_range = (-0.25, 0.25)
        run_name = "multi_current_dynamic_circle_mixed_retreat"

    else:
        raise ValueError(f"Unknown exp_mode: {exp_mode}")

    return {
        "task_config": task_config,
        "forced_obs_pos": forced_obs_pos,
        "random_static_obstacle": random_static_obstacle,
        "obs_x_range": obs_x_range,
        "obs_y_range": obs_y_range,
        "run_name": run_name,
    }

def make_sb3_env(
    task_config,
    forced_obs_pos=None,
    random_static_obstacle=False,
    obs_x_range=(0.45, 0.75),
    obs_y_range=(-0.25, 0.25),
):
    def _thunk():
        env = SB3TripleArmEnv(task_config=task_config,
        forced_obs_pos=forced_obs_pos,
        random_static_obstacle=random_static_obstacle,
        obs_x_range=obs_x_range,
        obs_y_range=obs_y_range,
        )
        env = Monitor(env)  # 让 SB3 记录 episode reward / length
        return env
    return _thunk

def build_eval_task_config(task_config, use_mixed_bootstrap: bool = False):
    """
    构造评估时使用的 task_config。

    默认标准评估：
    - 关闭 mixed bootstrap
    - 关闭 handoff 收集
    这样评估的是“完整任务真实能力”，不会被 bootstrap episode 污染。

    如果 use_mixed_bootstrap=True：
    - 保留 mixed bootstrap
    - 但注意：必须额外把训练中的 handoff_buffer 拷给评估环境，
      否则 eval 环境里的 buffer 是空的，mixed 实际不会生效。
    """
    eval_task_config = dict(task_config)
    eval_task_config["collect_handoff_points"] = False
    eval_task_config["mix_retreat_bootstrap"] = bool(use_mixed_bootstrap)
    return eval_task_config

def plot_outcome_rate_curves(
    success_rate_history,
    collision_rate_history,
    approach_collision_rate_history,
    retreat_collision_rate_history,
    save_dir,
    prefix="sb3_outcomes",
):
    import os
    import numpy as np
    import matplotlib.pyplot as plt

    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(9, 5), dpi=220)

    if success_rate_history is not None:
        y = np.asarray(success_rate_history, dtype=np.float32)
        plt.plot(np.arange(len(y)), y, label="success_rate")

    if collision_rate_history is not None:
        y = np.asarray(collision_rate_history, dtype=np.float32)
        plt.plot(np.arange(len(y)), y, label="collision_rate")

    if approach_collision_rate_history is not None:
        y = np.asarray(approach_collision_rate_history, dtype=np.float32)
        plt.plot(np.arange(len(y)), y, label="approach_collision_rate")

    if retreat_collision_rate_history is not None:
        y = np.asarray(retreat_collision_rate_history, dtype=np.float32)
        plt.plot(np.arange(len(y)), y, label="retreat_collision_rate")

    plt.xlabel("Eval Index")
    plt.ylabel("Rate")
    plt.ylim(0.0, 1.05)
    plt.title("Outcome Rates During Training")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_rates.png"), dpi=220)
    plt.close()

def plot_training_metric_panels(
    save_dir,
    prefix,
    reward_history=None,

    success_rate_history=None,
    collision_rate_history=None,
    truncation_rate_history=None,

    approach_collision_rate_history=None,
    retreat_collision_rate_history=None,
    retreat_complete_rate_history=None,

    target_complete_rate_history=None,
    avg_retreat_steps_history=None,
):
    """
    将训练过程中的关键指标拆成多张图保存。
    约束：每张图最多 3 条曲线，避免太杂。

    图1：success / collision / truncation
        - success_rate: 完整任务完成率
        - collision_rate: 碰撞率
        - truncation_rate: 超时截断率

    图2：approach_collision / retreat_collision / retreat_complete
        - approach_collision_rate: 去目标阶段碰撞率
        - retreat_collision_rate: 回撤阶段碰撞率
        - retreat_complete_rate: 回撤成功率

    图3：target_complete / avg_retreat_steps
        - target_complete_rate: 进入并完成目标接触的比例
        - avg_retreat_steps: 回撤段平均耗时（步数）

    图4：reward curve
        - reward_history: 训练/评估平均回报
    """
    

    os.makedirs(save_dir, exist_ok=True)

    # ---------- 图1：总体结果 ----------
    fig1 = plt.figure(figsize=(8, 5), dpi=220)
    x = np.arange(len(success_rate_history)) if success_rate_history is not None else None

    if success_rate_history is not None:
        plt.plot(x, np.asarray(success_rate_history, dtype=np.float32), label="success_rate")
    if collision_rate_history is not None:
        plt.plot(np.arange(len(collision_rate_history)),
                 np.asarray(collision_rate_history, dtype=np.float32),
                 label="collision_rate")
    if truncation_rate_history is not None:
        plt.plot(np.arange(len(truncation_rate_history)),
                 np.asarray(truncation_rate_history, dtype=np.float32),
                 label="truncation_rate")

    plt.xlabel("Eval Index")
    plt.ylabel("Rate")
    plt.ylim(0.0, 1.05)
    plt.title("Training Metrics I: Success / Collision / Truncation")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig1.savefig(os.path.join(save_dir, f"{prefix}_panel1_main_rates.png"), dpi=220)
    plt.close(fig1)

    # ---------- 图2：碰撞细分 + 回撤完成 ----------
    fig2 = plt.figure(figsize=(8, 5), dpi=220)
    if approach_collision_rate_history is not None:
        plt.plot(np.arange(len(approach_collision_rate_history)),
                 np.asarray(approach_collision_rate_history, dtype=np.float32),
                 label="approach_collision_rate")
    if retreat_collision_rate_history is not None:
        plt.plot(np.arange(len(retreat_collision_rate_history)),
                 np.asarray(retreat_collision_rate_history, dtype=np.float32),
                 label="retreat_collision_rate")
    if retreat_complete_rate_history is not None:
        plt.plot(np.arange(len(retreat_complete_rate_history)),
                 np.asarray(retreat_complete_rate_history, dtype=np.float32),
                 label="retreat_complete_rate")

    plt.xlabel("Eval Index")
    plt.ylabel("Rate")
    plt.ylim(0.0, 1.05)
    plt.title("Training Metrics II: Collision Breakdown / Retreat Complete")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig2.savefig(os.path.join(save_dir, f"{prefix}_panel2_retreat_breakdown.png"), dpi=220)
    plt.close(fig2)

    # ---------- 图3：阶段完成率 + 回撤耗时 ----------
    fig3 = plt.figure(figsize=(8, 5), dpi=220)
    if target_complete_rate_history is not None:
        plt.plot(np.arange(len(target_complete_rate_history)),
                 np.asarray(target_complete_rate_history, dtype=np.float32),
                 label="target_complete_rate")
    if avg_retreat_steps_history is not None:
        plt.plot(np.arange(len(avg_retreat_steps_history)),
                 np.asarray(avg_retreat_steps_history, dtype=np.float32),
                 label="avg_retreat_steps")

    plt.xlabel("Eval Index")
    plt.title("Training Metrics III: Stage Completion / Retreat Steps")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig3.savefig(os.path.join(save_dir, f"{prefix}_panel3_stage_progress.png"), dpi=220)
    plt.close(fig3)

    # ---------- 图4：reward ----------
    fig4 = plt.figure(figsize=(8, 5), dpi=220)
    if reward_history is not None:
        plt.plot(np.arange(len(reward_history)),
                 np.asarray(reward_history, dtype=np.float32),
                 label="reward_history")
    plt.xlabel("Eval Index")
    plt.ylabel("Reward")
    plt.title("Training Metrics IV: Reward Curve")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig4.savefig(os.path.join(save_dir, f"{prefix}_panel4_reward.png"), dpi=220)
    plt.close(fig4)

def save_eval_metric_panels(result_dict, save_dir, prefix):
    """
    保存测试阶段的指标柱状图。
    每张图不超过 3 个指标，便于对比不同方法。
    """
    import os
    import matplotlib.pyplot as plt

    os.makedirs(save_dir, exist_ok=True)

    # ---------- 图1 ----------
    keys1 = ["success_rate", "collision_rate", "truncation_rate"]
    vals1 = [float(result_dict.get(k, 0.0)) for k in keys1]

    fig1 = plt.figure(figsize=(7, 4.5), dpi=220)
    plt.bar(keys1, vals1)
    plt.ylim(0.0, 1.05)
    plt.ylabel("Rate")
    plt.title("Eval Metrics I: Success / Collision / Truncation")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig1.savefig(os.path.join(save_dir, f"{prefix}_eval_panel1_main_rates.png"), dpi=220)
    plt.close(fig1)

    # ---------- 图2 ----------
    keys2 = ["approach_collision_rate", "retreat_collision_rate", "retreat_complete_rate"]
    vals2 = [float(result_dict.get(k, 0.0)) for k in keys2]

    fig2 = plt.figure(figsize=(7, 4.5), dpi=220)
    plt.bar(keys2, vals2)
    plt.ylim(0.0, 1.05)
    plt.ylabel("Rate")
    plt.title("Eval Metrics II: Retreat Breakdown")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig2.savefig(os.path.join(save_dir, f"{prefix}_eval_panel2_retreat_breakdown.png"), dpi=220)
    plt.close(fig2)

    # ---------- 图3 ----------
    keys3 = ["target_complete_rate", "avg_retreat_steps"]
    vals3 = [float(result_dict.get(k, 0.0)) for k in keys3]

    fig3 = plt.figure(figsize=(7, 4.5), dpi=220)
    plt.bar(keys3, vals3)
    plt.ylabel("Value")
    plt.title("Eval Metrics III: Stage Completion / Retreat Steps")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig3.savefig(os.path.join(save_dir, f"{prefix}_eval_panel3_stage_progress.png"), dpi=220)
    plt.close(fig3)

def run_sb3_ppo_experiment(exp_mode: str = "single_current_fixed"):

    print("\n" + "=" * 60)
    print("SB3 PPO 单任务诊断训练| mode={exp_mode}")
    print("=" * 60 + "\n")

    

    exp_cfg = build_experiment_config(exp_mode)

    task_config = exp_cfg["task_config"]
    forced_obs_pos = exp_cfg["forced_obs_pos"]
    random_static_obstacle = exp_cfg["random_static_obstacle"]
    obs_x_range = exp_cfg["obs_x_range"]
    obs_y_range = exp_cfg["obs_y_range"]
    run_name = exp_cfg["run_name"]

    save_dir = os.path.join(FIGURE_DIR, f"sb3_ppo_{run_name}")
    os.makedirs(save_dir, exist_ok=True)

    # 训练环境：先用 1 个环境把链路跑通
    train_env = DummyVecEnv([
        make_sb3_env(task_config=task_config,
            forced_obs_pos=forced_obs_pos,
            random_static_obstacle=random_static_obstacle,
            obs_x_range=obs_x_range,
            obs_y_range=obs_y_range,
            )
    ])


    # 评估环境：默认关闭 mixed bootstrap，评估“完整任务真实能力”
    eval_task_config = build_eval_task_config(task_config, use_mixed_bootstrap=False)
    # 评估环境：独立一个，供 EvalCallback 用
    eval_env = DummyVecEnv([
        make_sb3_env(task_config=eval_task_config,
            forced_obs_pos=forced_obs_pos,
            random_static_obstacle=random_static_obstacle,
            obs_x_range=obs_x_range,
            obs_y_range=obs_y_range,
            )
    ])

    checkpoint_dir = os.path.join(save_dir, "checkpoints")
    best_model_dir = os.path.join(save_dir, "best_model")
    eval_log_dir = os.path.join(save_dir, "eval_logs")
    tb_dir = os.path.join(save_dir, "tb")

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)
    os.makedirs(eval_log_dir, exist_ok=True)
    os.makedirs(tb_dir, exist_ok=True)

    # 先用一个比较稳的起点，不追求最优，只追求“先训通”
    policy_kwargs = dict(
        net_arch=dict(pi=[256, 256], vf=[256, 256])
    )
    if "multi" in exp_mode:
        total_timesteps = 300_000
    else:
        total_timesteps = 300_000

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=1e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=tb_dir,
        device="cuda",
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=10_000,
        save_path=checkpoint_dir,
        name_prefix="sb3_ppo_triple_arm",
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=best_model_dir,
        log_path=eval_log_dir,
        eval_freq=10_000,
        deterministic=True,
        render=False,
        n_eval_episodes=20,
    )

    diagnostic_callback = DiagnosticPlotCallback(
        task_config=task_config,
        forced_obs_pos=forced_obs_pos,
        random_static_obstacle=random_static_obstacle,
        obs_x_range=obs_x_range,
        obs_y_range=obs_y_range,
        eval_freq=10_000,
        n_eval_episodes=20,
        deterministic=True,
        verbose=1,
        save_dir=save_dir,
        exp_mode=exp_mode,
    )

    callbacks = CallbackList([checkpoint_callback, eval_callback, diagnostic_callback])

    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=True,
    )

    # ===== 训练结束后再统一保存 history 和画图 =====
    save_training_metric_histories(
        save_dir=save_dir,
        prefix=run_name,
        diagnostic_callback=diagnostic_callback,
    )

    plot_training_metric_panels(
        save_dir=save_dir,
        prefix=f"sb3_metrics_{task_config['reward_mode']}",

        reward_history=diagnostic_callback.reward_history,

        success_rate_history=diagnostic_callback.success_rate_history,
        collision_rate_history=diagnostic_callback.collision_rate_history,
        truncation_rate_history=diagnostic_callback.truncation_rate_history,

        approach_collision_rate_history=diagnostic_callback.approach_collision_rate_history,
        retreat_collision_rate_history=diagnostic_callback.retreat_collision_rate_history,
        retreat_complete_rate_history=diagnostic_callback.retreat_complete_rate_history,

        target_complete_rate_history=diagnostic_callback.target_complete_rate_history,
        avg_retreat_steps_history=diagnostic_callback.avg_retreat_steps_history,
    )

    print("len reward_history =", len(diagnostic_callback.reward_history))
    print("len success_rate_history =", len(diagnostic_callback.success_rate_history))
    print("len collision_rate_history =", len(diagnostic_callback.collision_rate_history))
    print("len truncation_rate_history =", len(diagnostic_callback.truncation_rate_history))
    print("len approach_collision_rate_history =", len(diagnostic_callback.approach_collision_rate_history))
    print("len retreat_collision_rate_history =", len(diagnostic_callback.retreat_collision_rate_history))
    print("len target_complete_rate_history =", len(diagnostic_callback.target_complete_rate_history))
    print("len retreat_complete_rate_history =", len(diagnostic_callback.retreat_complete_rate_history))
    print("len avg_retreat_steps_history =", len(diagnostic_callback.avg_retreat_steps_history))

    if len(diagnostic_callback.success_rate_history) > 0:
        print("success_rate_history[:5] =", diagnostic_callback.success_rate_history[:5])
    if len(diagnostic_callback.collision_rate_history) > 0:
        print("collision_rate_history[:5] =", diagnostic_callback.collision_rate_history[:5])
    if len(diagnostic_callback.truncation_rate_history) > 0:
        print("truncation_rate_history[:5] =", diagnostic_callback.truncation_rate_history[:5])
    if len(diagnostic_callback.target_complete_rate_history) > 0:
        print("target_complete_rate_history[:5] =", diagnostic_callback.target_complete_rate_history[:5])
    if len(diagnostic_callback.retreat_complete_rate_history) > 0:
        print("retreat_complete_rate_history[:5] =", diagnostic_callback.retreat_complete_rate_history[:5])
    if len(diagnostic_callback.avg_retreat_steps_history) > 0:
        print("avg_retreat_steps_history[:5] =", diagnostic_callback.avg_retreat_steps_history[:5])

    final_model_path = os.path.join(save_dir, "final_model")
    model.save(final_model_path)



    return model, save_dir, task_config, forced_obs_pos

def evaluate_sb3_model_detailed(
    model,
    task_config,
    forced_obs_pos=None,
    random_static_obstacle=False,
    obs_x_range=(0.45, 0.75),
    obs_y_range=(-0.25, 0.25),
    n_eval_episodes: int = 20,
    deterministic: bool = True,
    use_mixed_bootstrap=False,
    handoff_buffer=None,
):
    # 评估环境：默认关闭 mixed bootstrap，评估“完整任务真实能力”
    eval_task_config = build_eval_task_config(task_config, use_mixed_bootstrap=False)
    env = SB3TripleArmEnv(task_config=eval_task_config,
            forced_obs_pos=forced_obs_pos,
            random_static_obstacle=random_static_obstacle,
            obs_x_range=obs_x_range,
            obs_y_range=obs_y_range,
            )

    # 如果要评估 mixed bootstrap，必须把训练时积累的 handoff_buffer 拷给评估环境
    if use_mixed_bootstrap and handoff_buffer is not None:
        import copy
        env.base_env.handoff_buffer = copy.deepcopy(handoff_buffer)

    rewards = []
    best_dists = []
    final_dist_all = []
    final_dist_non_collision = []
    collision_count = 0
    enter_target_count = 0
    success_count = 0
    max_ring_indices = []
    approach_collision_count = 0
    retreat_collision_count = 0

    # ===== 新增 =====
    truncation_count = 0
    target_complete_count = 0
    retreat_complete_count = 0
    retreat_steps_list = []
    for _ in range(n_eval_episodes):
        obs, info = env.reset()
        terminated = False
        truncated = False

        ep_reward = 0.0
        ep_best_dist = float("inf")
        ep_final_dist = None
        ep_collision = False
        ep_enter_target = False
        ep_success = False
        ep_approach_collision = False
        ep_retreat_collision = False
        ep_max_ring_index = -1

        # ===== 新增：episode级标记 =====
        ep_truncated = False
        ep_target_complete = False
        ep_retreat_complete = False
        retreat_start_step = None
        base_env = env.base_env
        if base_env.phase == "alternate" and np.any(base_env.arm_states == 2):
            retreat_start_step = base_env.step_count

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)

            ep_reward += float(reward)

            base_env = env.base_env

            # ===== 碰撞事件：只更新本episode标记，不在这里累计总数 =====
            if info.get("is_collision", False):
                ep_collision = True
                collision_states = info.get("collision_states", [])
                if 1 in collision_states:
                    ep_approach_collision = True
                if 2 in collision_states:
                    ep_retreat_collision = True

            # ===== target / retreat 完成事件：只更新本episode标记 =====
            if info.get("just_completed_target", False):
                ep_target_complete = True
                retreat_start_step = base_env.step_count

            if info.get("just_completed_retreat", False):
                ep_retreat_complete = True
                if retreat_start_step is not None:
                    retreat_steps_list.append(base_env.step_count - retreat_start_step)

            # ===== 当前距离：用于 best_dist / final_dist =====
            if base_env.phase == "alternate" and base_env.sequence_idx < len(base_env.task_sequence):
                current_arm = base_env.task_sequence[base_env.sequence_idx]
                current_dist = float(base_env.distances[current_arm])
            else:
                current_dist = float(np.min(base_env.distances))

            ep_best_dist = min(ep_best_dist, current_dist)
            ep_final_dist = current_dist

            if current_dist <= config.TARGET_THRESHOLD:
                ep_enter_target = True

            ring_radii = list(getattr(config, "TARGET_RING_RADII", []))
            for k, radius in enumerate(ring_radii):
                if current_dist <= radius:
                    ep_max_ring_index = max(ep_max_ring_index, k)

        # ===== while结束后，再统计episode级结果 =====
        ep_success = (base_env.sequence_idx >= len(base_env.task_sequence))
        ep_truncated = bool(truncated)

        rewards.append(ep_reward)
        best_dists.append(ep_best_dist)
        final_dist_all.append(ep_final_dist)
        final_dist_non_collision.append(np.nan if ep_collision else ep_final_dist)
        max_ring_indices.append(ep_max_ring_index)

        collision_count += int(ep_collision)
        enter_target_count += int(ep_enter_target)
        success_count += int(ep_success)
        approach_collision_count += int(ep_approach_collision)
        retreat_collision_count += int(ep_retreat_collision)

        truncation_count += int(ep_truncated)
        target_complete_count += int(ep_target_complete)
        retreat_complete_count += int(ep_retreat_complete)

    env.close()

    result = {
        "avg_reward": float(np.mean(rewards)),
        "avg_best_dist_in_episode": float(np.mean(best_dists)),
        "avg_final_dist_all": float(np.mean(final_dist_all)),
        "avg_final_dist_non_collision": float(np.nanmean(final_dist_non_collision))
        if np.sum(~np.isnan(final_dist_non_collision)) > 0 else np.nan,
        "collision_rate": collision_count / n_eval_episodes,
        "target_enter_rate": enter_target_count / n_eval_episodes,
        "success_rate": success_count / n_eval_episodes,
        "avg_max_ring_index": float(np.mean(max_ring_indices)),
        "approach_collision_rate": approach_collision_count / n_eval_episodes,
        "retreat_collision_rate": retreat_collision_count / n_eval_episodes,
        # ===== 新增 =====
        "truncation_rate": truncation_count / n_eval_episodes,
        "target_complete_rate": target_complete_count / n_eval_episodes,
        "retreat_complete_rate": retreat_complete_count / n_eval_episodes,
        "avg_retreat_steps": float(np.mean(retreat_steps_list)) if len(retreat_steps_list) > 0 else np.nan,
    }
    return result

class DiagnosticPlotCallback(BaseCallback):
    """
    每隔 eval_freq step 做一次评估，把关键指标存下来。
    训练结束后可直接喂给 plot_diagnostic_curves().
    """
    def __init__(
        self,
        task_config,
        forced_obs_pos=None,
        random_static_obstacle=False,
        obs_x_range=(0.45, 0.75),
        obs_y_range=(-0.25, 0.25),
        eval_freq=10000,
        n_eval_episodes=20,
        deterministic=True,
        verbose=1,
        save_dir=None,
        exp_mode="unknown",
    ):
        super().__init__(verbose)
        self.task_config = dict(task_config)
        self.forced_obs_pos = forced_obs_pos
        self.eval_freq = int(eval_freq)
        self.n_eval_episodes = int(n_eval_episodes)
        self.deterministic = deterministic
        self.save_dir = save_dir
        self.exp_mode = exp_mode


        # 关键 history
        self.reward_history = []
        self.best_dist_history = []
        self.final_dist_all_history = []
        self.final_dist_non_collision_history = []
        self.collision_rate_history = []
        self.target_enter_rate_history = []
        self.success_rate_history = []
        self.max_ring_index_history = []
        self.approach_collision_rate_history = []
        self.retreat_collision_rate_history = []

        self.random_static_obstacle = bool(random_static_obstacle)
        self.obs_x_range = tuple(obs_x_range)
        self.obs_y_range = tuple(obs_y_range)

        # ===== 新增 history =====
        self.truncation_rate_history = []
        self.target_complete_rate_history = []
        self.retreat_complete_rate_history = []
        self.avg_retreat_steps_history = []
        # self.traj_dir = os.path.join(FIGURE_DIR, "trajectory_snapshots")
        # os.makedirs(self.traj_dir, exist_ok=True)       

    def _on_step1(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        result = evaluate_sb3_model_detailed(
            model=self.model,
            task_config=self.task_config,
            forced_obs_pos=self.forced_obs_pos,
            random_static_obstacle=self.random_static_obstacle,
            obs_x_range=self.obs_x_range,
            obs_y_range=self.obs_y_range,
            n_eval_episodes=self.n_eval_episodes,
            deterministic=self.deterministic,
        )

        # if self.save_dir is not None:
        #     save_eval_rate_bar_figure(
        #         result_dict=result,
        #         save_path=os.path.join(self.save_dir, f"{self.exp_mode}_eval_rates.png"),
        #         title=f"Eval Rates | mode={self.exp_mode}",
        #     )

        # save_sb3_trajectory_figure(
        #     model=self.model,
        #     task_config=self.task_config,
        #     save_path=os.path.join(self.traj_dir, f"traj_step_{self.num_timesteps}.png"),
        #     forced_obs_pos=self.forced_obs_pos,
        #     random_static_obstacle=self.random_static_obstacle,
        #     obs_x_range=self.obs_x_range,
        #     obs_y_range=self.obs_y_range,
        #     deterministic=self.deterministic,
        #     max_steps=300,
        #     title=f"Train Eval Trajectory @ step={self.num_timesteps}",
        # )

        self.reward_history.append(result["avg_reward"])
        self.best_dist_history.append(result["avg_best_dist_in_episode"])
        self.final_dist_all_history.append(result["avg_final_dist_all"])
        self.final_dist_non_collision_history.append(result["avg_final_dist_non_collision"])
        self.collision_rate_history.append(result["collision_rate"])
        self.target_enter_rate_history.append(result["target_enter_rate"])
        self.success_rate_history.append(result["success_rate"])
        self.max_ring_index_history.append(result["avg_max_ring_index"])
        self.approach_collision_rate_history.append(result["approach_collision_rate"])
        self.retreat_collision_rate_history.append(result["retreat_collision_rate"])

        self.truncation_rate_history.append(result["truncation_rate"])
        self.target_complete_rate_history.append(result["target_complete_rate"])
        self.retreat_complete_rate_history.append(result["retreat_complete_rate"])
        self.avg_retreat_steps_history.append(result["avg_retreat_steps"])

        if self.verbose > 0:
            print("\n" + "-" * 60)
            print(f"[SB3 Diagnostic] step={self.num_timesteps}")
            for k, v in result.items():
                print(f"{k}: {v}")
            print("-" * 60)

        return True

    def _on_step(self) -> bool:
        if self.eval_freq > 0 and (self.num_timesteps % self.eval_freq == 0):
            result = evaluate_sb3_model_detailed(
                model=self.model,
                task_config=self.task_config,
                forced_obs_pos=self.forced_obs_pos,
                random_static_obstacle=self.random_static_obstacle,
                obs_x_range=self.obs_x_range,
                obs_y_range=self.obs_y_range,
                n_eval_episodes=self.n_eval_episodes,
                deterministic=self.deterministic,
                use_mixed_bootstrap=False,   # 标准评估
            )

            # 只存数，不画图
            self.reward_history.append(result["avg_reward"])
            self.success_rate_history.append(result["success_rate"])
            self.collision_rate_history.append(result["collision_rate"])
            self.approach_collision_rate_history.append(result["approach_collision_rate"])
            self.retreat_collision_rate_history.append(result["retreat_collision_rate"])
            self.truncation_rate_history.append(result["truncation_rate"])
            self.target_complete_rate_history.append(result["target_complete_rate"])
            self.retreat_complete_rate_history.append(result["retreat_complete_rate"])
            self.avg_retreat_steps_history.append(result["avg_retreat_steps"])

            if self.verbose > 0:
                print(
                    f"[DiagCallback] step={self.num_timesteps} | "
                    f"success={result['success_rate']:.3f} | "
                    f"collision={result['collision_rate']:.3f} | "
                    f"trunc={result['truncation_rate']:.3f}"
                )

        return True

def evaluate_sb3_model(
    model,
    task_config,
    forced_obs_pos=None,
    random_static_obstacle=False,
    obs_x_range=(0.45, 0.75),
    obs_y_range=(-0.25, 0.25),
    n_eval_episodes: int = 50,
    deterministic: bool = True,
):
    env = SB3TripleArmEnv(task_config=task_config,
            forced_obs_pos=forced_obs_pos,
            random_static_obstacle=random_static_obstacle,
            obs_x_range=obs_x_range,
            obs_y_range=obs_y_range,
            )

    rewards = []
    best_dists = []
    final_dist_all = []
    final_dist_non_collision = []
    collision_count = 0
    enter_target_count = 0
    success_count = 0
    max_ring_indices = []

    for _ in range(n_eval_episodes):
        obs, info = env.reset()
        terminated = False
        truncated = False

        ep_reward = 0.0
        ep_best_dist = float("inf")
        ep_final_dist = None
        ep_collision = False
        ep_enter_target = False
        ep_success = False
        ep_max_ring_index = -1

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += float(reward)

            base_env = env.base_env
            if base_env.phase == "alternate" and base_env.sequence_idx < len(base_env.task_sequence):
                current_arm = base_env.task_sequence[base_env.sequence_idx]
                current_dist = float(base_env.distances[current_arm])
            else:
                current_dist = float(np.min(base_env.distances))

            ep_best_dist = min(ep_best_dist, current_dist)
            ep_final_dist = current_dist

            if bool(info.get("is_collision", False)):
                ep_collision = True

            if current_dist <= config.TARGET_THRESHOLD:
                ep_enter_target = True

            if float(info.get("success", 0.0)) > 0.0 or bool(info.get("success_terminal", False)):
                ep_success = True

            ring_radii = list(getattr(config, "TARGET_RING_RADII", []))
            for k, radius in enumerate(ring_radii):
                if current_dist <= radius:
                    ep_max_ring_index = max(ep_max_ring_index, k)

        rewards.append(ep_reward)
        best_dists.append(ep_best_dist)
        final_dist_all.append(ep_final_dist)
        final_dist_non_collision.append(np.nan if ep_collision else ep_final_dist)
        max_ring_indices.append(ep_max_ring_index)

        collision_count += int(ep_collision)
        enter_target_count += int(ep_enter_target)
        success_count += int(ep_success)

    result = {
        "avg_reward": float(np.mean(rewards)),
        "avg_best_dist_in_episode": float(np.mean(best_dists)),
        "avg_final_dist_all": float(np.mean(final_dist_all)),
        "avg_final_dist_non_collision": float(np.nanmean(final_dist_non_collision)),
        "collision_rate": collision_count / n_eval_episodes,
        "target_enter_rate": enter_target_count / n_eval_episodes,
        "success_rate": success_count / n_eval_episodes,
        "avg_max_ring_index": float(np.mean(max_ring_indices)),
    }

    return result

def save_eval_rate_bar_figure(result_dict, save_path, title="Evaluation Rates"):
    import matplotlib.pyplot as plt
    import os

    keys = [
        "success_rate",
        "collision_rate",
        "approach_collision_rate",
        "retreat_collision_rate",
    ]
    vals = [float(result_dict.get(k, 0.0)) for k in keys]

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure(figsize=(8, 5), dpi=220)
    plt.bar(keys, vals)
    plt.ylim(0.0, 1.05)
    plt.ylabel("Rate")
    plt.title(title)
    plt.xticks(rotation=15)
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()

def save_sb3_trajectory_figure(
    model,
    task_config,
    save_path,
    forced_obs_pos=None,
    random_static_obstacle=False,
    obs_x_range=(0.45, 0.75),
    obs_y_range=(-0.25, 0.25),
    deterministic=True,
    max_steps=300,
    title=None,
):
    """轨迹可视化保存"""
    env = SB3TripleArmEnv(
        task_config={**task_config, "render": False},
        forced_obs_pos=forced_obs_pos,
        random_static_obstacle=random_static_obstacle,
        obs_x_range=obs_x_range,
        obs_y_range=obs_y_range,
    )

    obs, info = env.reset()
    base_env = env.base_env

    trajs = [[base_env.arm_positions[i, :2].copy()] for i in range(3)]

    terminated = False
    truncated = False
    last_info = {}

    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        last_info = info

        for i in range(3):
            trajs[i].append(base_env.arm_positions[i, :2].copy())

        if base_env.step_count >= max_steps:
            break

    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    import numpy as np
    import os

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure(figsize=(8, 6), dpi=220)
    ax = plt.gca()
    ax.set_aspect("equal", adjustable="box")

    # 三条臂轨迹
    labels = ["arm0", "arm1", "arm2"]
    for i in range(3):
        arr = np.array(trajs[i], dtype=np.float32)
        plt.plot(arr[:, 0], arr[:, 1], linewidth=2, label=labels[i])
        plt.scatter(arr[0, 0], arr[0, 1], s=40, marker="o")   # 起点
        plt.scatter(arr[-1, 0], arr[-1, 1], s=60, marker="x") # 终点

    # 原点目标圈
    target_circle = Circle(
        (base_env.target_pos[0], base_env.target_pos[1]),
        radius=float(config.TARGET_THRESHOLD),
        fill=False,
        linestyle="--",
        linewidth=1.5,
    )
    ax.add_patch(target_circle)
    plt.scatter([0.0], [0.0], s=80, marker="x", label="target")

    # 障碍物
    obs_circle = Circle(
        (float(base_env.obs_pos[0]), float(base_env.obs_pos[1])),
        radius=float(base_env.obs_radius),
        fill=False,
        linewidth=2,
    )
    ax.add_patch(obs_circle)

    # 每只臂的起点（也就是 retreat goal）
    if getattr(base_env, "start_positions", None) is not None:
        for i in range(3):
            plt.scatter(
                base_env.start_positions[i, 0],
                base_env.start_positions[i, 1],
                s=30,
                marker="s"
            )

    # 标题
    if title is None:
        title = (
            f"Trajectory | seq_idx={base_env.sequence_idx} | "
            f"collision={last_info.get('is_collision', False)} | "
            f"success={last_info.get('success', 0.0) > 0.0 or last_info.get('retreat_success_terminal', False)}"
        )
    plt.title(title)

    lim = 1.6
    plt.xlim(-lim, lim)
    plt.ylim(-lim, lim)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()

    env.close()

def save_training_metric_histories(save_dir, prefix, diagnostic_callback):
    """
    保存一次训练 run 的 history，供后续跨方法对比画图使用。
    """

    os.makedirs(save_dir, exist_ok=True)

    np.savez(
        os.path.join(save_dir, f"{prefix}_metric_histories.npz"),

        reward_history=np.asarray(diagnostic_callback.reward_history, dtype=np.float32),

        success_rate_history=np.asarray(diagnostic_callback.success_rate_history, dtype=np.float32),
        collision_rate_history=np.asarray(diagnostic_callback.collision_rate_history, dtype=np.float32),
        truncation_rate_history=np.asarray(diagnostic_callback.truncation_rate_history, dtype=np.float32),

        approach_collision_rate_history=np.asarray(diagnostic_callback.approach_collision_rate_history, dtype=np.float32),
        retreat_collision_rate_history=np.asarray(diagnostic_callback.retreat_collision_rate_history, dtype=np.float32),
        target_complete_rate_history=np.asarray(diagnostic_callback.target_complete_rate_history, dtype=np.float32),
        retreat_complete_rate_history=np.asarray(diagnostic_callback.retreat_complete_rate_history, dtype=np.float32),
        avg_retreat_steps_history=np.asarray(diagnostic_callback.avg_retreat_steps_history, dtype=np.float32),
    )

def plot_method_comparison_from_npz(npz_paths, labels, save_dir, prefix="compare"):
    """
    读取多个训练 run 保存的 history，并画跨方法对比图。
    约束：每张图只画一个指标，最多 3 条曲线（对应 3 个方法）。
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt

    os.makedirs(save_dir, exist_ok=True)

    # 每张图一个指标，避免太杂
    metric_specs = [
        ("success_rate_history", "Success Rate Comparison", "Rate", (0.0, 1.05)),
        ("collision_rate_history", "Collision Rate Comparison", "Rate", (0.0, 1.05)),
        ("truncation_rate_history", "Truncation Rate Comparison", "Rate", (0.0, 1.05)),
        ("retreat_complete_rate_history", "Retreat Complete Rate Comparison", "Rate", (0.0, 1.05)),
        ("target_complete_rate_history", "Target Complete Rate Comparison", "Rate", (0.0, 1.05)),
        ("avg_retreat_steps_history", "Average Retreat Steps Comparison", "Steps", None),
        ("reward_history", "Reward Comparison", "Reward", None),
    ]

    loaded = [np.load(p, allow_pickle=True) for p in npz_paths]

    for metric_key, title, ylabel, ylim in metric_specs:
        fig = plt.figure(figsize=(8, 5), dpi=220)

        for data, label in zip(loaded, labels):
            if metric_key not in data.files:
                continue

            y = np.asarray(data[metric_key], dtype=np.float32)
            x = np.arange(len(y))
            plt.plot(x, y, label=label)

        plt.xlabel("Eval Index")
        plt.ylabel(ylabel)
        plt.title(title)
        if ylim is not None:
            plt.ylim(*ylim)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        fig.savefig(os.path.join(save_dir, f"{prefix}_{metric_key}.png"), dpi=220)
        plt.close(fig)

def plot_training_metric_panels(
    save_dir,
    prefix,
    reward_history=None,

    success_rate_history=None,
    collision_rate_history=None,
    truncation_rate_history=None,

    approach_collision_rate_history=None,
    retreat_collision_rate_history=None,
    retreat_complete_rate_history=None,

    target_complete_rate_history=None,
    avg_retreat_steps_history=None,
):
    """
    将训练过程中的关键指标拆成多张图保存。
    每张图最多 3 条曲线，避免太杂。

    图1：success / collision / truncation
    图2：approach_collision / retreat_collision / retreat_complete
    图3：target_complete / avg_retreat_steps
    图4：reward curve
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt

    os.makedirs(save_dir, exist_ok=True)

    # ---------- 图1：总体结果 ----------
    fig1 = plt.figure(figsize=(8, 5), dpi=220)
    if success_rate_history is not None:
        plt.plot(np.arange(len(success_rate_history)),
                 np.asarray(success_rate_history, dtype=np.float32),
                 label="success_rate")
    if collision_rate_history is not None:
        plt.plot(np.arange(len(collision_rate_history)),
                 np.asarray(collision_rate_history, dtype=np.float32),
                 label="collision_rate")
    if truncation_rate_history is not None:
        plt.plot(np.arange(len(truncation_rate_history)),
                 np.asarray(truncation_rate_history, dtype=np.float32),
                 label="truncation_rate")

    plt.xlabel("Eval Index")
    plt.ylabel("Rate")
    plt.ylim(0.0, 1.05)
    plt.title("Training Metrics I: Success / Collision / Truncation")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig1.savefig(os.path.join(save_dir, f"{prefix}_panel1_main_rates.png"), dpi=220)
    plt.close(fig1)

    # ---------- 图2：碰撞细分 + 回撤完成 ----------
    fig2 = plt.figure(figsize=(8, 5), dpi=220)
    if approach_collision_rate_history is not None:
        plt.plot(np.arange(len(approach_collision_rate_history)),
                 np.asarray(approach_collision_rate_history, dtype=np.float32),
                 label="approach_collision_rate")
    if retreat_collision_rate_history is not None:
        plt.plot(np.arange(len(retreat_collision_rate_history)),
                 np.asarray(retreat_collision_rate_history, dtype=np.float32),
                 label="retreat_collision_rate")
    if retreat_complete_rate_history is not None:
        plt.plot(np.arange(len(retreat_complete_rate_history)),
                 np.asarray(retreat_complete_rate_history, dtype=np.float32),
                 label="retreat_complete_rate")

    plt.xlabel("Eval Index")
    plt.ylabel("Rate")
    plt.ylim(0.0, 1.05)
    plt.title("Training Metrics II: Collision Breakdown / Retreat Complete")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig2.savefig(os.path.join(save_dir, f"{prefix}_panel2_retreat_breakdown.png"), dpi=220)
    plt.close(fig2)

    # ---------- 图3：阶段完成率 + 回撤耗时 ----------
    fig3 = plt.figure(figsize=(8, 5), dpi=220)
    if target_complete_rate_history is not None:
        plt.plot(np.arange(len(target_complete_rate_history)),
                 np.asarray(target_complete_rate_history, dtype=np.float32),
                 label="target_complete_rate")
    if avg_retreat_steps_history is not None:
        plt.plot(np.arange(len(avg_retreat_steps_history)),
                 np.asarray(avg_retreat_steps_history, dtype=np.float32),
                 label="avg_retreat_steps")

    plt.xlabel("Eval Index")
    plt.title("Training Metrics III: Stage Completion / Retreat Steps")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig3.savefig(os.path.join(save_dir, f"{prefix}_panel3_stage_progress.png"), dpi=220)
    plt.close(fig3)

    # ---------- 图4：reward ----------
    fig4 = plt.figure(figsize=(8, 5), dpi=220)
    if reward_history is not None:
        plt.plot(np.arange(len(reward_history)),
                 np.asarray(reward_history, dtype=np.float32),
                 label="reward_history")
    plt.xlabel("Eval Index")
    plt.ylabel("Reward")
    plt.title("Training Metrics IV: Reward Curve")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig4.savefig(os.path.join(save_dir, f"{prefix}_panel4_reward.png"), dpi=220)
    plt.close(fig4)

def render_sb3_model(model_path, task_config, forced_obs_pos=None, n_episodes=3, deterministic=True,random_static_obstacle=False,
    obs_x_range=(0.45, 0.75),
    obs_y_range=(-0.25, 0.25),):
    env = SB3TripleArmEnv(
        task_config={**task_config, "render": True, "render_every": 1},
        forced_obs_pos=forced_obs_pos,
        random_static_obstacle=random_static_obstacle,
        obs_x_range=obs_x_range,
        obs_y_range=obs_y_range,
    )
    model = PPO.load(model_path)
    print_every = 10
    for ep in range(n_episodes):
        obs, info = env.reset()
        #
        # print(
        #     f"[Episode {ep}] obs_pos={env.base_env.obs_pos.tolist()}, "
        #     f"forced_obs_pos={info.get('forced_obs_pos', None)}, "
        #     f"random_static_obstacle={info.get('random_static_obstacle', None)}"
        # )
        terminated = False
        truncated = False
        last_info = {}
        while not (terminated or truncated):
            if (env.base_env.step_count % print_every) == 0:
                be = env.base_env
                print(
                    f"[Episode {ep} | step={be.step_count}] "
                    f"phase={be.phase}, seq_idx={be.sequence_idx}, "
                    f"arm_states={be.arm_states.tolist()}, "
                    f"hold_steps={be.target_hold_steps}"
                )
                arm = env.base_env.task_sequence[env.base_env.sequence_idx] if env.base_env.sequence_idx < len(env.base_env.task_sequence) else 0
                retreat_goal = env.base_env.start_positions[arm]
                retreat_dist = float(np.linalg.norm(env.base_env.arm_positions[arm] - retreat_goal))
                print(f"  retreat_dist={retreat_dist:.4f}")
                print(f"  pos  = {be.arm_positions.tolist()}")
                print(f"  dist = {be.distances.tolist()}")
                print(f"  obs_pos = {be.obs_pos.tolist()}")
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            last_info = info
            if info.get("success_terminal", False):
                print(f"[Episode {ep} | step={env.base_env.step_count}] success_terminal=True")

            if info.get("is_collision", False):
                print(f"[Episode {ep} | step={env.base_env.step_count}] collision=True")
            # if (env.base_env.step_count % 10) == 0:
            #     print(
            #         f"[Episode {ep} | step={env.base_env.step_count}] "
            #         f"obs_pos={env.base_env.obs_pos.tolist()}, "
            #         f"obs_vel={env.base_env.obs_vel.tolist()}"
            #     )

        be = env.base_env
        final_dist = float(np.min(be.distances))

        print("-" * 70)
        print(
            f"[Episode {ep} END] "
            f"terminated={terminated}, truncated={truncated}, "
            f"success_terminal={last_info.get('success_terminal', False)}, "
            f"is_collision={last_info.get('is_collision', False)}"
        )
        print(
            f"[Episode {ep} END] "
            f"seq_idx={be.sequence_idx}, arm_states={be.arm_states.tolist()}, "
            f"hold_steps={be.target_hold_steps}, final_dist={final_dist:.4f}"
        )
        print(f"[Episode {ep} END] positions={be.arm_positions.tolist()}")
        print("-" * 70)

        print(
            f"[Episode {ep}] terminated={terminated}, truncated={truncated}, "
            f"final_dist={float(np.min(env.base_env.distances)):.4f}, "
            f"hold_steps={env.base_env.target_hold_steps}, "
            f"seq_idx={env.base_env.sequence_idx}"
        )

    env.close()

if __name__ == "__main__":
    EXP_MODE = "multi_current_dynamic_circle_mixed_retreat"
    # # 可切换：
    # # EXP_MODE = "single_current_fixed，单任务 + 固定静止障碍"
    # # EXP_MODE = "single_current_randstatic，单任务 + 随机静止障碍"
    # # EXP_MODE = "multi_current_no_obs，多任务 + 无障碍"
    # # EXP_MODE = "multi_current_fixed，多任务 + 固定静止障碍"
    # # EXP_MODE = "multi_current_randstatic，多任务 + 随机静止障碍"
    # # EXP_MODE = "multi_current_dynamic_axis_y,低速单轴往返动态障碍"
    # # EXP_MODE = "multi_current_dynamic_circle，圆周障碍物"
    # # EXP_MODE = "retreat_only_fixed",静止障碍物返回测试
    # # EXP_MODE = multi_current_dynamic_circle_collect_handoff 圆障碍物状态1结束点分布收集
    # # 1) 训练
    # model, save_dir, task_config, forced_obs_pos = run_sb3_ppo_experiment(EXP_MODE)

    # 2) 重新拿一遍完整实验配置（评估 / render 统一用它，避免配错）
    exp_cfg = build_experiment_config(EXP_MODE)

    task_config = exp_cfg["task_config"]
    forced_obs_pos = exp_cfg["forced_obs_pos"]
    random_static_obstacle = exp_cfg["random_static_obstacle"]
    obs_x_range = exp_cfg["obs_x_range"]
    obs_y_range = exp_cfg["obs_y_range"]

    # # 3) 评估
    # result = evaluate_sb3_model_detailed(
    #     model=model,
    #     task_config=task_config,
    #     forced_obs_pos=forced_obs_pos,
    #     random_static_obstacle=random_static_obstacle,
    #     obs_x_range=obs_x_range,
    #     obs_y_range=obs_y_range,
    #     n_eval_episodes=50,
    #     deterministic=True,
    # )

    # save_eval_metric_panels(
    #     result_dict=result,
    #     save_dir=save_dir,
    #     prefix=EXP_MODE,
    # )

    # print("\n" + "=" * 60)
    # print(f"SB3 PPO 评估结果 | mode={EXP_MODE}")
    # print("=" * 60)
    # for k, v in result.items():
    #     print(f"{k}: {v}")

    # # 4) 可选：训练完直接 render 看 best_model
    # render_after_train = True
    # if render_after_train:
    #     render_sb3_model(
    #         model_path=os.path.join(save_dir, "best_model", "best_model.zip"),
    #         task_config={**task_config, "render": True, "render_every": 3},
    #         forced_obs_pos=forced_obs_pos,
    #         n_episodes=5,
    #         deterministic=True,
    #         random_static_obstacle=random_static_obstacle,
    #         obs_x_range=obs_x_range,
    #         obs_y_range=obs_y_range,
    #     )

    # 5) 可选：直接 render 某个已训练好的模型
    render_sb3_model(
            model_path=os.path.join("experiments/2026-03-18_23-14-09/figure/sb3_ppo_multi_current_dynamic_circle/best_model/best_model.zip"),
            task_config={**task_config, "render": True, "render_every": 3},
            forced_obs_pos=forced_obs_pos,
            n_episodes=5,
            deterministic=True,
            random_static_obstacle=random_static_obstacle,
            obs_x_range=obs_x_range,
            obs_y_range=obs_y_range,
        )
    
    # compare_dir = os.path.join("experiments/666")
    # os.makedirs(compare_dir, exist_ok=True)

    # plot_method_comparison_from_npz(
    #     npz_paths=[
    #         "experiments/666/300.npz",
    #         "experiments/666/450.npz",
    #         "experiments/666/64.npz",
    #     ],
    #     labels=[
    #         "baseline_300",
    #         "longer_450",
    #         "mixed_300_64",
    #     ],
    #     save_dir=compare_dir,
    #     prefix="method_compare",
    # )

    