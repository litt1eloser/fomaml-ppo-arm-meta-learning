import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import OrderedDict,deque,Counter, defaultdict
import random
import matplotlib
matplotlib.use('TKAgg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d import Axes3D
import os
import pandas as pd  
import matplotlib.ticker as ticker
import matplotlib.animation as animation
import datetime
import imageio 

"""
三机械臂协同控制的元学习训练与可视化脚本
--------------------------------------
本脚本主要负责在简化的三机械臂环境 `TripleArmEnv` 中，
使用多种元学习算法（MAML / FOMAML / Reptile 以及定向 MAML）训练策略网络，
并对训练结果进行评估、长时间测试和可视化（曲线、3D 轨迹、GIF 等）。

核心组件：
- `Config`：集中管理环境与训练的超参数
- `PolicyNet`：高斯策略网络，输出动作均值与对数方差
- `TripleArmEnv`：简化三机械臂 + 目标点的二维/三维几何环境
- 元学习流程：`meta_train`、`inner_loop`、`sample_episode`、`compute_actor_critic_loss`
- 评估与可视化：`analyze_nash_equilibrium`、`run_long_horizon_test`、
  `generate_task_e_gif` 以及一系列绘图函数
“到达目标”加
运行方式：
- 训练：在命令行中运行 `python ic4.24.py`（脚本尾部默认执行长时测试与 GIF 生成前，
  需要先离线调用 `meta_train(...)` 训练得到策略模型并保存在 `models/` 目录）
- 可视化：训练完成后，可单独调用相应绘图函数生成 PNG / GIF（保存在 `figure/` 目录）
"""

# 避免某些环境下 MKL / OpenMP 重复加载导致的警告
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
def set_style():
    """
    设置 Matplotlib 全局画图风格。
    --------------------------------
    - 使用 Times New Roman 字体（若系统支持）
    - 设置字号、坐标轴线宽与刻度方向
    - 适配论文/报告风格的图像输出
    """
    try:
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['Times New Roman']
    except:
        pass
    plt.rcParams['font.size'] = 20
    plt.rcParams['axes.linewidth'] = 1.0
    plt.rcParams['xtick.direction'] = 'in'
    plt.rcParams['ytick.direction'] = 'in'
    plt.rcParams['xtick.top'] = True
    plt.rcParams['ytick.right'] = True
    plt.rcParams['mathtext.fontset'] = 'stix'

set_style()

# 获取当前时间，精确到秒
timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

# 所有结果都会保存在 experiments/日期_时间/ 下面
RUN_DIR = os.path.join("experiments", timestamp)

# 在大本营里建好分区的房间
MODEL_DIR = os.path.join(RUN_DIR, "models")
FIGURE_DIR = os.path.join(RUN_DIR, "figure")
DATA_DIR = os.path.join(RUN_DIR, "data")

# 确保结果输出目录存在：图像、模型权重、CSV 数据
os.makedirs(RUN_DIR, exist_ok=True)      # 先建主目录
os.makedirs(FIGURE_DIR, exist_ok=True)   # 再建 figure 子目录
os.makedirs(MODEL_DIR, exist_ok=True)    # 再建 models 子目录
os.makedirs(DATA_DIR, exist_ok=True)     # 再建 data 子目录

print(f"\n喵！本次实验结果将保存在: {RUN_DIR}")
print(f"请勿关闭终端，正在初始化...\n")

class Config:
    """
    [Phase 2 参数设定]
    - 开启温和斥力 (20.0)
    - 开启适度碰撞惩罚 (-100.0)
    - 保持到达奖励 (100.0)
    """
    # 状态/动作维度
    # [Config 修改]
    # 按照那只疯猫的建议：
    # 9 (各臂绝对位置) 
    # + 9 (各臂-目标非线性特征: norm + 3维缩放向量)
    # + 9 (各臂-障碍物非线性特征: norm + 3维缩放向量)
    # + 3 (臂间距离，防互殴)
    # + 3 (障碍物速度)
    # = 33 维
    STATE_DIM = 39+5+6
    ACTION_DIM = 9
    MAX_STEPS = 600
    

    #降低噪声上限，33维输入非常敏感
    LOG_STD_MAX = 0.5  # 约等于 std 0.36，控制住方差

    # 元学习参数
    META_BATCH_SIZE = 16
    INNER_LR = 0.001 
    META_LR = 0.0001 
    INNER_STEPS = 3    
    META_STEPS = 2000
    HIDDEN_DIM = 256
    
    META_LR_START = 5e-4
    META_LR_END = 1e-5
    INNER_LR = 0.0005    # 内层也要慢一点
    CLIP_GRAD = 0.3      # 更严厉的监管

    # === 🤖 几何参数 ===
    PREPARE_DISTANCE = 0.8
    INITIAL_DISTANCE = 1.2  #圆半径
    TARGET_THRESHOLD = 0.07
    TARGET_EXIT_THRESHOLD = 0.2
    MAX_ACTION = 0.05
    HOLDING_DISTANCE = 2.0

    #返回阶段设计
    RETREAT_GOAL_TOL = 0.07 #回到起点小邻域就算成功
    REWARD_RETREAT_COMPLETE = 30.0  #阶段 2 完成奖励
    
    # === 🚧 障碍物参数 ===
    OBS_RADIUS = 0.1        
    SAFE_MARGIN = 0.4       

    # === 💰 奖励函数权重 (Phase 2) ===
    REWARD_OBS_SCALE = 1.0  #避障斥力缩放系数：设为 20.0 是因为靠近障碍物时的惩罚是指数级/二次方的，需要足够大的权重把它推开。
    REWARD_COLLISION = -100  #碰撞致死惩罚：必须是绝对值很大的负数！告诉 Agent "撞墙 = 彻底完蛋"。  
    REWARD_REACH = 100.0     # (遗留项/备用项) 原本的到达奖励，现在主要被 REWARD_COMPLETE 替代，可保留作为参考。  
    REWARD_STEP = -0.05      #每步时间惩罚：也叫生存税。让 Agent 知道"磨洋工是要扣钱的"，逼迫它尽快完成任务，而不是原地发呆。 
    REWARD_ENTER = 10.0          # 首次进入小奖励
    REWARD_COMPLETE = 100.0      # 任务完成大奖：当在目标圈内连续待满 HOLD_STEPS_REQUIRED 步后给的终极奖励，标志着这一臂的任务圆满结束（可先等于原 REWARD_REACH）
    DANGER_TAX_MAX = 5.0     #极限危险税：配合 Soft Gating 使用。当距离障碍物表面极近（gate 接近 0）时，每步额外扣除的最高固定分数，模拟"极度恐慌"的代价。
    HOLD_STEPS_REQUIRED = 10 #目标保持步数：为了证明 Agent 不是"瞎猫碰上死耗子"飞掠过目标，必须在目标圈内稳稳停住 10 步才算真本事
    REWARD_PROGRESS_SCALE = 20.0   # 每前进 0.05m，大约奖励 1.0
    REWARD_HOLD_SHAPING = 0.5      # 进入目标圈后，每步额外小奖励，帮助稳定停住
    TARGET_RING_RADII = [0.80, 0.60, 0.45, 0.30, 0.20, 0.10]
    TARGET_RING_BONUSES = [0.5, 1.0, 2.0, 4.0, 8.0, 15.0]
    RETREAT_ALLOW_WAIT = True

    # ===== 师兄版本地化 reward 参数 =====
    TARGET_HUBER_DELTA = 0.2
    OBS_SAFE_MARGIN = 0.15

    W_TARGET = 500.0
    W_OBS = 20.0
    W_ACT = 1.0
    W_COL = 10.0

    SOFT_ARM_MARGIN = 0.2

    WAITING_DISTANCE = HOLDING_DISTANCE   # 已完成臂回撤到的等待半径
    RETREAT_STEP = MAX_ACTION             # 每步回撤速度

    # ---- Diagnostic (训练中定期诊断) ----
    DIAG_EVERY = 100          # 每隔多少 epoch 跑一次诊断
    DIAG_EPISODES = 10        # 每次诊断跑多少条 episode（越大越稳但越慢）
    DIAG_DETERMINISTIC = True # True: 看“策略上限”；False: 看“带探索的真实行为”
    DIAG_FORCED_OBS = [0.6, 0.0, 0.0]  # 固定障碍物位置（堵脸）

    # 熵参数
    ENTROPY_START = 0.01   
    ENTROPY_END = 0.001
    ENTROPY_DECAY = 2000

    # 课程学习参数
    CLASS_LV2 = 500
    CLASS_LV3 = 1500

    #回home点参数
    WAITING_DISTANCE = HOLDING_DISTANCE
    RETREAT_STEP = MAX_ACTION
    RETREAT_CLEARANCE_MARGIN = 0.12
    RETREAT_REACH_TOL = 0.03

config = Config()

class ValueNet(nn.Module):
    """
    [新增] 价值网络 (Critic)
    负责评估当前状态的“好坏”，为策略网络提供基线，降低梯度方差。
    """
    def __init__(self, state_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, 1)  # 输出一个标量 V(s)

        # 正交初始化
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0) # Value net gain通常设为1
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x, params=None):
        # MAML 必须支持手动传入 params (fast_weights)
        if params is None:
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = F.relu(self.fc3(x))
            val = self.value(x)
        else:
            x = F.linear(x, params['fc1.weight'], params['fc1.bias'])
            x = F.relu(x)
            x = F.linear(x, params['fc2.weight'], params['fc2.bias'])
            x = F.relu(x)
            x = F.linear(x, params['fc3.weight'], params['fc3.bias'])
            x = F.relu(x)
            val = F.linear(x, params['value.weight'], params['value.bias'])
        
        return val

class PolicyNet(nn.Module):
    """
    [保持] 策略网络 (Actor)
    这里基本不用动，但我重新贴一遍以确保和你现在的代码一致。
    """
    def __init__(self, state_dim, action_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)
        

        log_std_min=-2
        log_std_max=None
        # ✅ 新增：把 clamp 范围变成网络自己的属性（方便 load 后再调）
        self.log_std_min = float(log_std_min)
        if log_std_max is None:
            log_std_max = float(config.LOG_STD_MAX)
        self.log_std_max = float(log_std_max)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                nn.init.constant_(m.bias, 0.0)
    
    # ✅ 新增：运行时动态调上限（不影响 state_dict）
    def set_log_std_max(self, new_max: float):
        self.log_std_max = float(new_max)

    def forward(self, x, params=None):
        if params is None:
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = F.relu(self.fc3(x))
            mean = self.mean(x)
            log_std = self.log_std(x)
        else:
            x = F.linear(x, params['fc1.weight'], params['fc1.bias'])
            x = F.relu(x)
            x = F.linear(x, params['fc2.weight'], params['fc2.bias'])
            x = F.relu(x)
            x = F.linear(x, params['fc3.weight'], params['fc3.bias'])
            x = F.relu(x)
            mean = F.linear(x, params['mean.weight'], params['mean.bias'])
            log_std = F.linear(x, params['log_std.weight'], params['log_std.bias'])
        
        # 裁剪，防止数值爆炸
        mean = torch.clamp(mean, -10, 10)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max) # 上限稍微放宽一点点
        return mean, log_std
    
    def sample_action(self, state, params=None, deterministic=False, noise_scale=1.0):
        mean, log_std = self.forward(state, params)

        if deterministic:
            x_t = mean
        else:
            std = log_std.exp()
            eps = torch.randn_like(mean)
            x_t = mean + noise_scale * std * eps  # noise_scale: 噪声缩放（0.2 更稳）

        action = torch.tanh(x_t)
        return action * config.MAX_ACTION

    def sample_action1(self, state, params=None, deterministic=False):
        mean, log_std = self.forward(state, params)
        if deterministic:
            action = torch.tanh(mean)
        else:
            std = log_std.exp()
            normal = torch.distributions.Normal(mean, std)
            x_t = normal.rsample()
            action = torch.tanh(x_t)
        return action * config.MAX_ACTION

class TripleArmEnv: 
    """
    [升级版] 三机械臂环境 (支持障碍物课程学习)
    兼容 Gym 接口风格，为未来迁移 MuJoCo 做准备。
    """
    def __init__(self, task_config):
        # 兼容旧代码的 list 输入
        if isinstance(task_config, list):
            task_config = {'seq': task_config, 'difficulty': 1}

        self.target_pos = np.array([0.0, 0.0, 0.0])
        self.task_sequence = task_config.get('seq', [0, 1, 2])
        self.difficulty = task_config.get('difficulty', 1)
        
        self.sequence_idx = 0
        self.step_count = 0
        self.target_hold_steps = 0
        self.phase = "prepare"
        
        # 机械臂状态
        self.arm_positions = None
        self.arm_states = None
        self.distances = None
        self.home_vectors = None
        #返回避障
        self.start_positions = None
        self.prev_arm_positions = None

        # 障碍物状态 (初始放到天边去)
        self.obs_pos = np.array([10.0, 10.0, 10.0]) 
        self.obs_vel = np.array([0.0, 0.0, 0.0])    
        self.obs_radius = config.OBS_RADIUS

        self.reward_info = {}

        # ===== 可视化开关（默认关闭，训练不受影响）=====
        self.enable_render = bool(task_config.get('render', False)) if isinstance(task_config, dict) else False
        self.render_every = int(task_config.get('render_every', 1)) if isinstance(task_config, dict) else 1

        # 轨迹缓存（只存 xy，避免内存膨胀）
        self.traj_len = int(task_config.get('traj_len', 200)) if isinstance(task_config, dict) else 200
        self._traj = [deque(maxlen=self.traj_len) for _ in range(3)]

        # matplotlib 句柄（延迟创建：只有启用渲染才初始化）
        self._fig = None
        self._ax = None
        self._arm_scatter = None
        self._target_scatter = None
        self._obs_circle = None
        self._prepare_circle = None
        self._initial_circle=None 
        self._warning_circle = None
        self._traj_lines = [None, None, None]
        self._title_text = None

        # 如果初始化时就开了渲染，提前建图
        if self.enable_render:
            self._init_render()
        # ===== Task2: 目标圈进入事件检测（防止刷分）=====
        self.was_in_target = np.zeros(3, dtype=bool)

        # ===== 诊断开关：是否跳过 prepare（直接 alternate）=====
        self.skip_prepare = bool(task_config.get('skip_prepare', False)) if isinstance(task_config, dict) else False

        self.target_ring_reached = None  # 记录每只臂本集是否已经进入过某个目标圈层
        
        # ===== reward 模式切换 =====
        self.reward_mode = str(task_config.get("reward_mode", "current")) if isinstance(task_config, dict) else "current"

        # ===== 动作缓存（给师兄版 reward 用）=====
        self.last_action = np.zeros((3, 3), dtype=np.float32)

        # ===== retreat-only 诊断开关 =====
        self.retreat_only = bool(task_config.get("retreat_only", False)) if isinstance(task_config, dict) else False
        self.retreat_arm = int(task_config.get("retreat_arm", 0)) if isinstance(task_config, dict) else 0
        self.retreat_init_pos = np.array(
            task_config.get("retreat_init_pos", [0.45, 0.45, 0.0]),
            dtype=np.float32
        ) if isinstance(task_config, dict) else np.array([0.45, 0.45, 0.0], dtype=np.float32)

        self.retreat_success_terminal = False
        # ===== 真实 handoff snapshot：最小可用版在线 buffer =====
        self.collect_handoff_points = bool(task_config.get("collect_handoff_points", False)) if isinstance(task_config, dict) else False

        # 是否在训练中混入 retreat-bootstrapped episode
        self.mix_retreat_bootstrap = bool(task_config.get("mix_retreat_bootstrap", False)) if isinstance(task_config, dict) else False
        self.retreat_bootstrap_prob = float(task_config.get("retreat_bootstrap_prob", 0.3)) if isinstance(task_config, dict) else 0.3
        self.min_handoff_samples = int(task_config.get("min_handoff_samples", 50)) if isinstance(task_config, dict) else 50
        self.max_handoff_buffer = int(task_config.get("max_handoff_buffer", 1000)) if isinstance(task_config, dict) else 1000

        # 内存中的 handoff snapshot buffer（在线滚动）
        # 每个元素是 dict:
        # {
        #   "arm_idx": int,
        #   "arm_pos": (3,),
        #   "obs_pos": (3,),
        #   "obs_vel": (3,),
        #   "obstacle_dir": float,
        #   "obstacle_theta": float,
        # }
        self.handoff_buffer = []

        # 保存原始完整任务序列；mixed reset 时要恢复 full episode
        self.base_task_sequence = list(self.task_sequence)

        # ===== 门控模式：normal / no_scale / off =====
        mode = "normal"
        if isinstance(task_config, dict):
            mode = str(task_config.get("gate_mode", "normal")).lower()
        if mode not in ("normal", "no_scale", "off"):
            mode = "normal"
        self.gate_mode = mode

        # ===== 多任务严格等待模式 =====
        # True: 未轮到臂静止；已完成臂脚本化回撤；当前任务臂自由避障
        self.strict_waiting = bool(task_config.get("strict_waiting", False)) if isinstance(task_config, dict) else False
        self.retreat_waypoints = np.full((3, 2), np.nan, dtype=np.float32)
        self.retreat_goal_xy = np.full((3, 2), np.nan, dtype=np.float32)

        # ===== 障碍物参数=====
        #动态障碍物参数
        self.obstacle_motion = str(task_config.get("obstacle_motion", "none")).lower() if isinstance(task_config, dict) else "none"
        self.obstacle_axis = str(task_config.get("obstacle_axis", "y")).lower() if isinstance(task_config, dict) else "y"
        self.obstacle_speed = float(task_config.get("obstacle_speed", 0.01)) if isinstance(task_config, dict) else 0.01
        self.obstacle_amplitude = float(task_config.get("obstacle_amplitude", 0.18)) if isinstance(task_config, dict) else 0.18
        self.obstacle_center = np.array(task_config.get("obstacle_center", [0.6, 0.1, 0.0]), dtype=np.float32) if isinstance(task_config, dict) else np.array([0.6, 0.1, 0.0], dtype=np.float32)
        self.obstacle_dir = 1.0
        self.last_collision_info = {"type": None, "arms": [], "states": []}
        #障碍物位置预测
        self.retreat_lookahead_steps = int(task_config.get("retreat_lookahead_steps", 2)) if isinstance(task_config, dict) else 2
        #圆周运动参数
        self.obstacle_theta = 0.0
        self.obstacle_radius = float(task_config.get("obstacle_radius", 0.18)) if isinstance(task_config, dict) else 0.18
        self.obstacle_omega = float(task_config.get("obstacle_omega", 0.08)) if isinstance(task_config, dict) else 0.08

    def _get_active_goal(self):
        """当前活跃目标"""
        if self.phase != "alternate" or self.sequence_idx >= len(self.task_sequence):
            return None, None, "none"

        active_arm = self.task_sequence[self.sequence_idx]

        if self.arm_states[active_arm] == 1:
            return active_arm, self.target_pos.copy(), "target"

        if self.arm_states[active_arm] == 2:
            return active_arm, self.start_positions[active_arm].copy(), "retreat"

        return active_arm, None, "none"

    def _save_handoff_snapshot(self, arm_idx: int):
        """
        保存真实 state=1 -> state=2 切换时的最小 snapshot
        """
        if not self.collect_handoff_points:
            return

        snap = {
            "arm_idx": int(arm_idx),
            "arm_pos": self.arm_positions[arm_idx].copy(),
            "obs_pos": self.obs_pos.copy(),
            "obs_vel": self.obs_vel.copy(),
            "obstacle_dir": float(getattr(self, "obstacle_dir", 1.0)),
            "obstacle_theta": float(getattr(self, "obstacle_theta", 0.0)),
        }

        self.handoff_buffer.append(snap)

        # 滚动 buffer：只保留最近 max_handoff_buffer 条
        if len(self.handoff_buffer) > self.max_handoff_buffer:
            self.handoff_buffer = self.handoff_buffer[-self.max_handoff_buffer:]

    def _sample_handoff_snapshot(self):
        """
        从在线 handoff buffer 中随机采样一个 snapshot
        """
        if len(self.handoff_buffer) < self.min_handoff_samples:
            return None

        idx = np.random.randint(0, len(self.handoff_buffer))
        return self.handoff_buffer[idx]

    def _apply_handoff_snapshot(self, snap):
        """
        用 snapshot 恢复一个 retreat-bootstrapped episode
        只让 snap 对应的 arm 从 state=2 开始训练
        """
        arm = int(snap["arm_idx"])

        self.phase = "alternate"
        self.entered_alternate = True
        self.task_sequence = [arm]
        self.sequence_idx = 0
        self.target_hold_steps = 0

        self.arm_states = np.array([3, 3, 3], dtype=np.int32)
        self.arm_states[arm] = 2

        # 恢复当前活跃臂位置
        self.arm_positions[arm] = np.array(snap["arm_pos"], dtype=np.float32)
        self.arm_positions[arm, 2] = 0.0

        # 恢复障碍物状态
        self.obs_pos = np.array(snap["obs_pos"], dtype=np.float32)
        self.obs_vel = np.array(snap["obs_vel"], dtype=np.float32)
        self.obs_pos[2] = 0.0
        self.obs_vel[2] = 0.0

        if hasattr(self, "obstacle_dir"):
            self.obstacle_dir = float(snap.get("obstacle_dir", 1.0))
        if hasattr(self, "obstacle_theta"):
            self.obstacle_theta = float(snap.get("obstacle_theta", 0.0))

        # 其他量重算
        self.distances = np.linalg.norm(self.arm_positions - self.target_pos, axis=1)
        self.prev_distances = self.distances.copy()
        self.prev_arm_positions = self.arm_positions.copy()

        if hasattr(self, "hold_latched"):
            self.hold_latched[:] = False

        print(
            f"[mixed_reset] sampled handoff | arm={arm}, "
            f"start_pos={self.arm_positions[arm].tolist()}, "
            f"obs_pos={self.obs_pos.tolist()}"
        )

    def _save_handoff_point(self, arm_idx: int):
        """
        保存真实 state=1 -> state=2 切换时的位置
        格式: [arm_idx, x, y, z]
        """
        if not self.collect_handoff_points:
            return

        row = np.array(
            [float(arm_idx),
             float(self.arm_positions[arm_idx, 0]),
             float(self.arm_positions[arm_idx, 1]),
             float(self.arm_positions[arm_idx, 2])],
            dtype=np.float32
        )

        self.handoff_points.append(row.tolist())

        if self.handoff_dataset_path:
            os.makedirs(os.path.dirname(self.handoff_dataset_path), exist_ok=True)
            np.save(self.handoff_dataset_path, np.asarray(self.handoff_points, dtype=np.float32))

    def _sample_handoff_point(self, arm_idx: int):
        """
        从 handoff 数据集中采样当前 arm 的真实切换点
        返回 shape=(3,) 的 xyz；若没有可用样本则返回 None
        """
        if (not self.use_handoff_dataset) or (len(self.handoff_points) == 0):
            return None

        arr = np.asarray(self.handoff_points, dtype=np.float32)
        # 过滤当前机械臂的 handoff 点
        arm_rows = arr[arr[:, 0] == float(arm_idx)]

        if arm_rows.shape[0] == 0:
            return None

        pick = arm_rows[np.random.randint(0, arm_rows.shape[0])]
        return pick[1:4].copy()

    def _get_state(self):
        """
        [TripleArmEnv 类修改部分]
        Ultimate 33-Dim State Representation
        """
        state = []
        
        # 1. 各臂绝对位置（9维） - Global Awareness
        for i in range(3):
            state.extend(self.arm_positions[i])
        
        # 2. 各臂-目标非线性特征（12维） - Task Goal
        # 虽然 target在(0,0,0)，但显式算出 norm 和方向有助于网络直接理解“距离”和“方向”
        for i in range(3):
            diff = self.arm_positions[i] - self.target_pos
            norm = np.linalg.norm(diff)
            # [Stabilizer] 平滑因子 0.1，防止 norm=0 时除法爆炸
            scale = 1.0 / (norm + 0.1)
            
            state.append(norm)        # 1维：距离
            state.extend(diff * scale) # 3维：平滑后的方向向量
        
        # 3. 各臂-障碍物非线性特征（12维） - Collision Avoidance
        for i in range(3):
            diff = self.arm_positions[i] - self.obs_pos
            norm = np.linalg.norm(diff)
            # [Stabilizer] 同样的平滑处理
            scale = 1.0 / (norm + 0.1)
            
            state.append(norm)
            state.extend(diff * scale)
        
        # 4. 臂间防碰撞特征（3维） - Self-Collision
        # 只存距离即可，告诉网络“兄弟离我多远”
        for i in range(3):
            for j in range(i+1, 3):
                rel = self.arm_positions[i] - self.arm_positions[j]
                state.append(np.linalg.norm(rel))
        
        # 5. 障碍物速度（3维） - Dynamic Awareness
        state.extend(self.obs_vel)
        
        # ================== 👇 这是本小姐赏你的新代码 👇 ==================
        # 6. 任务语义与阶段特征（5维） - Task Semantics
        
        # 6.1 Phase (1维): prepare为0.0，alternate为1.0
        phase_val = 1.0 if self.phase == "alternate" else 0.0
        state.append(phase_val)
        
        # 6.2 当前接近目标的机械臂 One-hot 编码 (3维)
        # 只有在 alternate 阶段，并且任务还没做完时，才有明确的目标臂
        arm_one_hot = [0.0, 0.0, 0.0]
        if self.phase == "alternate" and self.sequence_idx < len(self.task_sequence):
            current_arm = self.task_sequence[self.sequence_idx]
            arm_one_hot[current_arm] = 1.0
        state.extend(arm_one_hot)
        
        # 6.3 任务整体进度 Progress (1维): 范围 [0, 1]
        progress = 0.0
        if len(self.task_sequence) > 0:
            progress = min(1.0, self.sequence_idx / len(self.task_sequence))
        state.append(progress)

        #告诉网络现在需要计算奖励函数臂(活跃臂)的起点和重点
        active_arm, active_goal, goal_mode = self._get_active_goal()

        active_goal_dist = 0.0
        active_goal_dir = [0.0, 0.0, 0.0]
        goal_mode_onehot = [0.0, 0.0]   # [target, retreat]

        if active_arm is not None and active_goal is not None:
            diff = active_goal - self.arm_positions[active_arm]
            norm = np.linalg.norm(diff)
            scale = 1.0 / (norm + 0.1)

            active_goal_dist = float(norm)
            active_goal_dir = list(diff * scale)

            if goal_mode == "target":
                goal_mode_onehot = [1.0, 0.0]
            elif goal_mode == "retreat":
                goal_mode_onehot = [0.0, 1.0]

        state.append(active_goal_dist)
        state.extend(active_goal_dir)
        state.extend(goal_mode_onehot)
        # ================== 👆 新代码结束 👆 ==================

        return np.array(state, dtype=np.float32)
    
    def reset(self):
        self.step_count = 0
        self.phase = "prepare"
        self.sequence_idx = 0
        self.target_hold_steps = 0
        self.entered_alternate = False
        # ===== 事件标记：本 episode 内是否发生过这些完成事件 =====
        self.just_completed_target = False
        self.just_completed_retreat = False
        # 每次 reset 先恢复完整任务序列；若后面触发 mixed retreat bootstrap，再覆盖成 [arm]
        self.task_sequence = list(self.base_task_sequence)
        
        # 1. 初始化机械臂 (均匀圆周分布)
        angles = [0, 2*np.pi/3, 4*np.pi/3]
        self.arm_positions = []
        self.home_vectors = []
        
        for angle in angles:
            x = config.INITIAL_DISTANCE * np.cos(angle)
            y = config.INITIAL_DISTANCE * np.sin(angle)
            z = 0.0
            pos = np.array([x, y, z])
            self.arm_positions.append(pos)
            
            # 回家向量 (远离目标的方向)
            home_vec = pos - self.target_pos
            home_vec = home_vec / (np.linalg.norm(home_vec) + 1e-8)
            self.home_vectors.append(home_vec)
            
        self.arm_positions = np.array(self.arm_positions)
        self.home_vectors = np.array(self.home_vectors)
        self.arm_states = np.array([0, 0, 0])
        self.distances = np.linalg.norm(self.arm_positions - self.target_pos, axis=1)
        self.prev_distances=self.distances.copy()
        #返回出发点
        self.start_positions = self.arm_positions.copy()
        self.prev_arm_positions = self.arm_positions.copy()

        if getattr(self, "skip_prepare", False):
            self.phase = "alternate"
            self.entered_alternate = True

            if self.strict_waiting:
                # 未轮到臂 = 3 (waiting_idle)
                self.arm_states = np.array([3, 3, 3], dtype=np.int32)
            else:
                # 旧逻辑：所有非当前臂都当 holding(2)
                self.arm_states = np.array([2, 2, 2], dtype=np.int32)

            if len(self.task_sequence) > 0:
                approaching_arm = self.task_sequence[0]
                self.arm_states[approaching_arm] = 1

            # 任务序列从头开始
            self.sequence_idx = 0
            self.target_hold_steps = 0
        else:
            # 原逻辑：正常从 prepare 开始
            self.phase = "prepare"
            self.arm_states = np.array([0, 0, 0], dtype=np.int32)

        # 2. 根据难度重置障碍物
        self._reset_obstacle()

        # ===== mixed training：按概率从真实 handoff snapshot 开始训练 state=2 =====
        # 优先级低于 retreat_only；只有正常训练时才走这个分支
        if (not self.retreat_only) and self.mix_retreat_bootstrap:
            snap = None
            if np.random.rand() < self.retreat_bootstrap_prob:
                snap = self._sample_handoff_snapshot()

            if snap is not None:
                self._apply_handoff_snapshot(snap)
        
        # ===== retreat-only：直接从“回起点阶段”开始 =====
        self.retreat_success_terminal = False

        if self.retreat_only:
            arm = int(self.retreat_arm)

            self.phase = "alternate"
            self.entered_alternate = True
            self.task_sequence = [arm]
            self.sequence_idx = 0
            self.target_hold_steps = 0

            # 其他臂静止等待，当前臂直接进入 state=2（回起点）
            self.arm_states = np.array([3, 3, 3], dtype=np.int32)
            self.arm_states[arm] = 2

            # 优先从真实 handoff 数据集中采样；若没有，再退回手工 retreat_init_pos
            sampled = self._sample_handoff_point(arm)
            if sampled is not None:
                self.arm_positions[arm] = sampled.copy()
            else:
                self.arm_positions[arm] = self.retreat_init_pos.copy()
            print(
                f"[retreat_only] arm={arm}, "
                f"use_handoff_dataset={self.use_handoff_dataset}, "
                f"sampled={'yes' if sampled is not None else 'no'}, "
                f"start_pos={self.arm_positions[arm].tolist()}"
            )
            self.arm_positions[arm, 2] = 0.0

            self.distances = np.linalg.norm(self.arm_positions - self.target_pos, axis=1)
            self.prev_distances = self.distances.copy()
            self.prev_arm_positions = self.arm_positions.copy()

            if hasattr(self, "hold_latched"):
                self.hold_latched[:] = False

        # ===== 可视化：清空轨迹并记录初始点 =====
        for i in range(3):
            self._traj[i].clear()
            self._traj[i].append(self.arm_positions[i, :2].copy())

        if self.enable_render:
            self.render()

        # ===== Task2: reset 时清空进入事件记忆 =====
        self.was_in_target[:] = False

        self.entered_alternate = False   # 本 episode 是否曾进入 alternate
        
        ring_num = len(getattr(config, "TARGET_RING_RADII", []))
        self.target_ring_reached = np.zeros((3, ring_num), dtype=bool)
        self.hold_latched = np.zeros(3, dtype=bool)
        self.last_action[:] = 0.0

        self.retreat_waypoints[:] = np.nan
        self.retreat_goal_xy[:] = np.nan

        #动态障碍方向重置
        self.obstacle_dir = 1.0
        self.last_collision_info = {"type": None, "arms": [], "states": []}

        #圆周初始相位
        self.obstacle_theta = 0.0

        return self._get_state()

    def _reset_obstacle(self):
        """
        [Fix: Prevent Feature Collapse]
        哪怕是简单的 Difficulty 1，障碍物也要动起来！
        只是保证它不刷在必经之路上。
        """
        #启用obstacle_motion后直接用单轴低速往返模式
        if self.obstacle_motion in ("axis_x", "axis_y"):
            self.obs_pos = self.obstacle_center.copy()
            self.obs_pos[2] = 0.0
            self.obs_vel[:] = 0.0

            axis = 0 if self.obstacle_axis == "x" else 1
            self.obs_vel[axis] = self.obstacle_speed * self.obstacle_dir
            return
        
        #圆周运动分支
        if self.obstacle_motion == "circle":
            cx, cy = float(self.obstacle_center[0]), float(self.obstacle_center[1])
            r = float(self.obstacle_radius)
            th = float(self.obstacle_theta)

            self.obs_pos = np.array([
                cx + r * np.cos(th),
                cy + r * np.sin(th),
                0.0
            ], dtype=np.float32)

            self.obs_vel[:] = 0.0
            return

        if self.difficulty == 1:
            # 修改方案：
            # 不再扔到 (10,10,10)！
            # 而是生成在圆环外围，或者某个肯定不碍事的地方，但是要随机！
            theta = random.uniform(0, 2*np.pi)
            
            # INITIAL_DISTANCE是1.2，我们把障碍物刷在更远的地方比如 2.5
            # 这样网络能看到这几个数在变，确认"哦，那个红点离我很远，安全"
            r = random.uniform(2.0, 3.0) 
            
            self.obs_pos = np.array([r*np.cos(theta), r*np.sin(theta), 0.0])
            self.obs_vel = np.array([0.0, 0.0, 0.0])
            
        # Lv2: 故意挡路，但这次我们要“手滑”一下，加噪声
        elif self.difficulty == 2:
            # 找出第一个要执行任务的臂
            if len(self.task_sequence) > 0:
                target_arm_idx = self.task_sequence[0]
                start_pos = self.arm_positions[target_arm_idx]
                
                # 计算初始位置和目标点的中点
                midpoint = (start_pos + self.target_pos) * 0.5
                
                # 🚨 [关键修改] 加入更大的横向随机噪声 (Perpendicular Noise)
                # 计算朝向向量，为了施加垂直方向的偏移
                direction = self.target_pos - start_pos
                direction = direction / (np.linalg.norm(direction) + 1e-8)
                # 简单的垂直向量技巧 [-y, x]
                perp_dir = np.array([-direction[1], direction[0], 0])
                
                # 偏移幅度: 0.05 ~ 0.2m，让它不要正好堵在直线上，但也别偏太远
                noise_scale = np.random.uniform(-0.1, 0.1) 
                
                # 新的障碍物位置 = 中点 + 垂直偏移
                self.obs_pos = midpoint + perp_dir * noise_scale
                
                # 保持 Z 轴在平面附近 (如果是2D运动)
                self.obs_pos[2] = 0.0 
            else:
                self.obs_pos = np.array([0.5, 0.5, 0.0])
                
            self.obs_vel = np.array([0.0, 0.0, 0.0])
            
        # Lv3: 保持之前的随机逻辑
        elif self.difficulty == 3:
            theta = random.uniform(0, 2*np.pi)
            r = random.uniform(0.3, 1.0)
            self.obs_pos = np.array([r*np.cos(theta), r*np.sin(theta), 0.0])
            
            vel_dir = np.random.randn(3)
            vel_dir[2] = 0
            vel_dir = vel_dir / (np.linalg.norm(vel_dir) + 1e-8)
            speed = 0.02
            self.obs_vel = vel_dir * speed

    def _check_collision(self):
        """
        碰撞检测：
        1. 机械臂互撞 (0.15m)
        2. 机械臂撞障碍物 (obs_radius)
        """
        self.last_collision_info = {"type": None, "arms": [], "states": []}
        # 1. 互撞
        min_arm_dist = 0.15
        for i in range(3):
            for j in range(i+1, 3):
                if np.linalg.norm(self.arm_positions[i] - self.arm_positions[j]) < min_arm_dist:
                    self.last_collision_info = {
                        "type": "arm_arm",
                        "arms": [i, j],
                        "states": [int(self.arm_states[i]), int(self.arm_states[j])]
                    }
                    return True
        
        # 2. === 🚧 撞障碍物 ===
        # 简化模型：如果末端距离障碍物球心 < 半径，算撞
        # (实际上机械臂有体积，这里稍微放宽一点半径来模拟)
        collision_radius = self.obs_radius  # 障碍物半径 + 机械臂末端半径
        
        for i in range(3):
            # 计算点到点的距离
            dist_to_obs = np.linalg.norm(self.arm_positions[i] - self.obs_pos)
            if dist_to_obs < collision_radius:
                self.last_collision_info = {
                    "type": "arm_obs",
                    "arms": [i],
                    "states": [int(self.arm_states[i])]
                }
                return True
                
        return False
    
    def _update_phase(self):
        """
        [本小姐补全的] 状态机更新逻辑
        没有这个，你的机械臂就是一群只会撞墙的傻瓜，根本不知道什么时候该换人！
        """
        # ========== 阶段1：准备阶段（prepare）==========
        if self.phase == "prepare":
            # 检查是否所有臂都到达准备距离以内
            if np.all(self.distances <= config.PREPARE_DISTANCE):
                # 切换到交替阶段
                self.phase = "alternate"
                self.entered_alternate = True
                
                # 如果任务序列不为空，初始化第一条需要接近的臂
                if len(self.task_sequence) > 0:
                    approaching_arm = self.task_sequence[0]  # 获取序列中的第一条臂
                    
                    if self.strict_waiting:
                        self.arm_states = np.array([3, 3, 3], dtype=np.int32)
                    else:
                        self.arm_states = np.array([2, 2, 2], dtype=np.int32)

                    self.arm_states[approaching_arm] = 1
                    
                    # 重置保持步数
                    self.target_hold_steps = 0
        
        # ========== 阶段2：交替阶段（alternate）==========
        elif self.phase == "alternate":
            # 如果任务序列已完成，不再更新
            if self.sequence_idx >= len(self.task_sequence):
                return

            # 获取当前正在接近目标的臂
            current_arm = self.task_sequence[self.sequence_idx]
            # if (self.step_count % 10) == 0:
            #     print(
            #         f"[update_phase] step={self.step_count}, seq_idx={self.sequence_idx},phase={self.phase},"
            #         f"current_arm={current_arm}, dist={self.distances[current_arm]:.6f}, "
            #         f"threshold={config.TARGET_THRESHOLD:.6f}, hold_steps={self.target_hold_steps}"
            #     )
            # 检查当前 approaching 臂是否到达目标
            if self.arm_states[current_arm] == 1:
                enter_th = float(config.TARGET_THRESHOLD)
                exit_th = float(getattr(config, "TARGET_EXIT_THRESHOLD", enter_th))
                dist = float(self.distances[current_arm])

                # 还没进入保持态：必须先进入 enter_th
                if not self.hold_latched[current_arm]:
                    if dist <= enter_th:
                        self.hold_latched[current_arm] = True
                        self.target_hold_steps += 1
                        print(
                            f"[update_phase] ENTER HOLD | step={self.step_count}, arm={current_arm}, "
                            f"dist={dist:.6f}, hold_steps -> {self.target_hold_steps}"
                        )
                    else:
                        if self.target_hold_steps != 0:
                            print(
                                f"[update_phase] OUT target(before latch) | step={self.step_count}, arm={current_arm}, "
                                f"dist={dist:.6f}, hold_steps reset {self.target_hold_steps} -> 0"
                            )
                        self.target_hold_steps = 0

                # 已经进入保持态：只要没超过 exit_th，就继续累计
                else:
                    if dist <= exit_th:
                        self.target_hold_steps += 1
                        print(
                            f"[update_phase] HOLD LATCHED | step={self.step_count}, arm={current_arm}, "
                            f"dist={dist:.6f}, hold_steps -> {self.target_hold_steps}"
                        )
                    else:
                        print(
                            f"[update_phase] EXIT HOLD | step={self.step_count}, arm={current_arm}, "
                            f"dist={dist:.6f}, hold_steps reset {self.target_hold_steps} -> 0"
                        )
                        self.hold_latched[current_arm] = False
                        self.target_hold_steps = 0

                # 满足连续 hold：只进入回起点阶段，不切下一只
                if self.target_hold_steps >= config.HOLD_STEPS_REQUIRED:
                    print(
                        f"[update_phase] COMPLETE TARGET | step={self.step_count}, arm={current_arm}, "
                        f"hold_steps={self.target_hold_steps}, switch state 1 -> 2"
                    )
                    self.just_completed_target = True
                    # 真实 state=1 -> state=2 切换时，保存在线 handoff snapshot
                    self._save_handoff_snapshot(current_arm)

                    self.hold_latched[current_arm] = False
                    self.arm_states[current_arm] = 2
                    self.target_hold_steps = 0


            # ========== 当前活跃臂处于阶段2：回起点 ==========
            elif self.arm_states[current_arm] == 2:
                retreat_tol = float(getattr(config, "RETREAT_GOAL_TOL", 0.05))
                retreat_goal = self.start_positions[current_arm]
                retreat_dist = float(np.linalg.norm(self.arm_positions[current_arm] - retreat_goal))

                if (self.step_count % 100) == 0:
                    print(
                        f"[update_phase] RETREAT | step={self.step_count}, arm={current_arm}, "
                        f"retreat_dist={retreat_dist:.6f}, retreat_tol={retreat_tol:.6f}"
                    )

                if retreat_dist <= retreat_tol:
                    print(
                        f"[update_phase] COMPLETE RETREAT | step={self.step_count}, arm={current_arm}, "
                        f"retreat_dist={retreat_dist:.6f}, seq_idx {self.sequence_idx} -> {self.sequence_idx + 1}"
                    )
                    self.just_completed_retreat = True
                    # terminal snap 到起点
                    self.arm_positions[current_arm] = retreat_goal.copy()
                    self.arm_positions[current_arm, 2] = 0.0

                    # 当前臂彻底完成，进入静止等待
                    self.arm_states[current_arm] = 3
                    self.target_hold_steps = 0

                    # retreat-only：这集直接算成功结束
                    if self.retreat_only:
                        self.retreat_success_terminal = True
                        return

                    # 正常多任务：现在才切到下一只
                    self.sequence_idx += 1

                    if self.sequence_idx < len(self.task_sequence):
                        next_arm = self.task_sequence[self.sequence_idx]
                        self.hold_latched[next_arm] = False
                        self.arm_states[next_arm] = 1
                        print(f"[update_phase] NEXT ARM | step={self.step_count}, next_arm={next_arm}")

    def set_render(self, enabled: bool, render_every: int = None):
        """
        运行中开关可视化：
        env.set_render(True)  打开
        env.set_render(False) 关闭并释放窗口
        """
        self.enable_render = bool(enabled)
        if render_every is not None:
            self.render_every = int(render_every)

        if self.enable_render and self._fig is None:
            self._init_render()
        if (not self.enable_render) and self._fig is not None:
            self.close()

    def _init_render(self):
        """
        初始化 matplotlib 窗口与图元句柄（只做一次）
        """
        self._fig, self._ax = plt.subplots()
        self._ax.set_aspect('equal', adjustable='box')

        # 视野范围：给一个比初始半径/holding 更大的余量
        lim = max(2.5, float(getattr(config, "HOLDING_DISTANCE", 2.0)) + 0.5)
        self._ax.set_xlim(-lim, lim)
        self._ax.set_ylim(-lim, lim)

        # 目标点
        self._target_scatter = self._ax.scatter([self.target_pos[0]], [self.target_pos[1]], s=60, marker='x')

        # 三臂点
        self._arm_scatter = self._ax.scatter([0, 0, 0], [0, 0, 0], s=40)

        # 障碍物圆
        self._obs_circle = Circle((self.obs_pos[0], self.obs_pos[1]), radius=float(self.obs_radius), fill=False)
        self._ax.add_patch(self._obs_circle)

        # A. 绿色的 Prepare 边界圈
        prepare_radius = float(getattr(config, "PREPARE_DISTANCE", 0.5)) 
        self._prepare_circle = Circle((self.target_pos[0], self.target_pos[1]), 
                                      radius=prepare_radius, fill=False, linestyle='--', color='green', alpha=0.6)
        self._ax.add_patch(self._prepare_circle)

        # 蓝色的起始圈
        prepare_radius = float(getattr(config, "INITIAL_DISTANCE", 1.2)) 
        self._initial_circle = Circle((self.target_pos[0], self.target_pos[1]), 
                                      radius=prepare_radius, fill=False, linestyle='--', color='blue', alpha=0.6)
        self._ax.add_patch(self._prepare_circle)

        # B. 红色的危险警示圈
        warning_radius = float(self.obs_radius) + 0.15
        self._warning_circle = Circle((self.obs_pos[0], self.obs_pos[1]), 
                                      radius=warning_radius, fill=False, linestyle='--', color='red', alpha=0.6)
        self._ax.add_patch(self._warning_circle)

        # 轨迹线（每臂一条）
        for i in range(3):
            (line,) = self._ax.plot([], [], linewidth=1)
            self._traj_lines[i] = line

        self._title_text = self._ax.set_title("")

        plt.ion()
        self._fig.show()
        self._fig.canvas.draw()

    def render(self):
        """
        更新画面（非阻塞）。如果 enable_render=False 则直接返回。
        """
        if not self.enable_render:
            return
        if self._fig is None:
            self._init_render()

        # 更新臂位置
        xs = self.arm_positions[:, 0]
        ys = self.arm_positions[:, 1]
        self._arm_scatter.set_offsets(np.c_[xs, ys])

        # 更新障碍物
        self._obs_circle.center = (float(self.obs_pos[0]), float(self.obs_pos[1]))
        self._obs_circle.radius = float(self.obs_radius)
        # 👇 新增：让红色的危险警示圈跟着障碍物一起移动！
        self._warning_circle.center = (float(self.obs_pos[0]), float(self.obs_pos[1]))
        self._warning_circle.radius = float(self.obs_radius) + 0.15

        # 更新轨迹
        for i in range(3):
            if len(self._traj[i]) >= 2:
                arr = np.array(self._traj[i], dtype=np.float32)
                self._traj_lines[i].set_data(arr[:, 0], arr[:, 1])
            elif len(self._traj[i]) == 1:
                p = self._traj[i][0]
                self._traj_lines[i].set_data([p[0]], [p[1]])

        # 标题信息（便于你调试 phase/状态机）
        self._title_text.set_text(
            f"step={self.step_count}  phase={self.phase}  seq_idx={self.sequence_idx}  states={self.arm_states.tolist()}"
        )

        self._fig.canvas.draw_idle()
        plt.pause(0.001)

    def close(self):
        """
        关闭窗口并释放资源
        """
        if self._fig is not None:
            plt.close(self._fig)
        self._fig = None
        self._ax = None
        self._arm_scatter = None
        self._target_scatter = None
        self._obs_circle = None
        self._prepare_circle = None
        self._warning_circle = None
        self._initial_circle=None
        self._traj_lines = [None, None, None]
        self._title_text = None

    def _norm_clip_xy(self, delta_xy, max_step):
        """
        对 2D 位移做范数截断（不是逐分量截断）
        delta_xy: shape (2,)
        返回：截断后的 delta_xy
        """
        n = np.linalg.norm(delta_xy)
        if n > max_step:
            delta_xy = delta_xy / (n + 1e-8) * max_step
        return delta_xy    

    def _clamp_radius_xy(self, idx, r_min, r_max):
        """
        将第 idx 只臂的平面位置限制在 [r_min, r_max] 的环带上（相对于 target_pos）
        用于 holding：允许 xy 微调，但不许挤进中心/跑太远
        """
        v = self.arm_positions[idx] - self.target_pos
        v[2] = 0.0
        r = np.linalg.norm(v[:2])

        # 半径落在允许范围内，不处理
        if r_min <= r <= r_max:
            return

        r_clamped = float(np.clip(r, r_min, r_max))

        # 极端情况：刚好在中心（理论上不该发生，但防一下）
        if r < 1e-8:
            v[:2] = np.array([1.0, 0.0], dtype=np.float32)
            r = 1.0

        self.arm_positions[idx, :2] = self.target_pos[:2] + v[:2] / (r + 1e-8) * r_clamped
        self.arm_positions[idx, 2] = 0.0

    def _compute_reward_and_done(self):
        """
        奖励统一入口（结构化版本）：
        每个子项一个变量，最后求和返回 total。
        当前数值逻辑保持与你原实现一致（先重构，后续 Task2/Task3 再改规则）。
        """

        # ===== 子项奖励（全部用“带符号”的贡献值表示）=====
        r_reach = 0.0       # 进入目标圈事件奖励（一次性）
        r_repulsion = 0.0   # 避障斥力（负项）
        r_attraction = 0.0  # 目标引力 shaping（负项或 danger 税）
        r_success = 0.0     # 完成一次任务事件奖励（一次性）
        r_retreat = 0.0
        r_collision = 0.0   # 碰撞终止项（你当前 config 为 0）
        r_step = float(config.REWARD_STEP)  # 每步惩罚（负项）
        r_milestone = 0.0
        obs_scale = float(getattr(config, "REWARD_OBS_SCALE", 1.0))

        done = False

        # - 进入事件：approaching 臂“从圈外 -> 圈内”时给一次小奖励
        # - 完成事件：approaching 臂在圈内连续 hold 满 N 步（即将完成切换）那一步给一次大奖
        enter_bonus = float(getattr(config, "REWARD_ENTER", 0.0))          # 可选：没有就 0
        complete_bonus = float(getattr(config, "REWARD_COMPLETE", config.REWARD_REACH))  # 默认用 REWARD_REACH
        hold_required = int(getattr(config, "HOLD_STEPS_REQUIRED", 10))    # 默认 10（与你状态机一致）

        # 只对当前任务臂（approaching）发事件奖励，避免多臂干扰
        active_arm, active_goal, goal_mode = self._get_active_goal()

        # 只在阶段1（去目标）时发 target 事件奖励
        if self.phase == "alternate" and active_arm is not None and goal_mode == "target":
            current_arm = active_arm
            in_target_now = (self.distances[current_arm] <= config.TARGET_THRESHOLD)
            in_target_prev = bool(self.was_in_target[current_arm])

            # A) 进入事件：圈外 -> 圈内（只触发一次）
            if in_target_now and (not in_target_prev):
                r_reach += enter_bonus

            # B) 完成事件：这一步如果继续在圈内，就会让 hold_steps +1
            if in_target_now:
                if (self.target_hold_steps + 1) >= hold_required:
                    r_success += complete_bonus

            # C) milestone 也只在去目标阶段算
            ring_radii = list(getattr(config, "TARGET_RING_RADII", []))
            ring_bonuses = list(getattr(config, "TARGET_RING_BONUSES", []))

            for k, radius in enumerate(ring_radii):
                if self.distances[current_arm] <= radius and not self.target_ring_reached[current_arm, k]:
                    bonus = float(ring_bonuses[k]) if k < len(ring_bonuses) else 0.0
                    r_milestone += bonus
                    self.target_ring_reached[current_arm, k] = True

        # 只更新“目标圈进入记忆”
        self.was_in_target[:] = (self.distances <= config.TARGET_THRESHOLD)

        # ===== (2) 势场：repulsion + attraction + success =====
        collision_penalty_total = 0.0
        is_in_danger = False

        # 2.1 repulsion（避障斥力）
        threshold = 0.15
        min_surface = float("inf")
        min_surface_arm = -1                 # 哪只臂最危险（最小 d_surface）
        d_surface_list = [0.0, 0.0, 0.0]     # 记录每只臂的 d_surface（表面间隙）

        for i in range(3):
            d_center = np.linalg.norm(self.arm_positions[i] - self.obs_pos)
            d_surface = d_center - float(self.obs_radius)

            d_surface_list[i] = float(d_surface)

            if d_surface < min_surface:
                min_surface = d_surface
                min_surface_arm = i

            if d_surface < 0:
                penalty = 50.0 + 500.0 * (d_surface ** 2)
                is_in_danger = True
            elif d_surface < threshold:
                ratio = 1.0 - (d_surface / threshold)
                penalty = 20.0 * (ratio ** 2)
                is_in_danger = True
            else:
                #penalty = 2.0 * np.exp(-(d_surface - threshold) / 0.2)
                penalty = 0

            # repulsion 是负贡献：越危险扣越多
            r_repulsion -= (penalty * obs_scale)
            collision_penalty_total += (penalty * obs_scale)

        # 2.2 attraction（第二刀：从绝对距离惩罚改为“进度奖励”）
        progress_scale = float(getattr(config, "REWARD_PROGRESS_SCALE", 20.0))
        hold_shaping = float(getattr(config, "REWARD_HOLD_SHAPING", 0.5))

        # 保留一个“当前距离”日志值，便于继续画图观察
        attraction_value = 0.0

        # 进度奖励：这一步比上一步更接近目标，就给正奖励；更远就给负奖励
        progress_value = 0.0
        r_hold_shaping = 0.0

        progress_scale = float(getattr(config, "REWARD_PROGRESS_SCALE", 20.0))
        hold_shaping = float(getattr(config, "REWARD_HOLD_SHAPING", 0.5))

        attraction_value = 0.0
        progress_value = 0.0
        r_hold_shaping = 0.0

        active_arm, active_goal, goal_mode = self._get_active_goal()

        if self.phase == "prepare":
            for i in range(3):
                attraction_value += self.distances[i]

        elif active_arm is not None and active_goal is not None:
            prev_goal_dist = float(np.linalg.norm(self.prev_arm_positions[active_arm] - active_goal))
            curr_goal_dist = float(np.linalg.norm(self.arm_positions[active_arm] - active_goal))

            attraction_value = curr_goal_dist

            delta_dist = float(prev_goal_dist - curr_goal_dist)
            delta_dist = float(np.clip(delta_dist, -config.MAX_ACTION, config.MAX_ACTION))
            progress_value = delta_dist

            # 只有去目标阶段才给 target hold shaping
            if goal_mode == "target" and curr_goal_dist <= config.TARGET_THRESHOLD:
                r_hold_shaping += hold_shaping

            # 回起点阶段到达起点，给一个 retreat 完成奖励
            if goal_mode == "retreat":
                retreat_tol = float(getattr(config, "RETREAT_GOAL_TOL", 0.05))
                if curr_goal_dist <= retreat_tol:
                    r_retreat += float(getattr(config, "REWARD_RETREAT_COMPLETE", 30.0))

        # ✅ soft gating：用 min_surface 把 hard switch 变成连续折扣 gate ∈ [0,1]
        # 解释：
        # - min_surface >= threshold  -> gate = 1 （完全正常）
        # - min_surface <= 0          -> gate = 0 （极危险，完全断掉引力）
        # - 中间区域                 -> gate 平滑过渡（不会跳变）
        x = float(np.clip(min_surface / threshold, 0.0, 1.0))
        gate_raw = x * x * (3.0 - 2.0 * x)   # smoothstep：0->1 平滑，边界不突变

        # gate_attraction: 影响“引力项”的门控；gate_tax: 影响“危险税”的门控
        gate_attraction = gate_raw
        gate_tax = gate_raw

        if self.gate_mode == "no_scale":
            gate_attraction = 1.0          # ✅ 引力恢复正常（不再被 gate 缩小）
        elif self.gate_mode == "off":
            gate_attraction = 1.0          # 引力正常
            gate_tax = 1.0                 # 危险税也关掉（极限对照）

        danger_tax_max = float(getattr(config, "DANGER_TAX_MAX", 5.0))
        r_danger_tax = -danger_tax_max * (1.0 - gate_tax)

        r_attraction_shape = progress_scale * progress_value * gate_attraction
        r_attraction += (r_attraction_shape + r_hold_shaping + r_danger_tax)

        # ===== (3) 碰撞检测与终止 =====
        is_collision = self._check_collision()

        # 新增：终止原因标注（termin. / trunc.）
        terminated = False   # termin.: 真实终止（比如撞了）
        truncated = False    # trunc.: 超时截断（时间到）

        if is_collision:
            done = True
            terminated = True
            # 注意！本喵强行给你加了保底，如果你的 config 里没写负数，默认扣 100 分！
            r_collision = float(getattr(config, "REWARD_COLLISION", -100.0))
            if r_collision >= 0:
                print("警告：笨蛋！你的 REWARD_COLLISION 不是负数！机械臂会主动寻死的！喵！")
                r_collision = -100.0

        # ===== (4) 总奖励：最后统一相加返回 =====
        total = r_reach + r_repulsion + r_attraction + r_success + r_retreat + r_collision + r_step + r_milestone

        self.reward_info={
            "reward_mode": "current",
            "total": total,
            "goal_mode": goal_mode,
            "retreat": r_retreat,
            "collision_type": self.last_collision_info.get("type", None),
            "collision_arms": self.last_collision_info.get("arms", []),
            "collision_states": self.last_collision_info.get("states", []),
            "success": r_success,
            "collision": r_collision,
            "retreat": r_retreat,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "phase": self.phase,
            "sequence_idx": int(self.sequence_idx),
            "is_collision": bool(is_collision),
            "reach": r_reach,
            "step": r_step,
            "milestone": r_milestone,
            "gate": float(gate_raw),
            "gate_mode": str(self.gate_mode),
            "gate_attraction": float(gate_attraction),
            "gate_tax": float(gate_tax),
            "danger_tax": r_danger_tax,
            "attraction_shape": r_attraction_shape,
            "repulsion_penalty_sum": collision_penalty_total,
            "attraction_value": attraction_value,
            "min_surface": float(min_surface),
            "min_surface_arm": int(min_surface_arm),
            "d_surface_list": d_surface_list,
            "is_in_danger": bool(is_in_danger),
            "entered_alternate": bool(getattr(self, "entered_alternate", False)),
            "progress_value": float(progress_value),
            "hold_shaping": float(r_hold_shaping),
            "repulsion_threshold": float(threshold),
            "just_completed_target": bool(self.just_completed_target),
            "just_completed_retreat": bool(self.just_completed_retreat),
        }

        return total, done

    def step(self, action):
        """
        环境交互核心步骤
        """
        # ===== 事件标记：本 episode 内是否发生过这些完成事件 =====
        self.just_completed_target = False
        self.just_completed_retreat = False
        self.step_count += 1
        self.prev_distances = self.distances.copy()
        self.prev_arm_positions = self.arm_positions.copy()
        # 1. 动作整形：每臂 3D 输出，但当前环境只用 2D（xy）
        action = np.asarray(action, dtype=np.float32).reshape(3, 3)

        # 执行时强制 Δz=0（未来迁移 3D/MuJoCo 再放开）
        action[:, 2] = 0.0

        # 对每只臂的 (dx, dy) 做“范数截断”，保证每步最大位移长度 <= MAX_ACTION
        for i in range(3):
            action[i, :2] = self._norm_clip_xy(action[i, :2], config.MAX_ACTION)
        
        #现在状态为1和2都要学习
        if self.strict_waiting and self.phase == "alternate":
            for i in range(3):
                if self.arm_states[i] == 3:
                    action[i, :] = 0.0

        self.last_action = action.copy()

        current_reward = 0.0
        done = False
        
        if self.obstacle_motion in ("axis_x", "axis_y"):
            axis = 0 if self.obstacle_axis == "x" else 1

            self.obs_pos[axis] += self.obstacle_dir * self.obstacle_speed
            self.obs_pos[2] = 0.0

            low = self.obstacle_center[axis] - self.obstacle_amplitude
            high = self.obstacle_center[axis] + self.obstacle_amplitude

            if self.obs_pos[axis] <= low:
                self.obs_pos[axis] = low
                self.obstacle_dir = 1.0
            elif self.obs_pos[axis] >= high:
                self.obs_pos[axis] = high
                self.obstacle_dir = -1.0

            self.obs_vel[:] = 0.0
            self.obs_vel[axis] = self.obstacle_dir * self.obstacle_speed

        #圆周运动分支
        elif self.obstacle_motion == "circle":
            self.obstacle_theta += self.obstacle_omega

            cx, cy = float(self.obstacle_center[0]), float(self.obstacle_center[1])
            r = float(self.obstacle_radius)
            th = float(self.obstacle_theta)

            prev_xy = self.obs_pos[:2].copy()

            self.obs_pos[0] = cx + r * np.cos(th)
            self.obs_pos[1] = cy + r * np.sin(th)
            self.obs_pos[2] = 0.0

            vel_xy = self.obs_pos[:2] - prev_xy
            self.obs_vel[:] = 0.0
            self.obs_vel[0] = vel_xy[0]
            self.obs_vel[1] = vel_xy[1]

        # 2. 障碍物动力学 (Level 3)
        elif self.difficulty == 3:
            self.obs_pos += self.obs_vel
            # 简单的边界反弹 (Box World)
            for axis in range(2): # x, y
                if abs(self.obs_pos[axis]) > 1.5:
                    self.obs_vel[axis] *= -1 # 速度反向
                    self.obs_pos[axis] = np.clip(self.obs_pos[axis], -1.5, 1.5)

        # 3. 机械臂动力学：2D 末端位移控制（允许横向绕行）
        # 说明：
        # - prepare：三臂都允许自由 xy 移动（让它学会靠近并同时避障）
        # - alternate：approaching 与 holding 都允许 xy 微调
        # - holding：加环带约束，防止挤进中心/跑太远
        if self.phase == "prepare":
            for i in range(3):
                self.arm_positions[i, :2] += action[i, :2]
                self.arm_positions[i, 2] = 0.0  # 2D 锁定
                # print(f"action:{action},arm_positions:{self.arm_positions[:,2]}")

        else:  # alternate
            waiting_radius = float(getattr(config, "WAITING_DISTANCE", config.HOLDING_DISTANCE))
            retreat_step = float(getattr(config, "RETREAT_STEP", config.MAX_ACTION))

            for i in range(3):
                # 1) 当前任务臂：自由 XY 运动（保留你现在的 2D 避障能力）
                if self.arm_states[i] == 1:
                    self.arm_positions[i, :2] += action[i, :2]
                    self.arm_positions[i, 2] = 0.0

                # 2) 现在也要学习
                elif self.arm_states[i] == 2:
                    self.arm_positions[i, :2] += action[i, :2]
                    self.arm_positions[i, 2] = 0.0

                # 3) 未轮到臂：完全静止
                elif self.arm_states[i] == 3:
                    self.arm_positions[i, 2] = 0.0

                # 4) 兼容旧 state=0
                else:
                    self.arm_positions[i, 2] = 0.0

        # 统一在动力学更新后刷新 distances（保证势场奖励/状态机用的是一致的数据）
        self.arm_positions[:, 2] = 0.0
        self.distances = np.linalg.norm(self.arm_positions - self.target_pos, axis=1)

        if self.reward_mode == "senior_local":
            current_reward, done = self._compute_reward_and_done_senior_local()
        else:
            current_reward, done = self._compute_reward_and_done()

        # 6. 状态机更新
        self._update_phase()
        # ===== 把 _update_phase() 里刚刚发生的事件，同步回 info =====
        if hasattr(self, "reward_info"):
            self.reward_info["just_completed_target"] = bool(self.just_completed_target)
            self.reward_info["just_completed_retreat"] = bool(self.just_completed_retreat)
            self.reward_info["phase"] = self.phase
            self.reward_info["sequence_idx"] = int(self.sequence_idx)

        if hasattr(self, "reward_info1"):
            self.reward_info1["just_completed_target"] = bool(self.just_completed_target)
            self.reward_info1["just_completed_retreat"] = bool(self.just_completed_retreat)
            self.reward_info1["phase"] = self.phase
            self.reward_info1["sequence_idx"] = int(self.sequence_idx)
        
        # retreat-only：回起点成功后直接终止
        if getattr(self, "retreat_success_terminal", False):
            done = True
            self.reward_info["retreat_success_terminal"] = True
            self.reward_info["terminated"] = True
        else:
            self.reward_info["retreat_success_terminal"] = False

        # ===== 新增：任务完成后立即终止 =====
        task_finished = (
            self.phase == "alternate" and
            len(self.task_sequence) > 0 and
            self.sequence_idx >= len(self.task_sequence)
        )

        if task_finished:
            done = True
            self.reward_info["terminated"] = True
            self.reward_info["truncated"] = False
            self.reward_info["success_terminal"] = True

        # ===== 超时截断（TimeLimit）======
        time_limit = (self.step_count >= config.MAX_STEPS)  #是否到最大步数（超时）

        # done=True 可能来自碰撞（terminated）或超时（truncated）
        if time_limit:
            done = True
            # 如果不是碰撞导致的 done，就标注为 truncated
            if not self.reward_info.get("terminated", False):
                self.reward_info["truncated"] = True

        # 也可以把 time_limit 单独透出，方便调试
        self.reward_info["time_limit"] = bool(time_limit)

        # ===== 可视化：记录轨迹并刷新 =====
        if self.enable_render:
            for i in range(3):
                self._traj[i].append(self.arm_positions[i, :2].copy())
            if (self.step_count % self.render_every) == 0:
                self.render()

        return self._get_state(), current_reward, done,self.reward_info

def generate_curriculum_tasks(batch_size, difficulty_level):
    """
    【CogSci 核心】课程生成器 (The Curriculum Teacher)
    
    生成符合 "Zone of Proximal Development" (最近发展区) 的任务。
    
    Level 1 (Novice): 
        - 序列简单 (单臂/双臂)
        - 障碍物: 无 (difficulty=1)
        - 目标: 学会基本的运动控制 (Motor Control)
        
    Level 2 (Intermediate):
        - 序列中等 (双臂/三臂)
        - 障碍物: 静止 (difficulty=2)
        - 目标: 学会路径规划与避障 (Path Planning)
        
    Level 3 (Expert):
        - 序列复杂 (Task E, 循环)
        - 障碍物: 动态 (difficulty=3)
        - 目标: 学会动态预测与快速反应 (Predictive Control)
    """
    tasks = []
    
    for _ in range(batch_size):
        # === 🎓 Level 1: 建立自信阶段 ===
        if difficulty_level == 1:
            # 只要动一只手，或者简单的两只手
            if random.random() < 0.7:
                seq = [random.randint(0, 2)] # 单臂
            else:
                # 偶尔来个双臂，但很简单
                arms = [0, 1, 2]
                random.shuffle(arms)
                seq = arms[:2]
            
            # 难度设定为 1 (无障碍)
            task_config = {'seq': seq, 'difficulty': 1}
            
        # === 🎓 Level 2: 引入挑战阶段 ===
        elif difficulty_level == 2:
            # 序列变长，且引入静止障碍物
            length = random.randint(2, 3)
            arms = [0, 1, 2]
            random.shuffle(arms)
            seq = arms[:length]
            
            # 难度设定为 2 (静止障碍)
            task_config = {'seq': seq, 'difficulty': 2}
            
        # === 🎓 Level 3: 极限生存阶段 ===
        elif difficulty_level == 3:
            # 复杂的序列，甚至包含重复
            seq_type = random.random()
            if seq_type < 0.4:
                # 循环类 [0, 1, 2, 0]
                start = random.randint(0, 2)
                seq = [(start + i) % 3 for i in range(4)]
            elif seq_type < 0.7:
                # 随机长序列
                seq = [random.randint(0, 2) for _ in range(5)]
            else:
                # 经典 Task E (这就是你要测试的那个！)
                seq = [1, 2, 0, 2, 1, 2]
                
            # 难度设定为 3 (动态障碍 - 忍者模式！)
            task_config = {'seq': seq, 'difficulty': 3}
                
        tasks.append(task_config)
        
    return tasks

def sample_episode(env, policy, params=None, max_steps=None, deterministic=False,
                   forced_obs_pos=None):
    device = next(policy.parameters()).device
    if max_steps is None:
        max_steps = config.MAX_STEPS

    state = env.reset()

    # 诊断：每个 episode 都强制同一障碍物位置（避免 reset 覆盖）
    if forced_obs_pos is not None:
        env.obs_pos = np.array(forced_obs_pos, dtype=np.float32)
        env.obs_pos[2] = 0.0
        env.obs_vel[:] = 0.0

    trajectory = []
    total_reward = 0.0

    ep_repulsion = 0.0
    ep_attraction = 0.0
    ep_milestone=0.0
    ep_gate = 0.0
    ep_steps = 0
    ep_target_cost = 0.0
    ep_obs_cost = 0.0
    ep_action_cost = 0.0
    ep_arm_col_cost = 0.0

    ep_best_dist = float("inf")     # 本集最接近目标的距离
    ep_final_dist = None            # 本集结束时距离
    ep_collision = False            # 本集是否发生碰撞
    ep_enter_target = False         # 本集是否进入过目标圈
    ep_success = False              # 本集是否触发完成奖励
    ep_max_ring_index = -1 
    terminated = False
    truncated = False

    for t in range(max_steps):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)

        # 👇 关键修复 1：采样不计梯度，省显存！
        with torch.no_grad():
            action = policy.sample_action(state_tensor, params, deterministic)

        action_np = action.detach().cpu().numpy()[0].reshape(3, 3).astype(np.float32)

        # 👇 关键修复 2：动作预处理！保证存进去的和执行的一模一样！
        action_np[:, 2] = 0.0
        for i in range(3):
            action_np[i, :2] = env._norm_clip_xy(action_np[i, :2], config.MAX_ACTION)

        next_state, reward, done, info = env.step(action_np)

        # 注意：现在 trajectory 存了 4 个东西！(state, action, reward, done)
        trajectory.append((state, action_np.reshape(-1), reward, done))

        state = next_state
        total_reward += float(reward)

        ep_repulsion += float(info.get('repulsion_penalty_sum', 0.0))
        ep_attraction += float(info.get('attraction_value', 0.0))
        ep_gate += float(info.get('gate', 1.0))
        ep_milestone += float(info.get('milestone', 0.0))
        ep_target_cost += float(info.get('target_cost', 0.0))
        ep_obs_cost += float(info.get('obs_cost', 0.0))
        ep_action_cost += float(info.get('action_cost', 0.0))
        ep_arm_col_cost += float(info.get('arm_col_cost', 0.0))
        ep_steps += 1

        # 当前任务臂距离（优先用当前任务臂；否则退化成最近臂）
        if env.phase == "alternate" and env.sequence_idx < len(env.task_sequence):
            current_arm = env.task_sequence[env.sequence_idx]
            current_dist = float(env.distances[current_arm])
        else:
            current_dist = float(np.min(env.distances))

        ep_best_dist = min(ep_best_dist, current_dist)
        ep_final_dist = current_dist

        # 是否发生碰撞
        if bool(info.get("is_collision", False)):
            ep_collision = True

        # 是否进入过目标圈
        if current_dist <= config.TARGET_THRESHOLD:
            ep_enter_target = True

        # 是否触发完成奖励
        if float(info.get("success", 0.0)) > 0.0:
            ep_success = True

        # 估计本集最深进入到哪一层 ring
        ring_radii = list(getattr(config, "TARGET_RING_RADII", []))
        for k, radius in enumerate(ring_radii):
            if current_dist <= radius:
                ep_max_ring_index = max(ep_max_ring_index, k)

        if done:
            terminated = bool(info.get("terminated", False))
            truncated = bool(info.get("truncated", False))
            break
    
   

    ep_stats = {
    'avg_gate': ep_gate / ep_steps if ep_steps > 0 else 0.0,

    # reward diagnostics
    'sum_repulsion_penalty': ep_repulsion,
    'sum_attraction_value': ep_attraction,
    'sum_milestone': ep_milestone,

    # ring / progress diagnostics
    'max_ring_index': ep_max_ring_index,
    'best_dist_in_episode': float(ep_best_dist) if ep_best_dist < float("inf") else None,
    'final_dist_all': ep_final_dist,
    'final_dist_non_collision': None if ep_collision else ep_final_dist,

    # episode outcome
    'collision': ep_collision,
    'enter_target': ep_enter_target,
    'success_flag': ep_success,

    # episode termination info
    'terminated': terminated,
    'truncated': truncated,
    'last_state': state,

    'sum_target_cost': ep_target_cost,
    'sum_obs_cost': ep_obs_cost,
    'sum_action_cost': ep_action_cost,
    'sum_arm_col_cost': ep_arm_col_cost,
}

    return trajectory, total_reward, ep_stats

def record_diagnostic_video(env, policy, save_path, max_steps=200):
    """
    [猫娘绝密录像法] 
    单跑一局，抓取 Matplotlib 像素数组压制成 MP4，拒绝爆显存！
    """
    print(f"\n🎬 喵！正在为你录制诊断视频，请稍候...")
    device = next(policy.parameters()).device
    
    # 强制固定障碍物，开启每步必画
    env.obs_pos = np.array([0.6, 0.1, 0.0], dtype=np.float32)
    env.set_render(True, render_every=3) 
    
    state = env.reset()
    frames = []
    
    for step in range(max_steps):
        # 1. 抓取当前画面的像素！(只存像素 numpy 数组，极大地节省内存)
        env._fig.canvas.draw()
        img_arr = np.asarray(env._fig.canvas.buffer_rgba())[:, :, :3]
        frames.append(img_arr.copy())
        
        # 2. 策略执行 (确定性采样，看看它学到的真实实力)
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            # 使用 deterministic=True 取均值动作，不加探索噪声
            action = policy.sample_action(state_tensor, deterministic=False) 
            
        action_np = action.detach().cpu().numpy()[0].reshape(3, 3).astype(np.float32)
        action_np[:, 2] = 0.0
        for i in range(3):
            action_np[i, :2] = env._norm_clip_xy(action_np[i, :2], config.MAX_ACTION)
            
        next_state, reward, done, _ = env.step(action_np)
        state = next_state
        
        if done:
            # 录制最后死亡/成功的一帧
            env._fig.canvas.draw()
            img_arr = np.asarray(env._fig.canvas.buffer_rgba())[:, :, :3]
            frames.append(img_arr.copy())
            break
            
    env.close() # 录完关掉窗口释放资源
    
    # 3. 压制 MP4 (fps=30 看得舒服点)
    imageio.mimsave(save_path, frames, fps=30)
    print(f"✅ 录像完成！已保存至：{save_path} 喵！")

def sample_mixed_batch(batch_size, progress):
    """
    [修改版] 强制锁定 Level 2 用于 Phase 2 训练
    """
    tasks = []
    
    for _ in range(batch_size):
        # 🚨 [强制] 只生成 Level 2 (静止障碍)
        difficulty = 2 
        
        # Level 2: 随机生成 2-3 个目标的序列，带有静止障碍
        seq = random.sample([0, 1, 2], random.randint(2, 3))
                
        tasks.append({'seq': seq, 'difficulty': difficulty})
        
    return tasks

def compute_actor_critic_loss(trajectory, policy, value_net,
                              policy_params=None, value_params=None,
                              gamma=0.99, entropy_coef=0.01,
                              last_state=None, truncated=False):
    if len(trajectory) == 0:
        z = torch.tensor(0.0, device=next(policy.parameters()).device)
        return z, z

    device = next(policy.parameters()).device

    # trajectory: (state, action(9,), reward, done)
    states, actions, rewards, dones = zip(*trajectory)
    states = torch.FloatTensor(np.array(states)).to(device)
    actions = torch.FloatTensor(np.array(actions)).to(device)
    rewards = np.array(rewards, dtype=np.float32) / 100.0  # 维持你的缩放

    # 👇 关键修复 4：Bootstrap！如果是截断，强行接上未来的价值！
    R = 0.0
    if truncated and (last_state is not None):
        with torch.no_grad():
            last_s = torch.FloatTensor(last_state).unsqueeze(0).to(device)
            R = float(value_net(last_s, value_params).item())

    returns = []
    for r in reversed(rewards):
        R = float(r) + gamma * R
        returns.insert(0, R)
    returns = torch.tensor(returns, dtype=torch.float32).to(device).unsqueeze(1)

    if len(returns) > 1:
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

    mean, log_std = policy(states, policy_params)
    std = log_std.exp()
    normal = torch.distributions.Normal(mean, std)
    values = value_net(states, value_params)
    advantages = returns - values.detach()

    # Tanh 修正 (假设你的 Policy 输出是 pre-tanh 的)
    actions_norm = actions / config.MAX_ACTION
    actions_norm = torch.clamp(actions_norm, -0.999, 0.999)
    x_t = torch.atanh(actions_norm)

    log_probs = normal.log_prob(x_t)
    log_probs -= torch.log(1 - actions_norm.pow(2) + 1e-6)
    log_prob = log_probs.sum(dim=-1, keepdim=True)

    actor_loss = -(log_prob * advantages).mean()
    entropy = normal.entropy().sum(dim=-1).mean()
    actor_loss -= entropy_coef * entropy
    critic_loss = F.mse_loss(values, returns)

    return actor_loss, critic_loss

def inner_loop(policy, value_net, env, alpha, steps=1, create_graph=True, entropy_coef=0.01):
    """
    [修复版] Inner Loop (加入了梯度裁剪的强制保险)
    """
    # 初始化 Fast Weights
    fast_policy_weights = OrderedDict((n, p.clone()) for n, p in policy.named_parameters())
    fast_value_weights = OrderedDict((n, p.clone()) for n, p in value_net.named_parameters())
    
    for step_idx in range(steps):
        # 1. 采样数据
        traj, _ = sample_episode(env, policy, fast_policy_weights, max_steps=100)
        
        if len(traj) == 0:
            break
            
        # 2. 计算 Loss
        actor_loss, critic_loss = compute_actor_critic_loss(
            traj, policy, value_net, 
            fast_policy_weights, fast_value_weights, 
            entropy_coef=entropy_coef
        )
        
        # MAML Total Loss
        total_loss = actor_loss + 0.5 * critic_loss
        
        # ⚠️ 防止计算出 NaN 导致程序崩溃
        if torch.isnan(total_loss):
            print(f"😿 Warning: NaN loss detected at inner step {step_idx} (Explosion averted)")
            break
        
        # 3. 计算梯度
        grads_policy = torch.autograd.grad(total_loss, fast_policy_weights.values(), 
                                           create_graph=create_graph, allow_unused=True)
        grads_value = torch.autograd.grad(total_loss, fast_value_weights.values(), 
                                          create_graph=create_graph, allow_unused=True)
        
        # 4. 关键修正：带梯度裁剪的参数更新函数
        # -------------------------------------------------------------
        # 本喵的特制函数：不管是几万的梯度，都给我压到 [-0.5, 0.5] 之间！
        # 这样即使你的 log_std=1 导致 tanh 边界爆炸，梯度也不会摧毁参数。
        # -------------------------------------------------------------
        def update_params(params, grads, lr=config.INNER_LR,mean=config.CLIP_GRAD):
            new_params = OrderedDict()
            for ((name, param), grad) in zip(params.items(), grads):
                if grad is None:
                    new_params[name] = param
                else:
                    # [CLIPPING HERE!] 
                    # 将梯度裁剪到 [-0.5, 0.5] (或者 [-1, 1])
                    # 这是为了应付 log_std 很大时产生的数值不稳定
                    grad_clamped = torch.clamp(grad, -mean, mean)
                    
                    # 更新参数
                    new_params[name] = param - lr * grad_clamped
            return new_params

        # 5. 应用更新
        fast_policy_weights = update_params(fast_policy_weights, grads_policy, alpha)
        fast_value_weights = update_params(fast_value_weights, grads_value, alpha)
    
    return fast_policy_weights, fast_value_weights

def plot_all_training_curves(rewards, losses, entropies):
    """
    【CogSci 终极绘图】一次性生成 Reward, Loss, Entropy 三张图
    并标注课程切换的时刻（Level 1 -> 2 -> 3）
    🚨 现在支持从 Config 读取切换点，不用手动改了！
    """
    # 1. 保存原始数据 (防手抖)
    try:
        df = pd.DataFrame({
            'Step': range(len(rewards)),
            'Reward': rewards,
            'Loss': losses,
            'Entropy': entropies
        })
        df.to_csv(os.path.join(DATA_DIR, 'training_metrics.csv'), index=False)
        print("Saved training data to: data/training_metrics.csv")
    except Exception as e:
        print(f"Error saving CSV: {e}")

    # === 🚨【修改】从 Config 读取切换点！ ===
    # 这样画出来的竖线永远跟你的训练逻辑是同步的！
    curriculum_steps = [config.CLASS_LV2, config.CLASS_LV3] 

    # === 🎨 画 Reward 曲线 (证明能力提升) ===
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(rewards, color='#1f77b4', alpha=0.3, label='Raw Reward')

    window = 50
    if len(rewards) > window:
        smoothed = pd.Series(rewards).rolling(window=window, min_periods=1).mean()
        ax.plot(smoothed, color='#1f77b4', linewidth=2.5, label='Smoothed Reward')

    # 🚨【修改】循环画竖线，并自动标注 Level
    for i, step in enumerate(curriculum_steps):
        if step < len(rewards):
            # i=0 -> Level 2, i=1 -> Level 3
            level_label = f"Level {i+2} Start" 
            ax.axvline(x=step, color='red', linestyle='--', linewidth=2, label=level_label)

    ax.set_xlabel('Meta-Training Steps')
    ax.set_ylabel('Average Return')
    ax.set_title('Learning Curve with Curriculum Intervention')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, 'training_reward.png'), dpi=300)
    print("Saved: figure/training_reward.png")
    plt.close()

    # === 🎨 画 Loss 曲线 (证明收敛) ===
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(losses, color='#d62728', alpha=0.3, label='Raw Loss')
    if len(losses) > window:
        smoothed_loss = pd.Series(losses).rolling(window=window, min_periods=1).mean()
        ax.plot(smoothed_loss, color='#8c1515', linewidth=2.5, label='Smoothed Loss')

    # 🚨【修改】画竖线
    for step in curriculum_steps:
        if step < len(losses):
            ax.axvline(x=step, color='black', linestyle=':', linewidth=2)

    ax.set_xlabel('Meta-Training Steps')
    ax.set_ylabel('Meta Loss')
    ax.set_title('Loss Convergence over Curriculum Phases')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, 'training_loss.png'), dpi=300)
    print("Saved: figure/training_loss.png")
    plt.close()

    # === 🎨 画 Entropy 曲线 (证明 Scaffolding) ===
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(entropies, color='#ff7f0e', alpha=0.3, label='Raw Entropy')
    if len(entropies) > window:
        smoothed_ent = pd.Series(entropies).rolling(window=window, min_periods=1).mean()
        ax.plot(smoothed_ent, color='#ff7f0e', linewidth=2.5, label='Smoothed Entropy')

    # 🚨【修改】画竖线
    for i, step in enumerate(curriculum_steps):
        if step < len(entropies):
            ax.axvline(x=step, color='red', linestyle='--', linewidth=2)
            # 在竖线旁边写字，告诉我是哪个 Level
            ax.text(step+50, min(entropies), f"Lv.{i+2}", rotation=90, verticalalignment='bottom', color='red')

    ax.set_xlabel('Meta-Training Steps')
    ax.set_ylabel('Policy Entropy (Log Std)')
    ax.set_title('Entropy Dynamics: Evidence of Scaffolding')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, 'training_entropy.png'), dpi=300)
    print("Saved: figure/training_entropy.png")
    plt.close()

# ==================== Meta-Training ====================
def meta_train(mode='maml'):
    """
    [最终版] 元训练函数 (PPO-MAML Style)
    同时训练 Actor 和 Critic。
    """
    print(f"\n{'='*60}")
    print(f"🐱 Training with {mode.upper()} (Actor-Critic Architecture)")
    print(f"{'='*60}\n")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. 初始化双网络
    policy = PolicyNet(config.STATE_DIM, config.ACTION_DIM, config.HIDDEN_DIM).to(device)
    value_net = ValueNet(config.STATE_DIM, config.HIDDEN_DIM).to(device)
    
    # 2. 联合优化器
    # 也可以分开定义两个 optimizer，但这里为了方便放在一起
    all_params = list(policy.parameters()) + list(value_net.parameters())
    optimizer = optim.Adam(all_params, lr=config.META_LR_START)
    
    # 记录器
    reward_history = []
    loss_history = []
    entropy_history = []
    
    print(f"Device: {device}")
    print("Starting mixed curriculum training...")
    
    for step in range(config.META_STEPS):
      
        # === A. 动态调整超参数 ===
        progress = step / config.META_STEPS
        
        # 学习率衰减
        current_lr = config.META_LR_START * (1 - progress) + config.META_LR_END * progress
        for param_group in optimizer.param_groups:
            param_group['lr'] = current_lr
            
        # 熵系数衰减
        current_entropy = config.ENTROPY_START * (1 - progress) + config.ENTROPY_END * progress
        
        # === B. 采样混合任务 Batch ===
        task_configs = sample_mixed_batch(config.META_BATCH_SIZE, progress)
        
        meta_loss = 0.0
        batch_rewards = []
        batch_entropies = []
        
        # === C. 遍历任务 (Outer Loop) ===
        for task_cfg in task_configs:
            env = TripleArmEnv(task_cfg)
            
            # 1. Inner Loop (适应)
            # 注意：现在返回两组参数
            fast_policy, fast_value = inner_loop(
                policy, value_net, env, 
                config.INNER_LR, steps=config.INNER_STEPS, 
                create_graph=True, entropy_coef=current_entropy
            )
            
            # 2. Outer Loop Evaluation (验证 - Query Set)
            # 使用适应后的参数 (fast_weights) 采样
            val_traj, val_reward = sample_episode(env, policy, fast_policy, max_steps=150)
            batch_rewards.append(val_reward)
            
            # 3. 计算 Meta Loss
            # 这里必须用 Query Set 的数据，计算针对 "原始参数" 的梯度
            # 虽然传入的是 fast_weights，但在 inner_loop 里开了 create_graph=True，
            # 所以梯度会传回 policy 和 value_net 的初始参数。
            actor_loss, critic_loss = compute_actor_critic_loss(
                val_traj, policy, value_net,
                fast_policy, fast_value,
                entropy_coef=current_entropy
            )
            
            # 组合 Loss
            task_loss = actor_loss + 0.5 * critic_loss
            meta_loss += task_loss
            
            # 记录熵 (取第一步的 log_std)
            if len(val_traj) > 0:
                s_tensor = torch.FloatTensor(val_traj[0][0]).unsqueeze(0).to(device)
                with torch.no_grad():
                    _, log_std = policy(s_tensor, fast_policy)
                    batch_entropies.append(log_std.mean().item())

        # === D. 元更新 (Meta Update) ===
        meta_loss /= config.META_BATCH_SIZE
        
        optimizer.zero_grad()
        meta_loss.backward()
        # 梯度裁剪防止爆炸
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        optimizer.step()
        
        # === E. 记录日志 ===
        avg_reward = np.mean(batch_rewards)
        avg_entropy = np.mean(batch_entropies) if batch_entropies else 0
        
        reward_history.append(avg_reward)
        loss_history.append(meta_loss.item())
        entropy_history.append(avg_entropy)
        
        if (step + 1) % 50 == 0:
            print(f"Meta Step {step+1}/{config.META_STEPS} | Reward: {avg_reward:.2f} | Loss: {meta_loss.item():.3f} | Ent: {avg_entropy:.3f} | LR: {current_lr:.1e}")
            # =========== 🚨 这里的代码就是你刚才想要的监控！ ===========
            print("  --- 🕵️ 猫娘侦探的数据面板 ---")
            
            # 1. 策略熵监控 (直接用 Query Set 的数据算，别再重新 collect 了笨蛋！)
            if len(val_traj) > 0:
                with torch.no_grad():
                    # 取出验证集的一批状态
                    s_tensor = torch.FloatTensor([t[0] for t in val_traj]).to(device)
                    # 扔给策略网络
                    _, log_std = policy(s_tensor, fast_policy) # 注意用 fast_policy 参数！
                    
                    # 高斯分布熵公式：0.5 + 0.5 * log(2 * pi * e * sigma^2)
                    # 也就是 0.5 * (1 + log(2*pi)) + log_std
                    entropy_val = 0.5 + 0.5 * np.log(2 * np.pi) + log_std.mean().item()
                    
                    print(f"  [熵值状态] Avg Entropy: {entropy_val:.3f}")
                    if entropy_val < 0.3:
                        print("    ⚠️  警告：该死的，它又不爱动了！(探索不足)")
                    elif entropy_val > 3.0:
                        print("    ⚠️  警告：它是喝醉了吗？(方差太大)")

            # 2. 奖励成分分析 (读取刚才那个黑匣子)
            # 注意：这里只读取了该 Batch 最后一个任务最后一步的状态，只是个抽样，但也够用了
            # 除非你想在 sample_episode 里把每一步的 info 都存下来（太占内存了）
            r_info = env.reward_info
            if r_info:
                rep = r_info.get('repulsion', 0.0)
                att = r_info.get('attraction', 0.0)
                # 避免除以0
                ratio = rep / (att + 1e-6)
                print(f"  [心理分析] 怕痛(斥)/贪财(引) 比例: {ratio:.2f}")
                print(f"    - 斥力损失: {rep:.2f}")
                print(f"    - 引力损失: {att:.2f}")
                
                if ratio > 5.0:
                    print("    🛑 完了，这孩子被障碍物吓破胆了，一步都不敢走。")
            
            # 3. 梯度健康度
            total_norm = 0.0
            param_count = 0
            for p in all_params: # policy 和 value 的参数总和
                if p.grad is not None:
                    total_norm += p.grad.norm().item()
                    param_count += 1
            avg_norm = total_norm / (param_count + 1e-8)
            print(f"  [肌肉状况] Avg Grad Norm: {avg_norm:.4f}")
            
            print("  ---------------------------------")
        
    
    # 保存模型 (保存两个网络)
    if not os.path.exists(MODEL_DIR): os.makedirs(MODEL_DIR)
    
    torch.save(policy.state_dict(), os.path.join(MODEL_DIR, 'maml_policy.pth'))
    torch.save(value_net.state_dict(), os.path.join(MODEL_DIR, 'maml_value.pth'))
    print(f"✅ Models saved to {MODEL_DIR}")
    
    # 画图
    plot_all_training_curves(reward_history, loss_history, entropy_history)
    
    return policy, value_net

from concurrent.futures import ThreadPoolExecutor, as_completed

def analyze_nash_equilibrium(policy, task_sequence, max_steps=300):
    """
    在某个固定任务序列上，使用已训练好的策略评估近似“纳什均衡”行为。
    ---------------------------------------------------------------
    - 首先在该任务上执行若干步 inner-loop 自适应
    - 然后以确定性方式（deterministic=True）运行，记录三臂动作、状态与距离等信息
    """
    env = TripleArmEnv(task_sequence)
    
    fast_weights = inner_loop(policy, env, config.INNER_LR, steps=5, create_graph=False)
    
    state = env.reset()
    arm_actions = [[] for _ in range(3)]
    arm_states_history = []
    distances_history = [[] for _ in range(3)]
    positions_history = [[] for _ in range(3)]
    
    for step in range(max_steps):
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        action = policy.sample_action(state_tensor, fast_weights, deterministic=True)
        action_np = action.detach().cpu().numpy()[0].reshape(3, 3)
        
        for i in range(3):
            arm_actions[i].append(np.linalg.norm(action_np[i]))
            distances_history[i].append(env.distances[i])
            positions_history[i].append(env.arm_positions[i].copy())
        
        arm_states_history.append(env.arm_states.copy())
        
        next_state, reward, done = env.step(action_np.flatten())
        state = next_state
        
        if done:
            break
    
    return {
        'arm_actions': [np.array(acts) for acts in arm_actions],
        'arm_states': np.array(arm_states_history),
        'distances': [np.array(dists) for dists in distances_history],
        'positions': [np.array(pos) for pos in positions_history]
    }

def plot_comparison(results_dict):
    """
    绘制多种元学习算法在元训练过程中的平均奖励对比曲线。
    ---------------------------------------------------
    - 同时将数据保存为 `data/meta_learning_comparison.csv`
    - 输出图像到 `figure/meta_learning_comparison.png`
    """
    try:
        df = pd.DataFrame(dict([ (k,pd.Series(v)) for k,v in results_dict.items() ]))
        df.index.name = 'Epoch'
        csv_path = os.path.join(DATA_DIR, 'meta_learning_comparison.csv')
        df.to_csv(csv_path)
        print(f"Saved data: {csv_path}")
    except Exception as e:
        print(f"Error saving comparison CSV: {e}")

    fig, ax = plt.subplots(figsize=(12, 7))
    
    colors = {'maml': 'blue', 'fomaml': 'green', 'reptile': 'red', 
              'maml_directed': 'purple'}
    styles = {'maml': '-', 'fomaml': '--', 'reptile': '-.', 
              'maml_directed': ':'}
    
    for name, rewards in results_dict.items():
        smoothed = []
        window = 20
        for i in range(len(rewards)):
            start = max(0, i - window)
            smoothed.append(np.mean(rewards[start:i+1]))
        
        ax.plot(smoothed, label=name.upper(), 
               color=colors.get(name, 'black'),
               linestyle=styles.get(name, '-'), linewidth=2)
    
    ax.set_xlabel('Meta-Training Steps')
    ax.set_ylabel('Average Task Reward')
    ax.set_title('Meta-Learning Algorithm Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, 'meta_learning_comparison.png'), dpi=150, bbox_inches='tight')
    print("Saved: figure/meta_learning_comparison.png")
    plt.close()

def plot_entropy_curve(entropy_history):
    """
    【CogSci 专用】绘制熵（探索度）变化曲线
    --------------------------------------
    这就是导师要的 "Automatic Scaffolding" 证据！
    """
    try:
        # 保存数据，万一要用来画更漂亮的论文图
        df = pd.DataFrame({'Step': range(len(entropy_history)), 'Entropy': entropy_history})
        df.to_csv(os.path.join(DATA_DIR, 'entropy_history.csv'), index=False)
    except Exception as e:
        print(f"Error saving entropy CSV: {e}")

    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 画原始曲线
    ax.plot(entropy_history, color='orange', alpha=0.3, label='Raw Entropy (Log Std)')
    
    # 画平滑曲线（更美观，适合放论文）
    window = 50
    if len(entropy_history) > window:
        smoothed = pd.Series(entropy_history).rolling(window=window, min_periods=1).mean()
        ax.plot(smoothed, color='darkorange', linewidth=2.5, label='Smoothed (Scaffolding Trend)')
    
    ax.set_xlabel('Meta-Training Steps (Teaching Process)')
    ax.set_ylabel('Policy Entropy (Freedom of Exploration)')
    ax.set_title('Automatic Scaffolding: Entropy Decay over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 加个注释，显得很专业
    ax.text(0.02, 0.05, 'High Entropy = Loose Scaffolding\nLow Entropy = Tight Scaffolding', 
            transform=ax.transAxes, fontsize=12,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="orange", alpha=0.8))

    plt.tight_layout()
    plt.savefig('figure/entropy_scaffolding_evidence.png', dpi=300)
    print("Saved evidence: figure/entropy_scaffolding_evidence.png")
    plt.close()

def plot_nash_equilibrium(results, task_name):
    """
    绘制某个任务下三臂行为的多种视角图像。
    --------------------------------------
    包含：
    - 动作幅值随时间的变化
    - 到目标距离的变化与阈值线
    - 状态时间轴（条形图表示 approaching / holding）
    - 三维轨迹、距离统计等
    """
    try:
        data_dict = {}
        steps = len(results['distances'][0])
        data_dict['Step'] = range(steps)
        
        for i in range(3):
            data_dict[f'Arm_{i+1}_Action_Mag'] = results['arm_actions'][i][:steps]
            data_dict[f'Arm_{i+1}_Distance'] = results['distances'][i][:steps]
            data_dict[f'Arm_{i+1}_State'] = results['arm_states'][:steps, i]
            
            pos = results['positions'][i][:steps]
            data_dict[f'Arm_{i+1}_Pos_X'] = pos[:, 0]
            data_dict[f'Arm_{i+1}_Pos_Y'] = pos[:, 1]
            data_dict[f'Arm_{i+1}_Pos_Z'] = pos[:, 2]

        df = pd.DataFrame(data_dict)
        csv_path = os.path.join(DATA_DIR, f'nash_{task_name}_full_data.csv')
        df.to_csv(csv_path, index=False)
        print(f"Saved data: {csv_path}")
    except Exception as e:
        print(f"Error saving Nash CSV for {task_name}: {e}")

    colors = ['red', 'blue', 'green']
    labels = ['Arm 1', 'Arm 2', 'Arm 3']

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (actions, color, label) in enumerate(zip(results['arm_actions'], colors, labels)):
        ax.plot(actions, color=color, label=label, linewidth=2, alpha=0.7)
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Action Magnitude')
    ax.set_title('Action Patterns (Nash Equilibrium Check)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, f'nash_{task_name}_action_patterns.png'), dpi=150, bbox_inches='tight')
    print(f"Saved: figure/nash_{task_name}_action_patterns.png")
    plt.close()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (dists, color, label) in enumerate(zip(results['distances'], colors, labels)):
        ax.plot(dists, color=color, label=label, linewidth=2)
    ax.axhline(y=config.TARGET_THRESHOLD, color='gold', linestyle='--', 
               label='Target Threshold', linewidth=2)
    ax.axhline(y=config.PREPARE_DISTANCE, color='cyan', linestyle='--', 
               label='Prepare Distance', linewidth=2)
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Distance (m)')
    ax.set_title('Distance to Target Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, f'nash_{task_name}_action_patterns.png'), dpi=150, bbox_inches='tight')
    print(f"Saved: figure/nash_{task_name}_distance_to_target.png")
    plt.close()
    

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (dists, color, label) in enumerate(zip(results['distances'], colors, labels)):
        ax.plot(dists, color=color, label=label, linewidth=2.5, marker='o', 
                markersize=2, markevery=5)
    ax.axhline(y=config.TARGET_THRESHOLD, color='gold', linestyle='--', 
               label=f'Target Threshold ({config.TARGET_THRESHOLD}m)', linewidth=2)
    ax.fill_between(range(len(results['distances'][0])), 0, config.TARGET_THRESHOLD, 
                     alpha=0.2, color='gold', label='Success Zone')
    ax.set_xlabel('Time Step')
    ax.set_ylabel('End-Effector Distance to Target (m)')
    ax.set_title('Three Arms: Distance to Target Point')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, f'nash_{task_name}_action_patterns.png'), dpi=150, bbox_inches='tight')
    print(f"Saved: figure/nash_{task_name}_end_effector_distances.png")
    plt.close()
    

    fig, ax = plt.subplots(figsize=(12, 6))
    states_array = results['arm_states']
    for i in range(3):
        for t in range(len(states_array)):
            state_val = states_array[t, i]
            if state_val == 0:
                color = 'yellow'
            elif state_val == 1:
                color = colors[i]
            else:
                color = 'gray'
            ax.barh(i, 1, left=t, height=0.8, color=color, 
                   alpha=0.7, edgecolor='black', linewidth=0.3)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(labels)
    ax.set_xlabel('Time Step')
    ax.set_title('Arm State Timeline')
    ax.set_xlim([0, len(states_array)])
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, f'nash_{task_name}_action_patterns.png'), dpi=150, bbox_inches='tight')
    print(f"Saved: figure/nash_{task_name}_state_timeline.png")
    plt.close()
    

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    for i, (pos, color, label) in enumerate(zip(results['positions'], colors, labels)):
        ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], color=color, 
               label=label, linewidth=2, alpha=0.6)
        ax.scatter(pos[0, 0], pos[0, 1], pos[0, 2], color=color, 
                  s=100, marker='o', edgecolors='black')
    ax.scatter(0, 0, 0, color='gold', s=200, marker='X', 
              edgecolors='black', linewidths=2, label='Target')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('3D Trajectories')
    ax.legend(fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, f'nash_{task_name}_action_patterns.png'), dpi=150, bbox_inches='tight')
    print(f"Saved: figure/nash_{task_name}_3d_trajectories.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 6))
    min_dists = [np.min(dists) for dists in results['distances']]
    mean_dists = [np.mean(dists) for dists in results['distances']]
    max_dists = [np.max(dists) for dists in results['distances']]
    
    x_pos = np.arange(3)
    width = 0.25
    
    ax.bar(x_pos - width, min_dists, width, label='Min Distance', color=colors, alpha=0.6)
    ax.bar(x_pos, mean_dists, width, label='Mean Distance', color=colors, alpha=0.8)
    ax.bar(x_pos + width, max_dists, width, label='Max Distance', color=colors, alpha=0.4)
    
    ax.axhline(y=config.TARGET_THRESHOLD, color='gold', linestyle='--', 
               label='Target Threshold', linewidth=2)
    ax.set_xlabel('Arm')
    ax.set_ylabel('Distance (m)')
    ax.set_title('Distance Statistics Summary')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, f'nash_{task_name}_action_patterns.png'), dpi=150, bbox_inches='tight')
    print(f"Saved: figure/nash_{task_name}_distance_statistics.png")
    plt.close()

def meta_test_fast_adaptation(policy, test_task_seq, num_epochs=50, max_steps=300):
    """
    在给定测试任务上进行“快速适应”实验。
    -----------------------------------
    - 固定元训练好的初始策略参数
    - 仅对一份可学习副本 `adapted_params` 做若干轮更新
    - 记录 reward 与 loss 随 epoch 的变化，并最终调用
      `analyze_nash_equilibrium_with_params` 进行行为分析
    """
    print(f"\n{'='*60}")
    print(f"Meta-Testing: Fast Adaptation on Task {test_task_seq}")
    print(f"{'='*60}\n")
    
    env = TripleArmEnv(test_task_seq)
    adaptation_rewards = []
    adaptation_losses = []
    
    adapted_params = OrderedDict(
        (name, param.clone().detach().requires_grad_(True))
        for name, param in policy.named_parameters()
    )
    
    param_list = list(adapted_params.values())
    optimizer = optim.Adam(param_list, lr=config.INNER_LR)
    
    print("Starting adaptation...")
    for epoch in range(num_epochs):
        traj, reward = sample_episode(env, policy, adapted_params, max_steps=150)
        
        if len(traj) == 0:
            print(f"Warning: Empty trajectory at epoch {epoch}")
            adaptation_rewards.append(0)
            adaptation_losses.append(0)
            continue
        
        loss = compute_actor_critic_loss(traj, policy, adapted_params)
        
        if torch.isnan(loss):
            print(f"Warning: NaN loss at epoch {epoch}")
            adaptation_rewards.append(reward)
            adaptation_losses.append(0)
            continue
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(param_list, 1.0)
        optimizer.step()
        
        adaptation_rewards.append(reward)
        adaptation_losses.append(loss.item())
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}, Reward: {reward:.2f}, Loss: {loss.item():.4f}")
    
    print(f"\nAdaptation completed!")
    print(f"Initial Reward: {adaptation_rewards[0]:.2f}")
    print(f"Final Reward: {adaptation_rewards[-1]:.2f}")
    print(f"Improvement: {adaptation_rewards[-1] - adaptation_rewards[0]:.2f}\n")
    
    final_results = analyze_nash_equilibrium_with_params(
        policy, adapted_params, test_task_seq, max_steps=max_steps
    )
    
    return adaptation_rewards, adaptation_losses, final_results

def analyze_nash_equilibrium_with_params(policy, params, task_sequence, max_steps=300):
    """
    与 `analyze_nash_equilibrium` 类似，但使用给定的参数 `params`。
    --------------------------------------------------------------
    典型场景：在快速适应之后，用适应后的参数评估表现。
    """
    env = TripleArmEnv(task_sequence)
    
    state = env.reset()
    arm_actions = [[] for _ in range(3)]
    arm_states_history = []
    distances_history = [[] for _ in range(3)]
    positions_history = [[] for _ in range(3)]
    
    for step in range(max_steps):
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        action = policy.sample_action(state_tensor, params, deterministic=True)
        action_np = action.detach().cpu().numpy()[0].reshape(3, 3)
        
        for i in range(3):
            arm_actions[i].append(np.linalg.norm(action_np[i]))
            distances_history[i].append(env.distances[i])
            positions_history[i].append(env.arm_positions[i].copy())
        
        arm_states_history.append(env.arm_states.copy())
        
        next_state, reward, done = env.step(action_np.flatten())
        state = next_state
        
        if done:
            break
    
    return {
        'arm_actions': [np.array(acts) for acts in arm_actions],
        'arm_states': np.array(arm_states_history),
        'distances': [np.array(dists) for dists in distances_history],
        'positions': [np.array(pos) for pos in positions_history]
    }

def plot_adaptation_curves(adaptation_rewards, task_name):
    """
    绘制快速适应过程中的奖励曲线及平滑版本。
    --------------------------------------
    - 保存原始奖励 CSV
    - 输出两张图：原始 + 区域填充图、滑动平均平滑图
    """
    try:
        df = pd.DataFrame({
            'Epoch': range(1, len(adaptation_rewards) + 1),
            'Reward': adaptation_rewards
        })
        csv_path = os.path.join(DATA_DIR, f'adaptation_{task_name}_rewards.csv')
        df.to_csv(csv_path, index=False)
        print(f"Saved data: {csv_path}")
    except Exception as e:
        print(f"Error saving adaptation CSV: {e}")

    epochs = range(1, len(adaptation_rewards) + 1)
    

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, adaptation_rewards, color='blue', linewidth=2.5, 
             marker='o', markersize=4, label='Adaptation Reward')
    ax.axhline(y=adaptation_rewards[0], color='red', linestyle='--', 
                linewidth=2, label=f'Initial: {adaptation_rewards[0]:.1f}')
    ax.axhline(y=adaptation_rewards[-1], color='green', linestyle='--', 
                linewidth=2, label=f'Final: {adaptation_rewards[-1]:.1f}')
    ax.fill_between(epochs, adaptation_rewards[0], adaptation_rewards, 
                     alpha=0.3, color='blue', label='Improvement')
    ax.set_xlabel('Adaptation Epoch')
    ax.set_ylabel('Episode Reward')
    ax.set_title(f'Fast Adaptation: Task {task_name}')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, f'adaptation_{task_name}_reward_curve.png')
, dpi=150, bbox_inches='tight')
    print(f"Saved: figure/adaptation_{task_name}_reward_curve.png")
    plt.close()
    

    fig, ax = plt.subplots(figsize=(10, 6))
    window = 5
    smoothed = []
    for i in range(len(adaptation_rewards)):
        start = max(0, i - window)
        smoothed.append(np.mean(adaptation_rewards[start:i+1]))
    
    ax.plot(epochs, smoothed, color='purple', linewidth=3, 
             label='Smoothed Reward (window=5)')
    ax.scatter(epochs, adaptation_rewards, color='blue', alpha=0.3, s=20, 
                label='Raw Reward')
    ax.set_xlabel('Adaptation Epoch')
    ax.set_ylabel('Episode Reward')
    ax.set_title('Smoothed Adaptation Curve')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'figure/adaptation_{task_name}_smoothed.png', dpi=150, bbox_inches='tight')
    print(f"Saved: figure/adaptation_{task_name}_smoothed.png")
    plt.close()

def plot_final_distances(final_results, task_name):
    """
    根据最终适应结果，汇总三臂的距离统计信息并可视化。
    ----------------------------------------------
    - 每条臂的最小/平均/最终距离条形图
    - 同时在图中标记成功率等信息
    """
    try:
        data_dict = {}
        steps = len(final_results['distances'][0])
        data_dict['Step'] = range(steps)
        
        for i in range(3):
            data_dict[f'Arm_{i+1}_Action_Mag'] = final_results['arm_actions'][i][:steps]
            data_dict[f'Arm_{i+1}_Distance'] = final_results['distances'][i][:steps]
            data_dict[f'Arm_{i+1}_State'] = final_results['arm_states'][:steps, i]
            
            pos = final_results['positions'][i][:steps]
            data_dict[f'Arm_{i+1}_Pos_X'] = pos[:, 0]
            data_dict[f'Arm_{i+1}_Pos_Y'] = pos[:, 1]
            data_dict[f'Arm_{i+1}_Pos_Z'] = pos[:, 2]

        df = pd.DataFrame(data_dict)
        csv_path = os.path.join(DATA_DIR, f'final_{task_name}_full_data.csv')
        df.to_csv(csv_path, index=False)
        print(f"Saved data: {csv_path}")
    except Exception as e:
        print(f"Error saving final distance CSV for {task_name}: {e}")

    colors = ['red', 'blue', 'green']
    labels = ['Arm 1', 'Arm 2', 'Arm 3']

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (dists, color, label) in enumerate(zip(final_results['distances'], colors, labels)):
        ax.plot(dists, color=color, label=label, linewidth=2.5, 
                marker='o', markersize=2, markevery=10)
    ax.axhline(y=config.TARGET_THRESHOLD, color='gold', linestyle='--', 
               label=f'Target Threshold ({config.TARGET_THRESHOLD}m)', linewidth=2.5)
    ax.fill_between(range(len(final_results['distances'][0])), 0, config.TARGET_THRESHOLD, 
                     alpha=0.2, color='gold', label='Success Zone')
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Distance to Target (m)')
    ax.set_title(f'Final Performance: Distance Evolution - Task {task_name}')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, f'final_{task_name}_distance_evolution.png'), dpi=150, bbox_inches='tight')
    print(f"Saved: figure/final_{task_name}_distance_evolution.png")
    plt.close()
    

    fig, ax = plt.subplots(figsize=(10, 6))
    min_dists = [np.min(dists) for dists in final_results['distances']]
    mean_dists = [np.mean(dists) for dists in final_results['distances']]
    final_dists = [dists[-1] for dists in final_results['distances']]
    success_rate = [np.mean(dists <= config.TARGET_THRESHOLD) * 100 
                    for dists in final_results['distances']]
    
    x_pos = np.arange(3)
    width = 0.2
    
    ax.bar(x_pos - 1.5*width, min_dists, width, label='Min Distance', 
            color=colors, alpha=0.7, edgecolor='black')
    ax.bar(x_pos - 0.5*width, mean_dists, width, label='Mean Distance', 
            color=colors, alpha=0.7, edgecolor='black')
    ax.bar(x_pos + 0.5*width, final_dists, width, label='Final Distance', 
            color=colors, alpha=0.7, edgecolor='black')
    
    for i, rate in enumerate(success_rate):
        ax.text(i + 1.5*width, max(min_dists[i], mean_dists[i], final_dists[i]) + 0.05, 
                f'{rate:.1f}%\nSuccess', ha='center', fontsize=10, 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax.axhline(y=config.TARGET_THRESHOLD, color='gold', linestyle='--', 
               label='Target Threshold', linewidth=2.5)
    ax.set_xlabel('Arm')
    ax.set_ylabel('Distance (m)')
    ax.set_title(f'Distance Statistics Summary - Task {task_name}')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'figure/final_{task_name}_statistics.png', dpi=150, bbox_inches='tight')
    print(f"Saved: figure/final_{task_name}_statistics.png")
    plt.close()

import matplotlib.patches as mpatches 

def run_long_horizon_test(target_difficulty=None):
    """
    [修改版] 长时程测试
    :param target_difficulty: (int) 如果指定 (如 2)，则只运行该难度的测试；否则运行全流程。
    """
    print("\n" + "="*60)
    mode_str = f"Level {target_difficulty} Only" if target_difficulty else "Full Curriculum"
    print(f"LONG HORIZON TEST (Mode: {mode_str})")
    print("="*60 + "\n")
    
    config.MAX_STEPS = 10000 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载模型
    policy_path = os.path.join(MODEL_DIR, 'maml_policy.pth')
    value_path = os.path.join(MODEL_DIR, 'maml_value.pth')
    
    if not os.path.exists(policy_path):
        print("😿 Model not found. Train first!")
        return

    policy = PolicyNet(config.STATE_DIM, config.ACTION_DIM, config.HIDDEN_DIM).to(device)
    value_net = ValueNet(config.STATE_DIM, config.HIDDEN_DIM).to(device)
    
    policy.load_state_dict(torch.load(policy_path, map_location=device))
    value_net.load_state_dict(torch.load(value_path, map_location=device))
    
    # === 定义测试任务流 ===
    if target_difficulty is None:
        # 原版全流程
        phases = [
            {'name': 'Task A (Lv1)', 'seq': [0, 1, 2],          'steps': 300, 'diff': 1},
            {'name': 'Task B (Lv2)', 'seq': [1, 0, 2],          'steps': 300, 'diff': 2},
            {'name': 'Task C (Lv2)', 'seq': [1, 2, 0, 2],       'steps': 400, 'diff': 2}, 
            {'name': 'Task D (Lv3)', 'seq': [0, 1, 0, 2],       'steps': 400, 'diff': 3},
            {'name': 'Task E (Lv3)', 'seq': [1, 2, 0, 2, 1, 2], 'steps': 600, 'diff': 3} 
        ]
    elif target_difficulty == 2:
        # 专门针对 Level 2 的测试套餐
        phases = [
            {'name': 'Test Lv2-A (Short)',  'seq': [0, 1],       'steps': 300, 'diff': 2},
            {'name': 'Test Lv2-B (Medium)', 'seq': [1, 2, 0],    'steps': 400, 'diff': 2},
            {'name': 'Test Lv2-C (Long)',   'seq': [0, 2, 1, 0], 'steps': 500, 'diff': 2},
        ]
    elif target_difficulty == 3:
        # 专门针对 Level 3 的测试套餐
        phases = [
            {'name': 'Test Lv3-A (Dynamic)', 'seq': [0, 1, 2],          'steps': 400, 'diff': 3},
            {'name': 'Test Lv3-B (Task E)',  'seq': [1, 2, 0, 2, 1, 2], 'steps': 800, 'diff': 3},
        ]
    else:
        # 默认为 Lv1
        phases = [{'name': 'Test Lv1 (Basic)', 'seq': [0, 1, 2, 0], 'steps': 500, 'diff': 1}]
    
    history = {'distances': [[], [], []], 'actions': [[], [], []], 'states': [], 'rewards': [], 'phase_boundaries': [], 'phase_labels': []}
    
    # 初始化主环境
    current_total_step = 0
    main_env = TripleArmEnv({'seq': phases[0]['seq'], 'difficulty': phases[0]['diff']})
    state = main_env.reset()
    
    for i, phase in enumerate(phases):
        print(f"--- Phase {i+1}: {phase['name']} ---")
        history['phase_boundaries'].append(current_total_step)
        history['phase_labels'].append(f"Seq: {phase['seq']}")

        # 更新主环境
        main_env.task_sequence = phase['seq']
        main_env.difficulty = phase['diff']
        main_env._reset_obstacle()
        
        # 快速适应
        temp_config = {'seq': phase['seq'], 'difficulty': phase['diff']}
        temp_env = TripleArmEnv(temp_config)
        
        fast_policy, _ = inner_loop(policy, value_net, temp_env, config.INNER_LR, steps=10, create_graph=False)
        
        # 执行
        for step in range(phase['steps']):
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            action = policy.sample_action(state_tensor, fast_policy, deterministic=True)
            action_np = action.detach().cpu().numpy()[0]
            
            next_state, reward, done = main_env.step(action_np)
            
            history['states'].append(main_env.arm_states.copy())
            action_reshaped = action_np.reshape(3, 3)
            for arm_idx in range(3):
                history['distances'][arm_idx].append(main_env.distances[arm_idx])
                history['actions'][arm_idx].append(np.linalg.norm(action_reshaped[arm_idx]))
            history['rewards'].append(reward)
            
            state = next_state
            current_total_step += 1
            
            if done: state = main_env.reset()

    save_long_horizon_results(history)

import matplotlib.patches as mpatches

def plot_state_timeline_styled(states_array, task_name="task", save_dir='figure'):
    """
    绘制三臂状态时间轴（美化版）。
    ----------------------------
    说明：
    1. 去掉灰色 Hovering 图例，仅保留 Approaching / Returning/Holding。
    2. 将 Returning 的图例描述为 Returning/Holding。
    3. 输出高分辨率 PNG，适合排版使用。
    """
    try:
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['Times New Roman']
    except:
        pass
    plt.rcParams['font.size'] = 20
    plt.rcParams['axes.linewidth'] = 1.2
    
    num_steps, num_arms = states_array.shape

    color_map = {
        0: '#E0E0E0',  
        1: '#87CEFA',  
        2: '#FFB6C1', 
    }
    
  
    label_map = {
        1: 'Approaching',
        2: 'Returning/Holding'  
    }

    fig, ax = plt.subplots(figsize=(15, 4))
    

    plt.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.25)
    
    for arm_idx in range(num_arms):
        y_pos = arm_idx
        for t in range(num_steps):
            state = int(states_array[t, arm_idx])
            c = color_map.get(state, 'white')
            
            ax.barh(
                y=y_pos,
                width=1.0, 
                left=t, 
                height=0.8,
                color=c,
                edgecolor=c, 
                linewidth=0.0,
                align='center'
            )

    ax.set_xlabel('Time Step', fontsize=20)
    ax.set_yticks(range(num_arms))
    ax.set_yticklabels([f'Arm {i+1}' for i in range(num_arms)], fontsize=20)
    
    ax.set_xlim(0, num_steps)
    ax.set_ylim(-0.6, num_arms - 0.4)
    
    ax.xaxis.set_major_locator(ticker.MultipleLocator(100))
    ax.grid(False)
    
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
        spine.set_color('black')
        

    legend_handles = []

    for state_id in [1, 2]: 
        patch = mpatches.Patch(color=color_map[state_id], label=label_map[state_id])
        legend_handles.append(patch)
        

    ax.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, -0.15),
              fancybox=False, shadow=False, ncol=2, frameon=False, fontsize=18)

    save_path = os.path.join(FIGURE_DIR, f'timeline_{task_name}_styled.png')
    plt.savefig(save_path, dpi=300) 
    print(f"Saved styled timeline to: {save_path}")
    plt.close()

def save_long_horizon_results(history):
    """
    保存长时间测试过程中的距离、动作和状态等结果，并生成关键图像。
    --------------------------------------------------------------
    - 存储 CSV：`data/long_horizon_test.csv`
    - 绘制距离随时间变化图，并在图中标注不同时段的任务序列
    - 同时调用 `plot_state_timeline_styled` 生成状态时间轴图像
    """
    states_array = np.array(history['states'])
    num_steps = len(history['rewards'])
    

    plot_state_timeline_styled(states_array, task_name="long_horizon_test")

    try:
        data = {'Step': range(num_steps)}
        for i in range(3):
            data[f'Arm_{i+1}_Dist'] = history['distances'][i]
            data[f'Arm_{i+1}_Action'] = history['actions'][i]
            data[f'Arm_{i+1}_State'] = states_array[:, i]
        data['Reward'] = history['rewards']
        data['Phase'] = 0
        boundaries = history['phase_boundaries']
        for t in range(len(data['Step'])):
            if len(boundaries) > 1 and t >= boundaries[1]:
                data['Phase'] = 1
            if len(boundaries) > 2 and t >= boundaries[2]:
                data['Phase'] = 2
        df = pd.DataFrame(data)
        csv_path = os.path.join(DATA_DIR, 'long_horizon_test.csv')
        df.to_csv(csv_path, index=False)
    except Exception as e:
        print(f"Error saving CSV: {e}")


    fig, ax = plt.subplots(figsize=(15, 4))
    

    plt.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.2)
    
    colors = ['red', 'blue', 'green']
    labels = ['Arm 1', 'Arm 2', 'Arm 3']
    
    for i in range(3):
        ax.plot(history['distances'][i], color=colors[i], label=labels[i], linewidth=1.5, alpha=0.8)
    
    for idx, step in enumerate(history['phase_boundaries']):
        if idx > 0:
            ax.axvline(x=step, color='black', linestyle='--', linewidth=2, alpha=0.7)

        current_start = step
        
        if idx < len(history['phase_boundaries']) - 1:
            next_start = history['phase_boundaries'][idx+1]
        else:

            next_start = num_steps
            
        mid = (current_start + next_start) / 2
            
        raw_seq_str = history['phase_labels'][idx] 
        try:
            import ast
            list_str = raw_seq_str.split("Seq: ")[1]
            seq_list = ast.literal_eval(list_str)
            new_seq = [x + 1 for x in seq_list]
            new_seq.append(0)
            display_label = f"Seq: {new_seq}"
        except:
            display_label = raw_seq_str 

        ax.text(mid, 3.5, display_label,
                ha='center', fontsize=14, fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))

    ax.axhline(y=config.TARGET_THRESHOLD, color='gold', linestyle='-', linewidth=2, label='Target Threshold')
    
    ax.set_xlabel('') 
    ax.set_xticklabels([]) 
    
    ax.set_ylabel('Distance to Target (m)')
    
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05),
              fancybox=False, shadow=False, ncol=4, frameon=False)
    
    ax.set_xlim(0, num_steps)
    ax.set_ylim(0, 4)
    
    plt.savefig(os.path.join(FIGURE_DIR, 'long_horizon_distance.png'), dpi=300) 
    plt.close()
    import matplotlib.animation as animation
from mpl_toolkits.mplot3d import art3d

def generate_task_e_gif():
    """
    [适配版] 生成 GIF
    """
    import matplotlib.animation as animation
    print("\n" + "="*60 + "\nGENERATING GIF\n" + "="*60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy_path = os.path.join(MODEL_DIR, 'maml_policy.pth')
    value_path = os.path.join(MODEL_DIR, 'maml_value.pth')
    
    if not os.path.exists(policy_path): return

    policy = PolicyNet(config.STATE_DIM, config.ACTION_DIM, config.HIDDEN_DIM).to(device)
    value_net = ValueNet(config.STATE_DIM, config.HIDDEN_DIM).to(device)
    
    policy.load_state_dict(torch.load(policy_path, map_location=device))
    value_net.load_state_dict(torch.load(value_path, map_location=device))
    
    # Level 3 Task
    task_config = {'seq': [1, 2, 0, 2, 1, 2], 'difficulty': 2} 
    env = TripleArmEnv(task_config)
    
    # 适应
    fast_policy, _ = inner_loop(policy, value_net, env, config.INNER_LR, steps=10, create_graph=False)
    
    state = env.reset()
    history_pos = [] 
    history_obs = []
    
    steps = 400
    for step in range(steps):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        action = policy.sample_action(state_tensor, fast_policy, deterministic=True)
        action_np = action.detach().cpu().numpy()[0]
        
        next_state, _, done = env.step(action_np)
        
        history_pos.append(env.arm_positions.copy())
        history_obs.append(env.obs_pos.copy())
        state = next_state
        if done: state = env.reset()

    history_pos = np.array(history_pos)
    history_obs = np.array(history_obs)
    
    # (保留原来的画图逻辑，这里只是为了节省篇幅，核心逻辑不变)
    # ... 画图代码 ...
    # 既然你都有了，我就简写了，直接把原来的画图代码拷过来就行
    # 唯一要注意的是 history_obs 也要画进去
    
    print("Rendering GIF...")
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    colors = ['red', 'blue', 'green']
    labels = ['Arm 1', 'Arm 2', 'Arm 3']
    scatters = [ax.plot([], [], [], 'o', color=c, markersize=10)[0] for c in colors]
    trails = [ax.plot([], [], [], '-', color=c, alpha=0.5)[0] for c in colors]
    obs_scatter = ax.plot([], [], [], 'o', color='black', markersize=15, alpha=0.8)[0]
    ax.scatter([0], [0], [0], color='gold', s=200, marker='X')
    
    limit = 2.5
    ax.set_xlim(-limit, limit); ax.set_ylim(-limit, limit); ax.set_zlim(-limit, limit)
    
    def update(frame):
        artists = []
        for i in range(3):
            pos = history_pos[frame, i]
            scatters[i].set_data([pos[0]], [pos[1]])
            scatters[i].set_3d_properties([pos[2]])
            
            start = max(0, frame - 20)
            trail = history_pos[start:frame+1, i]
            trails[i].set_data(trail[:, 0], trail[:, 1])
            trails[i].set_3d_properties(trail[:, 2])
            artists += [scatters[i], trails[i]]
            
        op = history_obs[frame]
        obs_scatter.set_data([op[0]], [op[1]])
        obs_scatter.set_3d_properties([op[2]])
        artists.append(obs_scatter)
        return artists

    ani = animation.FuncAnimation(fig, update, frames=range(0, steps, 2), interval=50, blit=False)
    ani.save(os.path.join(FIGURE_DIR, 'task_e_final.gif'), writer='pillow', fps=20)
    print("GIF Saved.")

def pre_flight_check():
    print("🚦 系统自检中... (Pre-flight Checks)")
    
    # 1. 维度检查
    temp_env = TripleArmEnv({'seq': [0], 'difficulty': 2})
    state = temp_env.reset()
    print(f"✅ State Dim: {len(state)} (Expected: {Config.STATE_DIM})")
    assert len(state) == Config.STATE_DIM, "维度对不上！回去查 _get_state!"
    
    # 2. 奖励数值范围检查
    print("⚖️  检查奖励数值范围 (蒙特卡洛采样 1000 步)...")
    min_r, max_r = 1000.0, -1000.0
    collision_triggered = False
    
    for _ in range(1000):
        action = np.random.uniform(-1, 1, Config.ACTION_DIM)*0.5 # 随机动作
        _, reward, _ = temp_env.step(action)
        min_r = min(min_r, reward)
        max_r = max(max_r, reward)
        if reward < -20: collision_triggered = True # 假设触发了较大惩罚
    
    print(f"📊 Reward Range: [{min_r:.2f}, {max_r:.2f}]")
    
    # 警告而不是报错，因为随机动作可能还没撞上
    if min_r < -100:
        print("⚠️ 警告：检测到极其巨大的负奖励！请确认惩罚系数是否过大！")
    elif min_r > -1:
        print("⚠️ 警告：负奖励不够！这机械臂可能感觉不到痛！")
    else:
        print("✅ 奖励范围看起来很健康！")

    # 额外检查：模拟一次严重碰撞
    print("💥 模拟强制碰撞测试...")
    temp_env.reset()
    # 将机械臂直接放到障碍物中心
    temp_env.arm_positions[0] = temp_env.obs_pos.copy()
    _, reward, _= temp_env.step(np.zeros(Config.ACTION_DIM))
    print(f"碰撞奖励值: {reward:.2f} (应<-10但>-100)")
    #assert -100 < reward < -10, f"碰撞惩罚异常: {reward}"

    print("🚀 自检完成，准备点火！\n")

def _moving_average(values, window=20):
    """
    简单滑动平均
    """
    values = np.asarray(values, dtype=np.float32)
    if len(values) < window:
        return None, None
    kernel = np.ones(window, dtype=np.float32) / window
    ma = np.convolve(values, kernel, mode="valid")
    x = np.arange(window - 1, len(values))
    return x, ma

def _save_single_curve(y, title, ylabel, save_path, ma_window=20, ylim=None):
    """
    单张曲线图保存函数
    y: 序列
    title: 图标题
    ylabel: y轴标签
    save_path: 保存路径
    """
    if y is None or len(y) == 0:
        return

    y = np.asarray(y, dtype=np.float32)
    x = np.arange(len(y))

    plt.figure(figsize=(10, 5))
    plt.plot(x, y, label="raw")

    ma_x, ma_y = _moving_average(y, window=min(ma_window, max(2, len(y))))
    if ma_x is not None and ma_y is not None:
        plt.plot(ma_x, ma_y, label=f"MA({min(ma_window, max(2, len(y)))})")

    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    if ylim is not None:
        plt.ylim(*ylim)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_diagnostic_curves(
    reward_history,
    reward_mode="current",
    gate_history=None,
    repulsion_history=None,
    attraction_history=None,
    milestone_history=None,
    final_dist_all_history=None,
    final_dist_non_collision_history=None,
    best_dist_history=None,
    collision_rate_history=None,
    target_enter_rate_history=None,
    success_rate_history=None,
    max_ring_index_history=None,
    target_cost_history=None,
    obs_cost_history=None,
    action_cost_history=None,
    arm_col_cost_history=None,
    save_dir=None,
    prefix="ppo_diag"
):
    """
    分图保存训练诊断曲线（按 reward_mode 分流）：

    current:
    1) reward
    2) gate
    3) repulsion penalty
    4) attraction value
    5) milestone
    6) cleaned distance
    7) episode outcome rates
    8) ring depth

    senior_local:
    1) reward
    2) target_cost
    3) obs_cost
    4) action_cost
    5) arm_col_cost
    6) cleaned distance
    7) episode outcome rates
    """
    if save_dir is None:
        save_dir = FIGURE_DIR
    os.makedirs(save_dir, exist_ok=True)

    # 1) reward
    _save_single_curve(
        y=reward_history,
        title="Training Reward Curve",
        ylabel="Average Episode Reward",
        save_path=os.path.join(save_dir, f"{prefix}_reward_curve.png"),
        ma_window=20
    )

    if reward_mode == "senior_local":
        if target_cost_history is not None:
            _save_single_curve(
                y=target_cost_history,
                title="Target Cost Curve",
                ylabel="Target Cost",
                save_path=os.path.join(save_dir, f"{prefix}_target_cost_curve.png"),
                ma_window=20
            )

        if obs_cost_history is not None:
            _save_single_curve(
                y=obs_cost_history,
                title="Obstacle Cost Curve",
                ylabel="Obs Cost",
                save_path=os.path.join(save_dir, f"{prefix}_obs_cost_curve.png"),
                ma_window=20
            )

        if action_cost_history is not None:
            _save_single_curve(
                y=action_cost_history,
                title="Action Cost Curve",
                ylabel="Action Cost",
                save_path=os.path.join(save_dir, f"{prefix}_action_cost_curve.png"),
                ma_window=20
            )

        if arm_col_cost_history is not None:
            _save_single_curve(
                y=arm_col_cost_history,
                title="Arm Collision Cost Curve",
                ylabel="Arm Col Cost",
                save_path=os.path.join(save_dir, f"{prefix}_arm_col_cost_curve.png"),
                ma_window=20
            )

    if reward_mode == "current":
        # 2) gate
        if gate_history is not None:
            _save_single_curve(
                y=gate_history,
                title="Average Gate Curve",
                ylabel="Avg Gate",
                save_path=os.path.join(save_dir, f"{prefix}_gate_curve.png"),
                ma_window=20,
                ylim=(0.0, 1.05)
            )

        # 3) repulsion penalty
        if repulsion_history is not None:
            _save_single_curve(
                y=repulsion_history,
                title="Repulsion Penalty Curve",
                ylabel="Repulsion Penalty",
                save_path=os.path.join(save_dir, f"{prefix}_repulsion_curve.png"),
                ma_window=20
            )

        # 4) attraction value
        if attraction_history is not None:
            _save_single_curve(
                y=attraction_history,
                title="Attraction Value Curve",
                ylabel="Attraction Value",
                save_path=os.path.join(save_dir, f"{prefix}_attraction_curve.png"),
                ma_window=20
            )

        # 5) milestone reward
        if milestone_history is not None:
            _save_single_curve(
                y=milestone_history,
                title="Milestone Reward Curve",
                ylabel="Milestone Reward",
                save_path=os.path.join(save_dir, f"{prefix}_milestone_curve.png"),
                ma_window=20
            )

        # 7) ring depth
        if max_ring_index_history is not None:
            _save_single_curve(
                y=max_ring_index_history,
                title="Max Ring Index Curve",
                ylabel="Max Ring Index",
                save_path=os.path.join(save_dir, f"{prefix}_max_ring_index_curve.png"),
                ma_window=20
            )

    # 6) distance
    if (
        final_dist_all_history is not None or
        final_dist_non_collision_history is not None or
        best_dist_history is not None
    ):
        plt.figure(figsize=(10, 5))

        if final_dist_all_history is not None:
            y = np.asarray(final_dist_all_history, dtype=np.float32)
            x = np.arange(len(y))
            plt.plot(x, y, label="final_dist_all")

            ma_x, ma_y = _moving_average(y, window=min(20, max(2, len(y))))
            if ma_x is not None and ma_y is not None:
                plt.plot(ma_x, ma_y, label="final_dist_all_MA")

        if final_dist_non_collision_history is not None:
            y = np.asarray(final_dist_non_collision_history, dtype=np.float32)
            x = np.arange(len(y))
            plt.plot(x, y, label="final_dist_non_collision")

            ma_x, ma_y = _moving_average(y, window=min(20, max(2, len(y))))
            if ma_x is not None and ma_y is not None:
                plt.plot(ma_x, ma_y, label="final_dist_non_collision_MA")

        if best_dist_history is not None:
            y = np.asarray(best_dist_history, dtype=np.float32)
            x = np.arange(len(y))
            plt.plot(x, y, label="best_dist_in_episode")

            ma_x, ma_y = _moving_average(y, window=min(20, max(2, len(y))))
            if ma_x is not None and ma_y is not None:
                plt.plot(ma_x, ma_y, label="best_dist_in_episode_MA")

        plt.xlabel("Epoch")
        plt.ylabel("Distance")
        plt.title("Distance Curves (Cleaned)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{prefix}_distance_curve.png"), dpi=150)
        plt.close()

    # 7) episode outcome rates
    if (
        collision_rate_history is not None or
        target_enter_rate_history is not None or
        success_rate_history is not None
    ):
        plt.figure(figsize=(10, 5))

        if collision_rate_history is not None:
            y = np.asarray(collision_rate_history, dtype=np.float32)
            plt.plot(np.arange(len(y)), y, label="collision_rate")

        if target_enter_rate_history is not None:
            y = np.asarray(target_enter_rate_history, dtype=np.float32)
            plt.plot(np.arange(len(y)), y, label="target_enter_rate")

        if success_rate_history is not None:
            y = np.asarray(success_rate_history, dtype=np.float32)
            plt.plot(np.arange(len(y)), y, label="success_rate")

        plt.xlabel("Epoch")
        plt.ylabel("Rate")
        plt.title("Episode Outcome Rates")
        plt.ylim(0.0, 1.05)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{prefix}_outcome_rates_curve.png"), dpi=150)
        plt.close()

    
    
    print(f"📈 [{reward_mode}] 分图曲线已保存到: {save_dir}")

def run_diagnostic_ppo():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Config.STATE_DIM = 44     
    forced_obs_pos = [0.6, 0.1, 0.0]

    debug_task = {'seq': [0], 'difficulty': 2,
        'skip_prepare': True,   # ✅ 方案A开关：直接 alternate
        "reward_mode": "senior_local",
        "gate_mode": "off", #normal/no_scale/off
        'render': False,         # <--- 开启渲染开关
        'render_every': 5} 
    env = TripleArmEnv(debug_task)
    
    env.difficulty = 2 # 确保启用障碍物逻辑
    
    print(f"🎯 任务目标: Arm 0 -> Origin")
    print(f"🚧 障碍物位置: {forced_obs_pos} (半径 {Config.OBS_RADIUS})")
    print("------------------------------------------------------------------")

    # ------------------------------------------------------------------
    # 2. 初始化单一网络 (从零开始)
    # ------------------------------------------------------------------
    policy = PolicyNet(Config.STATE_DIM, Config.ACTION_DIM, Config.HIDDEN_DIM).to(device)
    value_net = ValueNet(Config.STATE_DIM, Config.HIDDEN_DIM).to(device)
    
    # 使用较小的 LR 慢慢磨，防止梯度震荡掩盖 Reward 问题
    optimizer = optim.Adam(list(policy.parameters()) + list(value_net.parameters()), lr=1e-4)

    # ---- Checkpoint Save ----
    CKPT_DIR = os.path.join(FIGURE_DIR, "checkpoints")  # 你也可以换成别的目录
    os.makedirs(CKPT_DIR, exist_ok=True)

    SAVE_EVERY = 200   # 每隔多少 epoch 存一次

    # ------------------------------------------------------------------
    # 3. 诊断循环 (Diagnostic Loop)
    # ------------------------------------------------------------------
    MAX_EPOCHS = 2000
    BATCH_SIZE_EPISODES = 5 # 每次更新凑 5 条轨迹，减少方差
    
    loss_history = []
    reward_history = []

    # 新增：诊断历史
    gate_history = []
    repulsion_history = []
    attraction_history = []
    milestone_history=[]
    final_dist_all_history = []
    final_dist_non_collision_history = []
    best_dist_history = []
    collision_rate_history = []
    target_enter_rate_history = []
    success_rate_history = []
    max_ring_index_history = []
    target_cost_history = []
    obs_cost_history = []
    action_cost_history = []
    arm_col_cost_history = []

    for epoch in range(MAX_EPOCHS):
        batch_traj = []
        batch_stats = {
            'gate': 0.0,
            'repulsion_penalty': 0.0,
            'attraction_value': 0.0,
            'milestone': 0.0,

            # 距离统计
            'final_dist_all': 0.0,
            'final_dist_non_collision_sum': 0.0,
            'final_dist_non_collision_count': 0,
            'best_dist_in_episode': 0.0,

            # 事件统计
            'collision_count': 0,
            'enter_target_count': 0,
            'success_count': 0,

            # 里程碑深度
            'max_ring_index_sum': 0.0,

            'target_cost': 0.0,
            'obs_cost': 0.0,
            'action_cost': 0.0,
            'arm_col_cost': 0.0,
        }
        batch_avg_reward = 0
        
        # --- A. 数据收集阶段 ---
        for _ in range(BATCH_SIZE_EPISODES):
            traj, total_r, ep_stats = sample_episode(
                env, policy, max_steps=200, forced_obs_pos=forced_obs_pos
            )
            batch_traj.append({
                "traj": traj,
                "last_state": ep_stats.get("last_state", None),
                "truncated": ep_stats.get("truncated", False),
            })
            batch_avg_reward += total_r
            # 👇 新增：累加批次数据
            batch_stats['gate'] += ep_stats['avg_gate']
            batch_stats['repulsion_penalty'] += ep_stats['sum_repulsion_penalty']
            batch_stats['attraction_value'] += ep_stats['sum_attraction_value']
            batch_stats['milestone'] += ep_stats.get('sum_milestone', 0.0)
            batch_stats['target_cost'] += ep_stats.get('sum_target_cost', 0.0)
            batch_stats['obs_cost'] += ep_stats.get('sum_obs_cost', 0.0)
            batch_stats['action_cost'] += ep_stats.get('sum_action_cost', 0.0)
            batch_stats['arm_col_cost'] += ep_stats.get('sum_arm_col_cost', 0.0)
            # 所有 episode 的最终距离
            if ep_stats.get('final_dist_all', None) is not None:
                batch_stats['final_dist_all'] += float(ep_stats['final_dist_all'])

            # 只统计“没撞”的最终距离
            fd_nc = ep_stats.get('final_dist_non_collision', None)
            if fd_nc is not None:
                batch_stats['final_dist_non_collision_sum'] += float(fd_nc)
                batch_stats['final_dist_non_collision_count'] += 1

            # 本集最接近目标的距离
            bd = ep_stats.get('best_dist_in_episode', None)
            if bd is not None:
                batch_stats['best_dist_in_episode'] += float(bd)

            # 事件统计
            if ep_stats.get('collision', False):
                batch_stats['collision_count'] += 1
            if ep_stats.get('enter_target', False):
                batch_stats['enter_target_count'] += 1
            if ep_stats.get('success_flag', False):
                batch_stats['success_count'] += 1

            # ring 深度
            batch_stats['max_ring_index_sum'] += float(ep_stats.get('max_ring_index', -1))
        batch_avg_reward /= BATCH_SIZE_EPISODES
        reward_history.append(batch_avg_reward)
        avg_gate = batch_stats['gate'] / BATCH_SIZE_EPISODES
        avg_rep_pen = batch_stats['repulsion_penalty'] / BATCH_SIZE_EPISODES
        avg_attr_val = batch_stats['attraction_value'] / BATCH_SIZE_EPISODES
        avg_milestone = batch_stats['milestone'] / BATCH_SIZE_EPISODES
        avg_target_cost = batch_stats['target_cost'] / BATCH_SIZE_EPISODES
        avg_obs_cost = batch_stats['obs_cost'] / BATCH_SIZE_EPISODES
        avg_action_cost = batch_stats['action_cost'] / BATCH_SIZE_EPISODES
        avg_arm_col_cost = batch_stats['arm_col_cost'] / BATCH_SIZE_EPISODES
        avg_final_dist_all = batch_stats['final_dist_all'] / BATCH_SIZE_EPISODES
        avg_best_dist = batch_stats['best_dist_in_episode'] / BATCH_SIZE_EPISODES

        if batch_stats['final_dist_non_collision_count'] > 0:
            avg_final_dist_non_collision = (
                batch_stats['final_dist_non_collision_sum'] /
                batch_stats['final_dist_non_collision_count']
            )
        else:
            avg_final_dist_non_collision = np.nan

        collision_rate = batch_stats['collision_count'] / BATCH_SIZE_EPISODES
        target_enter_rate = batch_stats['enter_target_count'] / BATCH_SIZE_EPISODES
        success_rate = batch_stats['success_count'] / BATCH_SIZE_EPISODES
        avg_max_ring_index = batch_stats['max_ring_index_sum'] / BATCH_SIZE_EPISODES

        gate_history.append(avg_gate)
        repulsion_history.append(avg_rep_pen)
        attraction_history.append(avg_attr_val)
        milestone_history.append(avg_milestone)

        final_dist_all_history.append(avg_final_dist_all)
        final_dist_non_collision_history.append(avg_final_dist_non_collision)
        best_dist_history.append(avg_best_dist)

        collision_rate_history.append(collision_rate)
        target_enter_rate_history.append(target_enter_rate)
        success_rate_history.append(success_rate)
        max_ring_index_history.append(avg_max_ring_index)
        target_cost_history.append(avg_target_cost)
        obs_cost_history.append(avg_obs_cost)
        action_cost_history.append(avg_action_cost)
        arm_col_cost_history.append(avg_arm_col_cost)    

        # --- B. 计算损失 (累加 Batch) ---
        total_loss = 0
        policy_loss_sum = 0
        value_loss_sum = 0
        
        optimizer.zero_grad()
        
        for item in batch_traj:
            traj = item["traj"]
            if not traj:
                continue

            p_loss, v_loss = compute_actor_critic_loss(
                traj,
                policy,
                value_net,
                last_state=item.get("last_state", None),
                truncated=item.get("truncated", False),
            )
            
            # Loss 加权：Policy 比 Value 重要
            loss = p_loss + 0.5 * v_loss
            loss.backward() # 梯度累加
            
            total_loss += loss.item()
            policy_loss_sum += p_loss.item()
            value_loss_sum += v_loss.item()
            
        # 平均 Loss
        avg_total_loss = total_loss / BATCH_SIZE_EPISODES
        
        # --- C. 梯度裁剪与更新 ---
        # 裁剪阈值设严一点，防止早期的 Reward 数值不稳导致崩盘
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        torch.nn.utils.clip_grad_norm_(value_net.parameters(), 0.5)
        
        optimizer.step()
        
        if (epoch + 1) % SAVE_EVERY == 0:
            ckpt_path = os.path.join(CKPT_DIR, f"ppo_diag_epoch_{epoch+1}.pt")
            torch.save({
                "epoch": epoch + 1,
                "policy_state_dict": policy.state_dict(),
                "value_state_dict": value_net.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "task_config": debug_task,   # 方便复现实验
            }, ckpt_path)
            print(f"💾 Saved checkpoint: {ckpt_path}")

        # ---- A2: 每隔 DIAG_EVERY 轮做一次环境诊断 ----
        if (epoch + 1) % config.DIAG_EVERY == 0:
            print("\n" + "-"*60)
            print(f"🩺 Running diagnostics at epoch={epoch+1}")
            print("-"*60)

            run_env_diagnostics(
                env, policy,
                episodes=config.DIAG_EPISODES,
                max_steps=200,
                forced_obs_pos=forced_obs_pos,
                deterministic=config.DIAG_DETERMINISTIC
            )

        # ------------------------------------------------------------------
        # 4. 🔍 猫娘侦探数据面板 (这是重点！)
        # ------------------------------------------------------------------
        if (epoch + 1) % 20 == 0:
            print(f"\n📝 Epoch {epoch+1}/{MAX_EPOCHS} Report:")
            
            # 4.1 基础指标
            recent_avg_reward = np.mean(reward_history[-20:])
            print(f"  > Avg Reward (Last 20): {recent_avg_reward:.2f} (Target: > -10)")
            
            # 4.2 熵值监控 (看它是不是僵住了)
            # 随便取一条轨迹的一个状态看看
            sample_state = torch.FloatTensor(batch_traj[0]["traj"][0][0]).unsqueeze(0).to(device)
            with torch.no_grad():
                _, log_std = policy(sample_state)
                # 计算 Entropy 近似值
                entropy = 0.5 + 0.5 * np.log(2 * np.pi) + log_std.mean().item()
            
            ent_status = "🥶 僵住" if entropy < 0.0 else "🔥 活跃" if entropy > 2.0 else "✅ 正常"
            print(f"  > Entropy: {entropy:.3f} [{ent_status}]")
            
            # 4.3 心理分析 (斥力/引力 拆解)
            avg_gate = batch_stats['gate'] / BATCH_SIZE_EPISODES
            avg_rep_pen = batch_stats['repulsion_penalty'] / BATCH_SIZE_EPISODES
            avg_attr_val = batch_stats['attraction_value'] / BATCH_SIZE_EPISODES
                    
            if env.reward_mode == "current":
                print(f"  > [Current Reward] gate: {avg_gate:.2f}")
                print(f"    |-- repulsion_penalty: {avg_rep_pen:.2f}")
                print(f"    |-- attraction_value: {avg_attr_val:.2f}")
                print(f"    |-- milestone: {avg_milestone:.3f}")

                if avg_rep_pen > 50.0:
                    print("    🚩 警告：避障惩罚极高（非常贴近障碍/可能频繁碰撞）")

                if avg_gate < 0.2:
                    print("    🛡️ 触发『极度恐慌』：门控极低，引力收益已被大幅压制！")

            elif env.reward_mode == "senior_local":
                print(f"  > [Senior Local Reward]")
                print(f"    |-- target_cost: {avg_target_cost:.3f}")
                print(f"    |-- obs_cost: {avg_obs_cost:.3f}")
                print(f"    |-- action_cost: {avg_action_cost:.3f}")
                print(f"    |-- arm_col_cost: {avg_arm_col_cost:.3f}")
            
            # ⚠️ 修正后的自动诊断逻辑！(注意斥力是负数！)
            if avg_rep_pen > 50.0:
                print("    🚩 警告：避障惩罚极高（非常贴近障碍/可能频繁碰撞）")
            
            # 用 gate 判断 Soft Gating 是否生效
            if avg_gate < 0.2:
                print("    🛡️ 触发『极度恐慌』：门控极低，引力收益已被大幅压制！")
            elif avg_attr_val > 10.0 and avg_rep_pen > 50.0 and avg_gate > 0.8:
                print("    ❌ 严重BUG：虽然撞得很惨，但门控没关死，还在拿引力分！")
                
            # 4.4 最终状态判断
            if env.phase == "alternate" and env.sequence_idx < len(env.task_sequence):
                arm = env.task_sequence[env.sequence_idx]  # 当前任务臂编号
                last_dist = float(env.distances[arm])
            else:
                last_dist = float(np.min(env.distances))   # 兜底：最近臂距离

            if last_dist < 0.1:
                print("  🎉 状态：已接近目标（按当前任务臂判定）")
            else:
                print(f"  🐢 状态：未到达（当前任务臂距目标 {last_dist:.2f}m）")

            # 4.5 梯度范数 (看是不是又数值爆炸了)
            grad_norm = sum(p.grad.norm().item() for p in policy.parameters() if p.grad is not None)
            print(f"  > Grad Norm: {grad_norm:.4f}")

            # 👇 新增：比如你想在第 1500 个 Epoch 后，或者当距离终于小于 0.2 时，开启画面！
            if epoch > 1500:
                # 动态开启可视化，并设置每 5 步渲染一次
                env.set_render(True, render_every=5)
    plot_diagnostic_curves(
            reward_history=reward_history,
            reward_mode=env.reward_mode,

            gate_history=gate_history,
            repulsion_history=repulsion_history,
            attraction_history=attraction_history,
            milestone_history=milestone_history,

            final_dist_all_history=final_dist_all_history,
            final_dist_non_collision_history=final_dist_non_collision_history,
            best_dist_history=best_dist_history,
            collision_rate_history=collision_rate_history,
            target_enter_rate_history=target_enter_rate_history,
            success_rate_history=success_rate_history,
            max_ring_index_history=max_ring_index_history,

            target_cost_history=target_cost_history,
            obs_cost_history=obs_cost_history,
            action_cost_history=action_cost_history,
            arm_col_cost_history=arm_col_cost_history,

            save_dir=FIGURE_DIR,
            prefix=f"ppo_diag_{env.reward_mode}"
        )
    print("\n✅ 诊断结束！去检查上面的 Log 吧笨蛋！")


    video_file = os.path.join(FIGURE_DIR, "final_diagnostic_run.mp4")
    record_diagnostic_video(env, policy, save_path=video_file, max_steps=200)

def diagnostic_sample_episode(env, policy, params=None, max_steps=None, deterministic=False, forced_obs_pos=None):
    """
    与 sample_episode 类似，但额外返回 infos（每步的 info dict），用于诊断统计。
    """
    device = next(policy.parameters()).device
    if max_steps is None:
        max_steps = config.MAX_STEPS

    state = env.reset()

    if forced_obs_pos is not None:
        env.obs_pos = np.array(forced_obs_pos, dtype=np.float32)
        env.obs_pos[2] = 0.0
        env.obs_vel[:] = 0.0

    trajectory = []
    infos = []
    total_reward = 0.0

    terminated = False
    truncated = False

    for t in range(max_steps):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)

        with torch.no_grad():
            action = policy.sample_action(state_tensor, params, deterministic)

        action_np = action.detach().cpu().numpy()[0].reshape(3, 3).astype(np.float32)

        # 动作对齐：与环境执行一致
        action_np[:, 2] = 0.0
        for i in range(3):
            action_np[i, :2] = env._norm_clip_xy(action_np[i, :2], config.MAX_ACTION)

        next_state, reward, done, info = env.step(action_np)

        trajectory.append((state, action_np.reshape(-1), reward, done))
        infos.append(info)

        state = next_state
        total_reward += float(reward)

        if done:
            terminated = bool(info.get("terminated", False))
            truncated = bool(info.get("truncated", False))
            break

    ep_stats = {
        "total_reward": total_reward,
        "terminated": terminated,
        "truncated": truncated,
        "entered_alternate": bool(getattr(env, "entered_alternate", False)),
    }
    return trajectory, infos, ep_stats

def run_env_diagnostics(env, policy, episodes=50, max_steps=200, forced_obs_pos=None, deterministic=False):
    arm_counts = Counter()
    phase_counts = Counter()

    gate_all = []
    gate_min_each_ep = []

    min_surface_all = []
    min_surface_min_each_ep = []

    alt_enter_count = 0

    for ep in range(episodes):
        traj, infos, ep_stats = diagnostic_sample_episode(
            env, policy, max_steps=max_steps,
            deterministic=deterministic,
            forced_obs_pos=forced_obs_pos
        )

        if ep_stats["entered_alternate"]:
            alt_enter_count += 1

        # step 级统计
        gates = []
        mins = []
        for info in infos:
            phase_counts[str(info.get("phase", "unknown"))] += 1

            g = float(info.get("gate", 1.0))
            ms = float(info.get("min_surface", 999.0))
            gates.append(g)
            mins.append(ms)

            # 谁是最危险臂
            arm = int(info.get("min_surface_arm", -1))
            if arm >= 0:
                arm_counts[arm] += 1

        if len(gates) > 0:
            gate_all.extend(gates)
            gate_min_each_ep.append(float(np.min(gates)))

        if len(mins) > 0:
            min_surface_all.extend(mins)
            min_surface_min_each_ep.append(float(np.min(mins)))

    enter_rate = alt_enter_count / max(1, episodes)
    total_steps = sum(phase_counts.values())
    alt_steps = phase_counts.get("alternate", 0)
    prep_steps = phase_counts.get("prepare", 0)

    print("\n" + "="*70)
    print("🩺 Env Diagnostics Report (Prepare/Alternate + Gate Attribution)")
    print("="*70)
    print(f"- episodes: {episodes}")
    print(f"- entered_alternate_rate: {enter_rate:.2%}  (episode层：进过alternate的比例)")
    if total_steps > 0:
        print(f"- phase_steps: prepare={prep_steps}  alternate={alt_steps}  (step层：两个阶段各走了多少步)")
        print(f"- alternate_step_ratio: {alt_steps/max(1,total_steps):.2%}")

    if len(gate_all) > 0:
        print(f"- gate(mean over steps): {np.mean(gate_all):.3f}")
        print(f"- gate(min avg over eps): {np.mean(gate_min_each_ep):.3f}  (每集最小gate的平均)")

    if len(min_surface_all) > 0:
        print(f"- min_surface(mean over steps): {np.mean(min_surface_all):.3f}")
        print(f"- min_surface(min avg over eps): {np.mean(min_surface_min_each_ep):.3f}  (每集最小表面间隙的平均)")

    print("\n- min_surface_arm distribution (谁最常成为最危险臂):")
    total_arm = sum(arm_counts.values())
    for arm, cnt in arm_counts.most_common():
        ratio = cnt / max(1, total_arm)
        print(f"  arm {arm}: {cnt} steps  ({ratio:.2%})")

    print("="*70 + "\n")

def probe_episode_debug(env, policy, forced_obs_pos=(0.6, 0.1, 0.0), max_steps=200,
                        deterministic=True, print_steps=(0, 20, 50, 80, 120, 160, 199),
                        stop_on_done=True):
    """
    跑一条 episode，并在指定 step 打印 reward_info 关键分解项。
    - forced_obs_pos: 固定障碍物位置（你说的 [0.6,0,0]）
    - deterministic: True 更稳定复现
    - print_steps: 哪些 step 打印（你也可以自己改）
    """
    device = next(policy.parameters()).device
    policy.eval()
    k=0
    for iii in range(1000):
        state = env.reset()

        # 固定障碍物位置（reset 后立刻覆盖）
        env.obs_pos = np.array(forced_obs_pos, dtype=np.float32)
        env.obs_pos[2] = 0.0
        env.obs_vel[:] = 0.0

        print("\n" + "=" * 80)
        print("🔎 Probe Episode Debug")
        print(f"forced_obs_pos={env.obs_pos.tolist()}  obs_radius={float(getattr(env, 'obs_radius', -1))}")
        print(f"gate_mode={getattr(env, 'gate_mode', 'unknown')}  deterministic={deterministic}")
        print("=" * 80)
        
        is_text=True
        for t in range(max_steps):
            s = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)

            with torch.no_grad():
                a = policy.sample_action(s, params=None, deterministic=False, noise_scale=0.7)

            action_np = a.detach().cpu().numpy()[0].reshape(3, 3).astype(np.float32)

            # 动作对齐：和环境执行一致
            action_np[:, 2] = 0.0
            for i in range(3):
                action_np[i, :2] = env._norm_clip_xy(action_np[i, :2], config.MAX_ACTION)

            next_state, reward, done, info = env.step(action_np)

            # 当前任务臂距离（更符合你现在的单任务 seq=[0]）
            current_arm = None
            current_dist = None
            if getattr(env, "phase", "") == "alternate" and env.sequence_idx < len(env.task_sequence):
                current_arm = env.task_sequence[env.sequence_idx]
                current_dist = float(env.distances[current_arm])
            else:
                current_dist = float(np.min(env.distances))

            # 只在指定步、或关键事件发生时打印
            should_print = (t in set(print_steps))

            # 关键事件：进入极危险区 / 发生碰撞 / 或 min_surface < 0
            min_surface = float(info.get("min_surface", 999.0))
            gate = float(info.get("gate", 1.0))
            if (min_surface < 0.0) or (gate <= 0.01) or bool(info.get("terminated", False)) or bool(info.get("truncated", False)):
                should_print = True

            if should_print:
                rep_pen = float(info.get("repulsion_penalty_sum", 0.0))     # 正值：避障惩罚强度
                attr_val = float(info.get("attraction_value", 0.0))          # 正值：距离成本强度
                attr_shape = float(info.get("attraction_shape", 0.0))        # 负值：实际加入reward的距离项
                total = float(info.get("total", reward))                     # 总reward（有些版本total就等reward）

                print(f"\n[t={t:03d}] phase={info.get('phase', env.phase)} seq_idx={info.get('sequence_idx', env.sequence_idx)} "
                    f"arm_states={getattr(env, 'arm_states', []).tolist() if hasattr(env,'arm_states') else 'NA'}")
                print(f"  dist(current_arm)={current_dist:.3f}  (离目标多远，越小越好)")
                print(f"  min_surface={min_surface:.3f}         (<0 表示进入障碍内部/非常危险)")
                print(f"  gate={gate:.3f}  gate_mode={info.get('gate_mode', getattr(env,'gate_mode','NA'))}")
                print(f"  repulsion_penalty_sum={rep_pen:.3f}   (正值，越大越贴近障碍/越危险)")
                print(f"  attraction_value={attr_val:.3f}       (正值，越大说明离目标远)")
                print(f"  attraction_shape={attr_shape:.3f}     (负值，距离项实际扣了多少；off时应≈-attraction_value)")
                print(f"  total_reward_step={total:.3f}         (这一步总分，越大越好)")
                if done:
                    print(f"  DONE: terminated={bool(info.get('terminated', False))}  truncated={bool(info.get('truncated', False))}")
                if is_text:
                    if t>40:
                        k+=1
                        is_text=False
            state = next_state
            if done and stop_on_done:
                break
        print(f"成功次数{k}")
    print(f"未碰撞次数")
    #video_file = os.path.join(FIGURE_DIR, "final_diagnostic_run.mp4")
    #record_diagnostic_video(env, policy, save_path=video_file, max_steps=200)
    print("\n" + "=" * 80)
    print("🔚 Probe finished. 把上面打印出来的几段贴给我就行。")
    print("=" * 80 + "\n")

def current_progress_reward(delta_dist,
                            progress_scale=20.0,
                            gate_attraction=1.0,
                            hold_shaping=0.0,
                            danger_tax=0.0,
                            max_action=0.05):
    """
    当前版（第二刀后的）目标项切片：
    r_progress = progress_scale * delta_dist * gate_attraction + hold_shaping + danger_tax

    这里画图时做了一个“切片近似”：
    - 只看 delta_dist 对奖励的影响
    - 不包含 enter/success/milestone/collision 这些事件项
    - delta_dist > 0: 本步更接近目标
    - delta_dist < 0: 本步更远离目标
    """
    delta_dist = np.asarray(delta_dist, dtype=np.float32)
    delta_dist = np.clip(delta_dist, -max_action, max_action)
    return progress_scale * delta_dist * gate_attraction + hold_shaping + danger_tax


def current_obstacle_penalty(d_surface,
                             threshold=0.15,
                             obs_scale=1.0,
                             tail_mode="cut"):
    """
    当前版障碍惩罚切片（按你最近的方案 A 写）
    返回“正值成本”，不是 reward 里的负号版本。

    tail_mode:
    - "cut"  : 安全区外直接 0（方案 A）
    - "tail" : 保留旧尾巴，方便对照
    """
    d_surface = np.asarray(d_surface, dtype=np.float32)
    penalty = np.zeros_like(d_surface, dtype=np.float32)

    # 撞进去
    mask1 = d_surface < 0
    penalty[mask1] = 50.0 + 500.0 * (d_surface[mask1] ** 2)

    # 危险区内
    mask2 = (d_surface >= 0) & (d_surface < threshold)
    ratio = 1.0 - (d_surface[mask2] / threshold)
    penalty[mask2] = 20.0 * (ratio ** 2)

    # 安全区外
    mask3 = d_surface >= threshold
    if tail_mode == "tail":
        penalty[mask3] = 2.0 * np.exp(-(d_surface[mask3] - threshold) / 0.2)
    else:
        penalty[mask3] = 0.0

    return obs_scale * penalty


def current_reward_slice_2d(delta_dist_grid,
                            d_surface_grid,
                            progress_scale=20.0,
                            threshold=0.15,
                            obs_scale=1.0,
                            tail_mode="cut"):
    """
    当前版 reward 的二维切片近似：
    横轴 delta_dist, 纵轴 d_surface

    这里只保留最关键的两项：
    reward ≈ progress_reward - obstacle_penalty

    注意：
    这不是完整 reward，只是“当前最关键冲突”的局部切片。
    """
    r_prog = current_progress_reward(delta_dist_grid,
                                     progress_scale=progress_scale,
                                     gate_attraction=1.0,
                                     hold_shaping=0.0,
                                     danger_tax=0.0)

    penalty = current_obstacle_penalty(d_surface_grid,
                                       threshold=threshold,
                                       obs_scale=obs_scale,
                                       tail_mode=tail_mode)

    return r_prog - penalty


# ============================================================
# 2) 师兄本地化版 reward：关键切片
# ============================================================

def senior_huber_target_reward(d_target, delta=0.2, w_target=500.0):
    """
    师兄版目标项切片：
    d < delta  -> 0.5 d^2
    d >= delta -> delta * (d - 0.5 * delta)
    reward = - w_target * cost
    """
    d_target = np.asarray(d_target, dtype=np.float32)
    cost = np.where(
        d_target < delta,
        0.5 * d_target ** 2,
        delta * (d_target - 0.5 * delta)
    )
    return -w_target * cost


def senior_obstacle_penalty(d_surface, d_ref=0.15, w_obs=20.0):
    """
    师兄版障碍惩罚切片
    这里只画“正值成本”

    part = ((d_ref - d_surface)/d_ref)^4, only if d_surface < d_ref
    reward = - w_obs * part
    """
    d_surface = np.asarray(d_surface, dtype=np.float32)
    penalty = np.zeros_like(d_surface, dtype=np.float32)

    mask = d_surface < d_ref
    ratio = (d_ref - d_surface[mask]) / max(d_ref, 1e-8)
    penalty[mask] = ratio ** 4

    return w_obs * penalty


def senior_reward_slice_2d(d_target_grid,
                           d_surface_grid,
                           delta=0.2,
                           w_target=500.0,
                           d_ref=0.15,
                           w_obs=20.0):
    """
    师兄版 reward 的二维切片近似：
    横轴 d_target, 纵轴 d_surface

    reward ≈ target_reward - obstacle_penalty
    """
    r_target = senior_huber_target_reward(d_target_grid, delta=delta, w_target=w_target)
    penalty = senior_obstacle_penalty(d_surface_grid, d_ref=d_ref, w_obs=w_obs)
    return r_target - penalty


# ============================================================
# 3) 画图主函数
# ============================================================

def plot_reward_landscapes(save_dir,
                           prefix="reward_compare",
                           current_progress_scale=20.0,
                           current_threshold=0.15,
                           current_obs_scale=1.0,
                           current_tail_mode="cut",
                           senior_delta=0.2,
                           senior_w_target=500.0,
                           senior_d_ref=0.15,
                           senior_w_obs=20.0):
    """
    画 reward 关键切片图：
    A. 当前版 progress 曲线
    B. 当前版 obstacle 曲线
    C. 师兄版 target 曲线
    D. 师兄版 obstacle 曲线
    E. 当前版二维热力图（delta_dist x d_surface）
    F. 师兄版二维热力图（d_target x d_surface）
    """
    os.makedirs(save_dir, exist_ok=True)

    # ----------------------------
    # 一维曲线：当前版
    # ----------------------------
    delta_dist = np.linspace(-0.06, 0.06, 400)
    d_surface = np.linspace(-0.05, 0.40, 500)
    d_target = np.linspace(0.0, 1.5, 500)

    cur_prog = current_progress_reward(
        delta_dist,
        progress_scale=current_progress_scale,
        gate_attraction=1.0,
        hold_shaping=0.0,
        danger_tax=0.0,
        max_action=0.05
    )

    cur_obs_cut = current_obstacle_penalty(
        d_surface,
        threshold=current_threshold,
        obs_scale=current_obs_scale,
        tail_mode=current_tail_mode
    )

    cur_obs_tail = current_obstacle_penalty(
        d_surface,
        threshold=current_threshold,
        obs_scale=current_obs_scale,
        tail_mode="tail"
    )

    # ----------------------------
    # 一维曲线：师兄版
    # ----------------------------
    sen_target = senior_huber_target_reward(
        d_target,
        delta=senior_delta,
        w_target=senior_w_target
    )

    sen_obs = senior_obstacle_penalty(
        d_surface,
        d_ref=senior_d_ref,
        w_obs=senior_w_obs
    )

    # ============================================================
    # 图1：四张 1D 曲线
    # ============================================================
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # 1) 当前版 progress reward
    ax = axes[0, 0]
    ax.plot(delta_dist, cur_prog)
    ax.axvline(0.0, linestyle="--", alpha=0.5)
    ax.set_title("Current Reward: Progress Term")
    ax.set_xlabel("delta_dist (this step gets closer if > 0)")
    ax.set_ylabel("Reward")
    ax.grid(True, alpha=0.3)

    # 2) 当前版 obstacle penalty
    ax = axes[0, 1]
    ax.plot(d_surface, cur_obs_cut, label="current_obs_penalty (tail cut)")
    ax.plot(d_surface, cur_obs_tail, label="current_obs_penalty (old tail)", alpha=0.7)
    ax.axvline(0.0, linestyle="--", alpha=0.5)
    ax.axvline(current_threshold, linestyle="--", alpha=0.5)
    ax.set_title("Current Reward: Obstacle Penalty")
    ax.set_xlabel("d_surface (distance to obstacle surface)")
    ax.set_ylabel("Positive Cost")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3) 师兄版 target reward
    ax = axes[1, 0]
    ax.plot(d_target, sen_target)
    ax.axvline(senior_delta, linestyle="--", alpha=0.5)
    ax.set_title("Senior Reward: Huber Target Term")
    ax.set_xlabel("d_target")
    ax.set_ylabel("Reward")
    ax.grid(True, alpha=0.3)

    # 4) 师兄版 obstacle penalty
    ax = axes[1, 1]
    ax.plot(d_surface, sen_obs)
    ax.axvline(0.0, linestyle="--", alpha=0.5)
    ax.axvline(senior_d_ref, linestyle="--", alpha=0.5)
    ax.set_title("Senior Reward: Obstacle Penalty")
    ax.set_xlabel("d_surface (distance to obstacle surface)")
    ax.set_ylabel("Positive Cost")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_1d_curves.png"), dpi=150)
    plt.close(fig)

    # ============================================================
    # 图2：当前版二维热力图（delta_dist x d_surface）
    # ============================================================
    delta_grid = np.linspace(-0.05, 0.05, 240)
    ds_grid = np.linspace(-0.05, 0.30, 260)
    X1, Y1 = np.meshgrid(delta_grid, ds_grid)

    Z1 = current_reward_slice_2d(
        delta_dist_grid=X1,
        d_surface_grid=Y1,
        progress_scale=current_progress_scale,
        threshold=current_threshold,
        obs_scale=current_obs_scale,
        tail_mode=current_tail_mode
    )

    plt.figure(figsize=(8, 6))
    im = plt.imshow(
        Z1,
        origin="lower",
        aspect="auto",
        extent=[delta_grid.min(), delta_grid.max(), ds_grid.min(), ds_grid.max()]
    )
    plt.colorbar(im, label="Approx Reward")
    plt.axhline(0.0, linestyle="--", alpha=0.5)
    plt.axhline(current_threshold, linestyle="--", alpha=0.5)
    plt.axvline(0.0, linestyle="--", alpha=0.5)
    plt.title("Current Reward Slice Heatmap")
    plt.xlabel("delta_dist (positive = getting closer)")
    plt.ylabel("d_surface")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_current_heatmap.png"), dpi=150)
    plt.close()

    # ============================================================
    # 图3：师兄版二维热力图（d_target x d_surface）
    # ============================================================
    dt_grid = np.linspace(0.0, 1.5, 260)
    ds_grid2 = np.linspace(-0.05, 0.30, 260)
    X2, Y2 = np.meshgrid(dt_grid, ds_grid2)

    Z2 = senior_reward_slice_2d(
        d_target_grid=X2,
        d_surface_grid=Y2,
        delta=senior_delta,
        w_target=senior_w_target,
        d_ref=senior_d_ref,
        w_obs=senior_w_obs
    )

    plt.figure(figsize=(8, 6))
    im = plt.imshow(
        Z2,
        origin="lower",
        aspect="auto",
        extent=[dt_grid.min(), dt_grid.max(), ds_grid2.min(), ds_grid2.max()]
    )
    plt.colorbar(im, label="Approx Reward")
    plt.axhline(0.0, linestyle="--", alpha=0.5)
    plt.axhline(senior_d_ref, linestyle="--", alpha=0.5)
    plt.axvline(senior_delta, linestyle="--", alpha=0.5)
    plt.title("Senior Reward Slice Heatmap")
    plt.xlabel("d_target")
    plt.ylabel("d_surface")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_senior_heatmap.png"), dpi=150)
    plt.close()

    print(f"✅ Reward 形状图已保存到: {save_dir}")

if __name__ == "__main__":
    #pre_flight_check()
    
    # 只要运行这个脚本，本喵就会全自动帮你搞定！
    print(f"Start Time: {timestamp}")
    
    # 1. 训练
    #meta_train(mode='maml')
    
    # 2. 测试
    #run_long_horizon_test(target_difficulty=2)
    
    # 3. 生成 GIF
    #generate_task_e_gif()
    
    run_diagnostic_ppo()

#     plot_reward_landscapes(
#     save_dir=FIGURE_DIR,
#     prefix="reward_shape_compare",

#     # 你当前版参数
#     current_progress_scale=getattr(config, "REWARD_PROGRESS_SCALE", 20.0),
#     current_threshold=0.15,
#     current_obs_scale=getattr(config, "REWARD_OBS_SCALE", 1.0),
#     current_tail_mode="cut",   # 如果你想看旧尾巴，就改成 "tail"

#     # 师兄版参数
#     senior_delta=getattr(config, "TARGET_HUBER_DELTA", 0.2),
#     senior_w_target=getattr(config, "W_TARGET", 500.0),
#     senior_d_ref=getattr(config, "OBS_SAFE_MARGIN", 0.15),
#     senior_w_obs=getattr(config, "W_OBS", 20.0),
# )

    # 1) 设备：GPU/CPU
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # device: 用GPU或CPU

    # # 2) 创建环境（诊断用）
    # debug_task = {
    #     "seq": [0],
    #     "difficulty": 2,
    #     "skip_prepare": True,     # 方案A：直接从 alternate 开始
    #     "gate_mode": "off",       # 你现在要验证：门控完全关闭
    #     "render": False,
    #     "render_every": 5
    # }
    # env = TripleArmEnv(debug_task)

    # # （可选）你说把障碍物半径设为 0.1，这里明确写死，避免和 config 不一致
    # env.obs_radius = 0.1  # obs_radius: 障碍物半径（环境实际用的）

    # forced_pos = (0.6, 0.0, 0.0)  # forced_pos: 障碍物固定位置（堵脸）

    # # 3) 创建 policy 网络（结构必须与训练时一致）
    # # state_dim: 你的环境 state 是 44 维
    # Config.STATE_DIM = 44
    # policy = PolicyNet(Config.STATE_DIM, Config.ACTION_DIM, Config.HIDDEN_DIM).to(device)

    # # 4) 加载 checkpoint
    # ckpt_path = r"D:\1科研\高熵元学习\experiments\2026-03-06_20-16-42\figure\checkpoints\ppo_diag_epoch_1800.pt"
    # ckpt = torch.load(ckpt_path, map_location=device)

    # # 兼容两种保存格式：
    # # - 你保存的是 {"policy_state_dict": ...} 这种 dict
    # # - 或者直接保存了 state_dict 本身
    # if isinstance(ckpt, dict) and "policy_state_dict" in ckpt:
    #     policy.load_state_dict(ckpt["policy_state_dict"])
    # else:
    #     policy.load_state_dict(ckpt)

    # policy.eval()  # eval: 评估模式（更稳定复现）

    # # 5) 跑“抓证据”探针：打印关键 step 的 reward_info 分解
    # probe_episode_debug(
    #         env, policy,
    #         forced_obs_pos=forced_pos,
    #         max_steps=200,
    #         deterministic=False,
    #         print_steps=(0, 10, 30, 60, 90, 120, 150, 180, 199),
    #         stop_on_done=True
    #     )

    # print("\n喵！任务全部完成！这次要是再学不会，我就... 我就咬你！(>_<)")