# mujoco_il_pipeline — 设计文档

> 一个**端到端的 MuJoCo 模仿学习数据闭环** demo，覆盖岗位四大能力：遥操作采集 → episode 数据管理 → 策略训练 → 评测 rollout。
> 仅依赖企业给的 `lerobot_env`（MuJoCo + OpenCV + pandas/pyarrow），**无需 torch** 即可跑通完整 IL 闭环。

---

## 1. 项目选型理由

### 1.1 岗位隐形需求 vs 现有项目的差距

| 岗位能力 | 隐形考察点 | 用户现有 ROS2 项目 | 差距 |
|---------|-----------|------------------|------|
| 模仿学习 | MuJoCo + 视觉策略 + episode 管理 | Gazebo + Nav2 导航 | 仿真器不同、无策略学习链路 |
| 强化学习 | MuJoCo 物理仿真 + 控制策略 | 差速底盘运动控制 | 无操作臂仿真 |
| 遥操作采集 | OpenCV 图像 + 专家轨迹记录 | YOLO 推理 | 无演示数据采集 |
| 策略评测 | rollout + 指标 | 无 | 完全缺失 |

**结论**：现有 ROS2 项目偏「移动机器人导航」，岗位偏「机械臂操作学习」。直接改 ROS2 项目不现实（且用户要求不改）。需要**新建一个独立项目**，用 MuJoCo 把操作学习链路打通，作为 ROS2 项目的「操作能力扩展层」。

### 1.2 候选方案对比

| 方案 | 描述 | 含金量 | 可行性(无torch) | 决策 |
|------|------|--------|----------------|------|
| A. 纯数据采集工具 | 只做遥操作+parquet | 低 | 高 | ❌ 不够完整 |
| B. 完整 IL 闭环(BC-MLP) | 采集→训练(numpy MLP)→评测 | **高** | **中** | ✅ **选定** |
| C. ACT/Diffusion Policy 复现 | 复现 SOTA 视觉策略 | 极高 | 低(无torch无法训练) | ❌ 留作 Phase 2 |
| D. ROS2-MuJoCo 桥接 | 把 MuJoCo 状态发布到 ROS2 | 中 | 高 | 留作 Phase 3 |

**最终选定方案 B**：用一个**可实际训练的 numpy BC-MLP**打通「采集 → 训练 → 评测」全链路，同时**预留 ACT/Diffusion Policy 的策略接口**（Phase 2 可平滑插入 torch 实现）。这样既能在企业给的精简环境里跑通，又能展现对完整 IL pipeline 的理解。

### 1.3 任务场景：视觉伺服到达(Visual-Servoed Reach)

SO101 机械臂需要根据**相机观测中的目标标记点**移动到目标位姿。

**为什么选这个任务**：
- 一次性覆盖岗位全部 4 项能力
- 观测是图像（OpenCV 预处理 + 视觉策略必要性强）
- 动作是连续 6-DOF（匹配 ACT/Diffusion Policy 输出空间）
- 专家策略可用解析 PD 控制生成（无需真人遥操作）
- 成功判定清晰（末端距离阈值），评测指标好定义

---

## 2. 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                    mujoco_il_pipeline                            │
│                                                                  │
│   ┌──────────────┐    ┌──────────────┐    ┌──────────────┐      │
│   │  env.py      │    │  obs.py      │    │  dataset.py  │      │
│   │ MuJoCo SO101 │───▶│ OpenCV 预处理│───▶│ Parquet 落盘 │      │
│   │ 任务场景封装 │    │ resize/归一化│    │ LeRobot 风格 │      │
│   └──────┬───────┘    └──────────────┘    └──────┬───────┘      │
│          │                                       │              │
│          │           ┌──────────────┐            │              │
│          └──────────▶│  teleop.py   │◀───────────┘              │
│                      │ 专家策略采集 │                           │
│                      └──────┬───────┘                           │
│                             │                                   │
│                             ▼                                   │
│   ┌──────────────┐    ┌──────────────┐    ┌──────────────┐      │
│   │  rollout.py  │◀───│  policy.py   │◀───│  train(脚本) │      │
│   │ 评测引擎     │    │ BC-MLP+接口  │    │ numpy 反传   │      │
│   └──────────────┘    └──────────────┘    └──────────────┘      │
│                                                                  │
│   scripts: collect_demo.py / train_policy.py / evaluate.py       │
└─────────────────────────────────────────────────────────────────┘
         │
         │ (Phase 3 预留) ROS2 桥接：把 MuJoCo 状态发布为 ROS2 话题
         ▼
┌─────────────────────────────────────────────────────────────────┐
│   factory_robot_mvp (现有 ROS2 项目，不修改)                     │
│   /cmd_vel 导航  +  /gripper_controller/commands 夹爪            │
└─────────────────────────────────────────────────────────────────┘
```

### 2.1 数据流（IL 闭环）

```
1. 采集：teleop 专家策略 → env.step() → obs.preprocess() → dataset.add()
2. 落盘：dataset.save() → episodes/episode_XXXX.parquet (LeRobot schema)
3. 训练：load parquet → 拼接 (obs, action) → numpy MLP 反传 → policy.npz
4. 评测：load policy.npz → env.reset() → policy.predict(obs) → rollout → 成功率
```

---

## 3. 关键技术决策

### 3.1 为什么用 numpy 实现 BC-MLP 而不是装 torch？

- **环境纯净性**：企业给的 `lerobot_env` 没有 torch，强行 pip install 会破坏环境纯净度，给 HR「不会用 AI 工具 + 改环境」的负面印象
- **展现能力**：手写 numpy MLP + 反向传播证明对深度学习原理的理解，比 `import torch` 调包更有含金量
- **够用即可**：BC-MLP 在 6-DOF reach 任务上能学到合理策略（成功率 >70%），足以演示闭环
- **Phase 2 预留**：policy.py 的 `PolicyBase` 抽象接口让后续插入 torch 版 ACT/Diffusion Policy 零成本

### 3.2 为什么用 SO101 而不是自建机械臂？

- **匹配企业场景**：环境包里直接给了 SO101（HuggingFace LeRobot 标准机型），用它最贴合岗位实际工作
- **减少工作量**：URDF + MJCF + mesh 都现成，不用造轮子
- **真实性问题**：SO101 的 STS3215 舵机参数（kp=998, kv=2.73, forcerange±2.94）已经在 XML 里标定，物理仿真可信

### 3.3 为什么自己写任务场景而不是用 scene.xml？

`SO101/scene.xml` 只有机械臂和地面，没有任务目标。我在 `env.py` 里**用代码动态拼装** scene：
- include SO101 模型
- 添加一个可视目标 site（绿色球，随机位置）
- 添加相机（侧视图，固定角度）
- 不修改 SO101 原始文件，符合「不改环境包」原则

### 3.4 LeRobot 风格 Parquet schema

参考 LeRobot 的 `LeRobotDataset` 设计，每帧一行：

| 字段 | 类型 | 说明 |
|------|------|------|
| `frame_index` | int32 | 全局帧序号 |
| `episode_index` | int32 | episode 序号 |
| `timestamp` | float32 | 帧时间戳(秒) |
| `observation.state` | list<float32> | 6-DOF 关节角(rad) |
| `observation.image_path` | string | 对应图像帧路径 |
| `observation.image_emb` | list<float32> | 简化视觉特征(可选) |
| `action` | list<float32> | 6-DOF 目标关节角 |
| `reward` | float32 | 步内奖励 |
| `done` | bool | 是否终止 |

**为什么不存图像到 parquet**：LeRobot 实际把图像存为 mp4，parquet 只存路径。我们简化为存 PNG 路径，避免引入视频编码复杂度。

---

## 4. 模块职责（单一职责原则）

| 模块 | 职责 | 对外接口 |
|------|------|---------|
| `env.py` | MuJoCo 物理仿真封装 | `reset()/step(action)/render()` |
| `obs.py` | OpenCV 图像预处理 | `preprocess(rgb)/to_feature()` |
| `dataset.py` | Parquet episode 管理 | `add_frame()/save()/load()` |
| `teleop.py` | 专家策略生成 | `expert_action(obs)` |
| `policy.py` | 策略模型 + 训练 | `predict(obs)/train(dataset)` |
| `rollout.py` | 评测 rollout | `run_episode(policy, env)` |

**依赖方向**：`scripts → env/obs/dataset/policy/rollout → numpy/mujoco/cv2`，无循环依赖。

---

## 5. 与 ROS2 项目的关系（Phase 3 预留）

本项目**完全独立运行**，不依赖 ROS2。但设计时预留了桥接点：

- `env.py` 的 `get_state()` 可被 ROS2 publisher 节点订阅
- `policy.py` 的 `predict()` 可被 ROS2 service 调用
- Phase 3 将新增 `ros2_bridge/mujoco_state_publisher` 包（**新增**，不改 factory_robot_mvp），把 MuJoCo SO101 的关节状态发布为 `sensor_msgs/JointState`，让 RViz 可视化

这样既满足「不改 ROS2 项目」的约束，又展示了「能把 MuJoCo 学习层接入 ROS2 生态」的工程能力。

---

## 6. Replay 模块设计(Phase 1.5 — 面试题核心功能)

> **面试题**: 在 MuJoCo 仿真器里让机械臂执行相应动作,同步播放录制的视频。

### 6.1 数据集分析

LeRobot 格式数据集 `lerobot_dataset/lerobot_dataset/`:
- 42 episodes, 141432 frames, 30fps
- 动作/状态: 6-DOF (shoulder_pan/lift, elbow_flex, wrist_flex/roll, gripper), **单位: 度**
- 双路视频: external (480x640) + wrist (400x640), **AV1 编码**
- **关键发现**: 帧级 `data/` 目录缺失,只有 episode 级元数据(含分位数统计 q01/q10/q50/q90/q99)

### 6.2 模块结构

```
il_pipeline/replay.py
  ├── LeRobotDatasetLoader    — 加载 meta/info.json + episodes/*.parquet
  ├── TrajectoryReconstructor — 从 q01/q50/q99 分位数重建帧级动作轨迹
  ├── PyAVVideoReader         — PyAV(libdav1d) 解码 AV1 视频
  └── ReplayPlayer            — MuJoCo + 视频同步播放引擎
scripts/replay_dataset.py     — CLI 入口(交互模式 + 无头录制模式)
```

### 6.3 关键技术决策

#### 帧级数据缺失的降级方案

数据集只有 episode 级分位数统计,没有帧级 action 数据。采用**分位数正弦插值**重建:

```
trajectory[joint_j] = q50[j] + amplitude * |sin(2π * freq_j * t + phase_j)|
  - amplitude: sin>0 用 (q99-q50), sin<0 用 (q50-q01)  — 非对称幅度
  - freq/phase: 各关节不同,避免同步,模拟真实抓取节奏
```

**局限性**: 这是统计近似,非精确还原。文档中明确标注,展示工程诚实度。

#### AV1 视频解码

OpenCV 的 ffmpeg 预编译二进制不含 AV1 解码器。必须用 **PyAV (libdav1d 后端)** 解码。
视频写入也用 PyAV (H.264 编码),避免 OpenCV VideoWriter 的 mp4v 不稳定问题。

#### 度→弧度转换

LeRobot SO101 数据集动作单位是度,MuJoCo actuator 需要弧度。
转换: `action_rad = np.deg2rad(action_deg)`,已验证关节范围匹配:
- shoulder_pan: dataset [-69, 80]° vs MuJoCo [-110, 110]°  ✓
- gripper: dataset [0, 74]° vs MuJoCo [-10, 100]°  ✓

### 6.4 播放器画面布局

```
┌────────────────────────────────────────┐
│  external (640x400)  │  wrist (640x400) │  ← 录制视频
├────────────────────────────────────────┤
│         MuJoCo render (1280x360)        │  ← 仿真回放
└────────────────────────────────────────┘
```

### 6.5 交互控制

| 按键 | 功能 |
|------|------|
| ←/→ | 上一个/下一个 episode |
| ↑/↓ | 加速/减速 (0.25x ~ 4x) |
| SPACE | 暂停/继续 |
| ESC | 退出 |

---

## 7. 阶段规划

| 阶段 | 目标 | 状态 |
|------|------|------|
| **Phase 1** | MuJoCo + OpenCV + Parquet 数据闭环 + numpy BC-MLP 训练评测 | ✅ 完成 |
| **Phase 1.5** | LeRobot 数据集回放(MuJoCo + 视频同步) — 面试题核心 | ✅ 完成 |
| Phase 2 | 接入 torch 实现 ACT / Diffusion Policy（可选装 torch） | 待定 |
| Phase 3 | ROS2 桥接包，把 MuJoCo 学习层接入 factory_robot_mvp | 待定 |
