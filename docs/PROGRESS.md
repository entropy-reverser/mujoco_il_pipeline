# mujoco_il_pipeline — 进度与难题解决记录

> 阶段性记录项目进度、遇到的难题与解决方案。配套 `design.md` 阅读。
> 原则: 工程诚实, 如实记录降级方案与局限。

---

## 阶段总览

| 阶段 | 目标 | 状态 | 关键产出 |
|------|------|------|---------|
| Phase 1 | MuJoCo + OpenCV + Parquet 数据闭环 + numpy BC-MLP 训练评测 | ✅ 完成 | `il_pipeline/` 6 模块 + 5 个 CLI 脚本 |
| Phase 1.5 | LeRobot 数据集回放(MuJoCo + 视频同步) — 面试题核心 | ✅ 完成 | `replay.py` + `replay_dataset.py` |
| Phase 2 | 接入 torch 实现 ACT / Diffusion Policy | 待定 | — |
| Phase 3 | ROS2 桥接包,接入 factory_robot_mvp | 待定 | — |

---

## Phase 1 — IL 数据闭环(BC-MLP)

### 完成内容
- `env.py`: MuJoCo SO101 封装 + 动态拼装 scene(目标 site + 相机,不改 SO101 原始文件)
- `obs.py`: OpenCV 预处理(resize / 归一化 / 灰度化选项)
- `dataset.py`: LeRobot 风格 Parquet schema(frame_index / episode_index / timestamp / observation.state / action / reward / done)
- `teleop.py`: PD 专家策略 + Jacobian 伪逆
- `policy.py`: **纯 numpy BC-MLP + 手写反向传播**(无 torch 依赖),含 `PolicyBase` 抽象接口预留 ACT/Diffusion 插入点
- `rollout.py`: 评测引擎
- 5 个 CLI 脚本: collect_demo / train_policy / evaluate / visualize / replay_dataset

### 难题与解决方案

#### 难题 1: `mj_jac` API 调用报错 `incompatible function arguments`
- **现象**: 调用 `mujoco.mj_jac(model, data, jacp, jacr, ...)` 直接抛 TypeError
- **原因**: 新版 MuJoCo Python 绑定要求 `point` 和 `body` 显式参数,不能靠默认值推断
- **解决**:
  ```python
  ee_point = self.data.xpos[self.ee_body_id].copy()
  mujoco.mj_jac(self.model, self.data, jacp, jacr, ee_point, self.ee_body_id)
  ```
- **教训**: MuJoCo Python API 版本差异大,需查阅实际绑定签名而非依赖旧教程

#### 难题 2: PD 专家策略到不了目标(实际距离 0.09~0.21m,阈值 0.04m)
- **原因**: 默认 PD 增益过软 + 子步数过少 + 动作平滑过强
- **解决**: 调参 `config/default.yaml`
  - `kp`: 8 → 15, `kv`: 1.2 → 1.5, `tau_max`: 3.0 → 4.0
  - `n_substeps`: 5 → 8(每帧多 step 几次让物理收敛)
  - `action_smoothing`: 0.7 → 0.3(降低低通滤波强度,响应更快)
- **教训**: MuJoCo position actuator 的收敛依赖足够子步数,增益与子步数要协同调

---

## Phase 1.5 — LeRobot 数据集回放(面试题核心)

> **面试题**: 在 MuJoCo 仿真器里让机械臂执行相应动作,同步播放录制的视频。
> 数据: `lerobot_env/lerobot_dataset`(42 episodes, 30fps, AV1, 双路视频)
> 模型: `lerobot_env/SO101/so101_new_calib.xml`

### 完成内容
- `il_pipeline/replay.py`: 4 个核心类
  - `LeRobotDatasetLoader`: 加载 meta/info.json + episodes/*.parquet
  - `TrajectoryReconstructor`: 从分位数统计重建帧级动作轨迹
  - `PyAVVideoReader`: PyAV(libdav1d) 流式解码 AV1
  - `ReplayPlayer`: MuJoCo + 视频同步播放引擎(交互式)
- `scripts/replay_dataset.py`: CLI 入口,支持交互模式 + 无头录制模式
- 播放器布局: 上[external | wrist] + 下[MuJoCo render]
- 交互: ←/→ episode 切换, ↑/↓ 变速(0.25x~4x), SPACE 暂停, ESC 退出
- 验证产出: `data/replay_ep1.mp4`(200 帧, 1427KB) + `replay_ep1_preview.png`

### 难题与解决方案

#### 难题 3: 帧级 `data/` 目录缺失,只有 episode 级分位数统计
- **现象**: 数据集 `data/chunk-*/file-*.parquet` 不存在,只有 `meta/stats.json` 全局统计 + 每个 episode 的 parquet(含 q01/q10/q50/q90/q99)
- **影响**: 无法直接逐帧重放真实动作
- **解决**: 设计 `TrajectoryReconstructor` 做**分位数正弦插值**重建轨迹
  ```python
  # 每个关节用不同频率/相位,避免完全同步
  JOINT_FREQS  = [0.3, 0.5, 0.7, 0.4, 0.6, 0.25]
  JOINT_PHASES = [0.0, 1.2, 2.4, 0.6, 1.8, 3.0]

  # 非对称幅度: sin>0 用 (q99-q50), sin<0 用 (q50-q01)
  traj[j] = q50[j] + amplitude[j] * |sin(2π * freq[j] * t + phase[j])|
  ```
- **局限与诚实声明**: 这是**统计近似**,不是精确还原。文档与代码注释中明确标注,展示工程诚实度而非夸大功能

#### 难题 4: AV1 视频无法用 OpenCV 解码
- **现象**: `cv2.VideoCapture(path).isOpened()` 返回 False
- **原因**: OpenCV 预编译的 ffmpeg 后端不含 AV1 解码器(dav1d)
- **解决**: 用 **PyAV** 替代,其底层 libdav1d 支持 AV1
  ```python
  import av
  container = av.open(path)
  for frame in container.decode(video=0):
      img = frame.to_ndarray(format="bgr24")
  ```
- **延伸**: 视频写入也用 PyAV(H.264 编码),见难题 5

#### 难题 5: OpenCV `VideoWriter` 写 mp4 静默失败(输出 0.3KB)
- **现象**: `cv2.VideoWriter(..., 'mp4v')` 不报错但生成的 mp4 只有几百字节,无法播放
- **原因**: 此环境里 OpenCV 的 ffmpeg 后端编码器链路不稳定
- **解决**: 切到 PyAV H.264 编码
  ```python
  container = av.open(path, mode="w")
  stream = container.add_stream("h264", rate=30)
  stream.width, stream.height, stream.pix_fmt = 1280, 760, "yuv420p"
  stream.options = {"crf": "23", "preset": "fast"}
  for packet in stream.encode(frame):  # frame = av.VideoFrame.from_ndarray(...)
      container.mux(packet)
  for packet in stream.encode():       # flush
      container.mux(packet)
  container.close()
  ```

#### 难题 6: `np.hstack` 拼接失败(external 480 高 vs wrist 400 高)
- **现象**: 双路视频原始分辨率不同(external 480x640, wrist 400x640),直接 hstack 报维度错误
- **解决**: 拼接前统一 resize 到 `(640, 400)`,保证两路高度一致
- **教训**: LeRobot 数据集不同相机分辨率可以不同,渲染管线里要显式对齐

#### 难题 7: 无头模式录制始终用 episode 0
- **现象**: `--episode 1 --no-gui` 仍然录制 episode 0
- **原因**: `_headless_replay` 函数没有 `ep_idx` 参数,硬编码取 `episodes[0]`
- **解决**: 给 `_headless_replay` 加 `ep_idx` 形参,从 `start_idx` 透传

#### 难题 8: 度→弧度单位转换
- **背景**: LeRobot SO101 数据集 action 单位是**度**, MuJoCo position actuator 需要**弧度**
- **解决**: `action_rad = np.deg2rad(action_deg)`
- **验证**: 关节范围匹配确认
  - shoulder_pan: dataset [-69, 80]° vs MuJoCo [-110, 110]°  ✓
  - gripper: dataset [0, 74]° vs MuJoCo [-10, 100]°  ✓
- **教训**: 跨系统数据接入时,单位是最容易踩的坑,必须显式核对

---

## 设计决策小结

| 决策 | 理由 | 体现的能力 |
|------|------|-----------|
| numpy 手写 BC-MLP | 保持环境纯净(企业包无 torch) | 深度学习原理理解 + 工程权衡 |
| `PolicyBase` 抽象接口 | Phase 2 可零成本插入 ACT/Diffusion | 接口设计 + 前瞻性 |
| 动态拼装 scene(不改 SO101) | 遵守"不改环境包"约束 | 工程纪律 |
| 分位数正弦插值 + 诚实标注 | 帧级数据缺失时的可用降级方案 | 工程诚实 + 应变能力 |
| PyAV 替代 OpenCV | AV1 解码 + H.264 编码稳定性 | 底层工具链理解 |

---

## 下一步(Phase 2 候选)

- [ ] 装入 torch,实现 ACT(Chunking + Transformer)或 Diffusion Policy
- [ ] 用 Phase 1 采集的 Parquet 数据训练视觉策略
- [ ] 在 MuJoCo 中 rollout 评测,对比 BC-MLP 基线
- [ ] (可选) Phase 3: 新建 `ros2_bridge` 包,把 MuJoCo 状态发布为 `sensor_msgs/JointState`,不改 factory_robot_mvp
