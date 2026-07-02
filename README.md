# mujoco_il_pipeline

端到端的 MuJoCo 模仿学习数据闭环 Demo — 覆盖**遥操作采集 → episode 数据管理 → 策略训练 → 评测 rollout** 全链路。

核心亮点：**无需 PyTorch**，用纯 numpy 手写 BC-MLP + 反向传播即可跑通完整 IL 闭环；同时预留 ACT/Diffusion Policy 的策略接口，后续可平滑插入。

---

## 技术栈

| 层级 | 技术 | 用途 |
|------|------|------|
| 物理仿真 | MuJoCo 3.10 | SO101 机械臂动力学仿真 + 渲染 |
| 视觉处理 | OpenCV 4.13 | 图像预处理 / Canny 边缘 / HSV |
| 视频编解码 | PyAV 14.2 (libdav1d + H.264) | AV1 解码 / H.264 编码 |
| 数据管理 | pandas + pyarrow (Parquet) | LeRobot 风格 episode 存储 |
| 策略训练 | numpy (手写 MLP + 反向传播) | BC-MLP 行为克隆 |
| 配置 | PyYAML | 集中式参数管理 |
| 渲染 | PyOpenGL + glfw + OSMesa | MuJoCo 离屏渲染 |
| 容器化 | Docker (多阶段构建) | 一键部署 |

---

## 项目架构

```
mujoco_il_pipeline/
├── il_pipeline/           # 核心模块(单一职责,无循环依赖)
│   ├── env.py             # MuJoCo SO101 环境封装 + 动态 scene 拼装
│   ├── obs.py             # OpenCV 图像预处理
│   ├── dataset.py         # LeRobot 风格 Parquet 数据管理
│   ├── teleop.py          # PD 专家策略(Jacobian 伪逆)
│   ├── policy.py          # BC-MLP(numpy) + PolicyBase 抽象接口
│   ├── replay.py          # LeRobot 数据集回放引擎(面试题核心)
│   ├── rollout.py         # 策略评测引擎
│   └── utils.py           # 配置加载 / 路径解析
├── scripts/               # CLI 入口
│   ├── collect_demo.py    # 遥操作数据采集
│   ├── train_policy.py    # BC-MLP 训练
│   ├── evaluate.py        # 策略评测
│   ├── replay_dataset.py  # 数据集回放(交互/无头模式)
│   └── visualize.py       # 数据可视化
├── config/
│   └── default.yaml       # 集中配置(所有可调参数)
├── docs/
│   ├── design.md          # 设计文档(技术决策/模块设计)
│   └── PROGRESS.md        # 进度与难题解决记录
├── Dockerfile             # 多阶段 Docker 构建
├── .dockerignore
└── .gitignore
```

### 数据流(IL 闭环)

```
采集 → teleop 专家策略 → env.step() → obs.preprocess() → dataset.add()
落盘 → dataset.save() → episodes/episode_XXXX.parquet (LeRobot schema)
训练 → load parquet → 拼接 (obs, action) → numpy MLP 反传 → policy.npz
评测 → load policy.npz → env.reset() → policy.predict(obs) → rollout → 成功率
```

---

## 依赖环境

### Python 包

```
numpy==2.5.0
pandas==3.0.3
pyarrow==24.0.0
opencv-python-headless==4.13.0.92
mujoco==3.10.0
PyOpenGL==3.1.10
glfw==2.10.0
av==14.2.0
PyYAML==6.0.2
```

### 系统依赖

- OpenGL / EGL / OSMesa (MuJoCo 渲染)
- ffmpeg (PyAV 后端)
- Python 3.12

### 外部数据(需单独准备)

项目依赖 LeRobot 格式的 SO101 数据集和模型文件：

```
lerobot_env/
├── lerobot_dataset/lerobot_dataset/   # LeRobot 格式数据集
│   ├── meta/info.json                 # 42 episodes, 30fps, AV1
│   ├── meta/stats.json                # 全局分位数统计
│   ├── episodes/                      # episode 级 parquet
│   └── videos/                        # 双路 AV1 视频(external + wrist)
└── SO101/SO101/
    └── so101_new_calib.xml            # SO101 机械臂 MJCF 模型
```

---

## 快速开始

### 方式一：Docker(推荐)

```bash
# 1. 拉取镜像
docker pull entropyreverser/mujoco-il-pipeline:latest

# 2. 准备数据目录(包含 lerobot_env)
#    确保 lerobot_env/ 包含上述数据集和模型

# 3. 无头模式回放(录制视频,无需显示器)
docker run --rm \
  -v /path/to/lerobot_env:/app/lerobot_env:ro \
  -v $(pwd)/output:/app/output \
  entropyreverser/mujoco-il-pipeline:latest \
  python scripts/replay_dataset.py --no-gui \
    --record /app/output/replay.mp4 \
    --episode 0

# 4. 交互模式回放(需要 X11 转发)
docker run --rm -it \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v /path/to/lerobot_env:/app/lerobot_env:ro \
  entropyreverser/mujoco-il-pipeline:latest \
  python scripts/replay_dataset.py

# 5. BC-MLP 训练
docker run --rm \
  -v /path/to/lerobot_env:/app/lerobot_env:ro \
  -v $(pwd)/output:/app/output \
  entropyreverser/mujoco-il-pipeline:latest \
  python scripts/train_policy.py \
    --config config/default.yaml

# 6. 策略评测
docker run --rm \
  -v /path/to/lerobot_env:/app/lerobot_env:ro \
  -v $(pwd)/output:/app/output \
  entropyreverser/mujoco-il-pipeline:latest \
  python scripts/evaluate.py \
    --record /app/output/eval_rollout.mp4
```

### 方式二：本地安装

```bash
# 1. 创建虚拟环境
conda create -n mujoco_il python=3.12 -y
conda activate mujoco_il

# 2. 安装依赖
pip install numpy==2.5.0 pandas==3.0.3 pyarrow==24.0.0 \
    opencv-python-headless==4.13.0.92 mujoco==3.10.0 \
    PyOpenGL==3.1.10 glfw==2.10.0 av==14.2.0 PyYAML==6.0.2

# 3. 设置环境变量
export LEROBOT_ENV_ROOT=/path/to/lerobot_env

# 4. 运行
cd mujoco_il_pipeline
python scripts/replay_dataset.py          # 交互回放
python scripts/replay_dataset.py --no-gui # 无头录制
python scripts/train_policy.py            # 训练
python scripts/evaluate.py               # 评测
```

---

## 核心功能使用

### 1. 数据集回放(面试题核心)

MuJoCo 仿真器中驱动 SO101 机械臂执行动作，同步播放录制的双路视频。

```bash
# 交互模式
python scripts/replay_dataset.py
# 交互控制: ←/→ 切换 episode | ↑/↓ 变速(0.25x~4x) | SPACE 暂停 | ESC 退出

# 无头录制
python scripts/replay_dataset.py --no-gui --record data/replay.mp4 --episode 1
```

播放器画面布局：

```
┌────────────────────────┬────────────────────────┐
│  external 相机 (640x400) │  wrist 相机 (640x400)   │  ← 录制视频
├─────────────────────────────────────────────────┤
│            MuJoCo 仿真渲染 (1280x360)            │  ← 机械臂回放
└─────────────────────────────────────────────────┘
```

> **技术说明**：数据集帧级 action 数据缺失，采用分位数正弦插值重建轨迹（统计近似，非精确还原）。详见 [docs/PROGRESS.md](docs/PROGRESS.md) 难题 3。

### 2. 遥操作数据采集

```bash
python scripts/collect_demo.py --n-episodes 12
# 生成: data/dataset/episodes/episode_XXXX.parquet + images/
```

### 3. BC-MLP 训练

```bash
python scripts/train_policy.py --config config/default.yaml
# 输出: data/policy_weights.npz
# 纯 numpy 实现,无 torch 依赖,手写反向传播
```

### 4. 策略评测

```bash
python scripts/evaluate.py --record data/eval_rollout.mp4
# 输出: 成功率 + 评测视频
```

---

## 应用场景

| 场景 | 说明 |
|------|------|
| 面试作品展示 | 端到端 IL pipeline 覆盖岗位四大能力(遥操作/episode管理/策略训练/评测) |
| 模仿学习入门 | 从零跑通"采集→训练→评测"闭环,理解每个环节 |
| MuJoCo 实践 | SO101 机械臂仿真 + 渲染 + 数据回放 |
| LeRobot 数据集探索 | 加载/解析 LeRobot 格式数据,AV1 视频解码,分位数统计 |
| Docker 部署演示 | 多阶段构建 + OSMesa 离屏渲染 + 数据挂载 |

---

## Docker 构建与推送

### 本地构建

```bash
cd mujoco_il_pipeline
docker build -t entropyreverser/mujoco-il-pipeline:latest .
```

### 推送到 Docker Hub

```bash
# 1. 登录
docker login

# 2. 打标签(如果构建时用了其他名字)
docker tag mujoco-il-pipeline:latest entropyreverser/mujoco-il-pipeline:latest

# 3. 推送
docker push entropyreverser/mujoco-il-pipeline:latest

# 推送带版本号
docker tag entropyreverser/mujoco-il-pipeline:latest entropyreverser/mujoco-il-pipeline:1.0.0
docker push entropyreverser/mujoco-il-pipeline:1.0.0
```

> 如果推送因网络失败，可配置 Docker 代理或使用镜像加速：
> ```bash
> # 代理方式
> sudo mkdir -p /etc/systemd/system/docker.service.d
> sudo tee /etc/systemd/system/docker.service.d/proxy.conf <<EOF
> [Service]
> Environment="HTTP_PROXY=http://your-proxy:port"
> Environment="HTTPS_PROXY=http://your-proxy:port"
> EOF
> sudo systemctl daemon-reload && sudo systemctl restart docker
> ```

---

## 关键设计决策

| 决策 | 理由 |
|------|------|
| numpy 手写 BC-MLP | 保持环境纯净(无 torch)，展示深度学习原理理解 |
| `PolicyBase` 抽象接口 | Phase 2 可零成本插入 ACT/Diffusion Policy |
| 动态拼装 scene(不改 SO101) | 遵守"不改环境包"约束 |
| 分位数正弦插值 + 诚实标注 | 帧级数据缺失的可用降级方案，明确标注为统计近似 |
| PyAV 替代 OpenCV VideoWriter | AV1 解码 + H.264 编码稳定性 |

详细的技术决策、难题与解决方案见 [docs/design.md](docs/design.md) 和 [docs/PROGRESS.md](docs/PROGRESS.md)。

---

## License

MIT
