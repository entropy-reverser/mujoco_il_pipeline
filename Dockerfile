# ============================================================
# mujoco_il_pipeline — Docker Image
# 端到端 MuJoCo 模仿学习数据闭环 Demo
# ============================================================
#
# 构建:
#   docker build -t mujoco-il-pipeline:latest .
#
# 运行(无头模式,录制回放视频):
#   docker run --rm -v $(pwd)/output:/app/output mujoco-il-pipeline:latest \
#     python scripts/replay_dataset.py --no-gui --record /app/output/replay.mp4
#
# 运行(交互模式,需要 X11 转发):
#   docker run --rm -it \
#     -e DISPLAY=$DISPLAY \
#     -v /tmp/.X11-unix:/tmp/.X11-unix \
#     mujoco-il-pipeline:latest \
#     python scripts/replay_dataset.py
#
# ============================================================

FROM python:3.12-slim AS base

# 避免 tzdata 等包的交互式提示
ENV DEBIAN_FRONTEND=noninteractive

# 系统依赖: OpenGL/EGL(MuJoCo 渲染) + ffmpeg(PyAV 后端) + git
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libgl1-mesa-dev \
    libglu1-mesa-dev \
    libegl1-mesa-dev \
    libglew-dev \
    libosmesa6-dev \
    libglib2.0-0 \
    libffmpeg-nvenc-dev \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python 依赖(先装依赖,利用 Docker 层缓存)
RUN pip install --no-cache-dir \
    numpy==2.5.0 \
    pandas==3.0.3 \
    pyarrow==24.0.0 \
    opencv-python-headless==4.13.0.92 \
    mujoco==3.10.0 \
    PyOpenGL==3.1.10 \
    glfw==2.10.0 \
    av==14.2.0 \
    PyYAML==6.0.2

# ---- 第二阶段: 精简运行镜像 ----
FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 运行时最小系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libegl1-mesa \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# 从构建阶段复制已安装的 Python 包
COPY --from=base /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=base /usr/local/bin /usr/local/bin

WORKDIR /app

# 复制项目代码
COPY il_pipeline/ ./il_pipeline/
COPY scripts/ ./scripts/
COPY config/ ./config/
COPY docs/ ./docs/

# 创建数据输出目录
RUN mkdir -p /app/data /app/output

# 默认环境变量(可在 docker run -e 中覆盖)
ENV LEROBOT_ENV_ROOT=/app/lerobot_env
ENV MUJOCO_GL=osmesa

# 健康检查: 验证核心依赖可导入
RUN python -c "import mujoco; import cv2; import av; import numpy; print('All dependencies OK')"

# 默认入口: 显示帮助
ENTRYPOINT ["python", "-m"]
CMD ["scripts.replay_dataset", "--help"]
