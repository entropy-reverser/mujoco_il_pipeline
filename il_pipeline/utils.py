"""utils.py — 通用工具函数

职责:
  - 配置加载(YAML)
  - 路径解析(LEROBOT_ENV_ROOT 自动探测)
  - 日志/打印辅助
"""
from __future__ import annotations
import os
import sys
import yaml


def find_lerobot_env_root() -> str:
    """自动探测 lerobot_env 根目录

    搜索顺序:
      1. 环境变量 LEROBOT_ENV_ROOT
      2. 当前项目上级目录的 lerobot_env/
      3. 桌面的 lerobot_env/
    """
    # 1. 环境变量
    env_root = os.environ.get("LEROBOT_ENV_ROOT")
    if env_root and os.path.isdir(env_root):
        return os.path.abspath(env_root)

    # 2. 项目上级目录(本项目在 robot/mujoco_il_pipeline, lerobot_env 在 robot/lerobot_env)
    here = os.path.dirname(os.path.abspath(__file__))
    candidate = os.path.normpath(os.path.join(here, "..", "..", "lerobot_env"))
    if os.path.isdir(candidate):
        return os.path.abspath(candidate)

    # 3. 桌面
    home = os.path.expanduser("~")
    candidate = os.path.join(home, "Desktop", "robot", "lerobot_env")
    if os.path.isdir(candidate):
        return os.path.abspath(candidate)

    raise FileNotFoundError(
        "找不到 lerobot_env 目录。请设置 LEROBOT_ENV_ROOT 环境变量, "
        "或把 lerobot_env 放在项目的上级目录。"
    )


def load_config(config_path: str | None = None) -> dict:
    """加载 YAML 配置

    Args:
        config_path: 配置文件路径(None 用默认 config/default.yaml)
    """
    if config_path is None:
        here = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(here, "..", "config", "default.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve_path(path: str, base: str | None = None) -> str:
    """解析相对路径为绝对路径

    Args:
        path: 可能为相对路径
        base: 基准目录(None 用当前工作目录)
    """
    if os.path.isabs(path):
        return path
    if base is None:
        base = os.getcwd()
    return os.path.abspath(os.path.join(base, path))


def get_project_root() -> str:
    """获取本项目根目录(mujoco_il_pipeline/)"""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(here, ".."))


def ensure_dir(path: str):
    """确保目录存在"""
    os.makedirs(path, exist_ok=True)


def banner(title: str, width: int = 60):
    """打印横幅"""
    print("=" * width)
    print(f"  {title}")
    print("=" * width)
