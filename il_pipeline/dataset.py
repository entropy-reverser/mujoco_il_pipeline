"""dataset.py — LeRobot 风格 Parquet episode 数据管理

职责:
  - 管理多 episode 数据集的磁盘布局
  - 把每帧 (obs, action) 序列化为 Parquet(列式存储,高效压缩)
  - 提供 load/save/stats 接口供训练和评测使用

设计要点:
  - schema 参考 HuggingFace LeRobotDataset: frame_index/episode_index/timestamp/
    observation.state/action/reward/done + image_path
  - 图像单独存为 PNG,parquet 只存路径(避免大 blob 拖慢查询)
  - 用 pyarrow 直接写 Parquet(不经过 pandas 中间层,更快)
  - 数据集根目录结构:
      dataset_root/
        episodes/
          episode_0001.parquet
          episode_0002.parquet
          ...
        images/
          episode_0001/
            frame_000000.png
            ...
        stats.json          # 全局统计(均值/方差/范围)
        dataset_info.json   # 元数据(帧数/episode数/schema)
"""
from __future__ import annotations
import os
import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import cv2


class ILDataset:
    """模仿学习数据集管理器

    Args:
        root: 数据集根目录
        image_subdir: 图像子目录名
        episode_prefix: episode 文件名前缀
    """

    # Parquet schema 定义(LeRobot 风格)
    SCHEMA = pa.schema([
        ("frame_index", pa.int32()),
        ("episode_index", pa.int32()),
        ("timestamp", pa.float32()),
        ("observation.state", pa.list_(pa.float32(), 6)),    # 6-DOF 关节角
        ("observation.ee_pos", pa.list_(pa.float32(), 3)),   # 末端位置
        ("observation.target_pos", pa.list_(pa.float32(), 3)),  # 目标位置
        ("observation.image_path", pa.string()),             # 图像路径
        ("action", pa.list_(pa.float32(), 6)),               # 6-DOF 目标关节角
        ("reward", pa.float32()),
        ("done", pa.bool_()),
    ])

    def __init__(self, root: str, image_subdir: str = "images",
                 episode_prefix: str = "episode_"):
        self.root = root
        self.image_dir = os.path.join(root, image_subdir)
        self.episode_dir = os.path.join(root, "episodes")
        self.episode_prefix = episode_prefix

        os.makedirs(self.image_dir, exist_ok=True)
        os.makedirs(self.episode_dir, exist_ok=True)

        # 当前 episode 的帧缓冲
        self._buffer: list[dict] = []
        self._current_episode: int = self._next_episode_index()

    def _next_episode_index(self) -> int:
        """扫描已有 episode 文件,返回下一个 episode 序号"""
        if not os.path.exists(self.episode_dir):
            return 0
        existing = [f for f in os.listdir(self.episode_dir)
                    if f.startswith(self.episode_prefix) and f.endswith(".parquet")]
        if not existing:
            return 0
        indices = []
        for f in existing:
            try:
                idx = int(f.replace(self.episode_prefix, "").replace(".parquet", ""))
                indices.append(idx)
            except ValueError:
                continue
        return max(indices) + 1 if indices else 0

    # ----------------- 写入接口 -----------------

    def add_frame(self, obs: dict, action: np.ndarray, reward: float,
                  done: bool, timestamp: float, image: np.ndarray | None = None):
        """添加一帧到当前 episode 缓冲

        Args:
            obs: env 返回的观测 dict(含 joint_pos, ee_position, target_pos)
            action: 6-DOF 动作
            reward: 步内奖励
            done: 是否终止
            timestamp: 帧时间戳
            image: 预处理后的图像(可选,存为 PNG)
        """
        frame_idx = len(self._buffer)
        ep_idx = self._current_episode

        # 图像存盘
        image_path = ""
        if image is not None:
            ep_img_dir = os.path.join(self.image_dir, f"{self.episode_prefix}{ep_idx:04d}")
            os.makedirs(ep_img_dir, exist_ok=True)
            fname = f"frame_{frame_idx:06d}.png"
            full_path = os.path.join(ep_img_dir, fname)
            # image 可能是 float32 [0,1] 或 uint8
            if image.dtype == np.float32:
                img_u8 = (image * 255).clip(0, 255).astype(np.uint8)
            else:
                img_u8 = image
            cv2.imwrite(full_path, img_u8)
            image_path = os.path.relpath(full_path, self.root)

        self._buffer.append({
            "frame_index": frame_idx,
            "episode_index": ep_idx,
            "timestamp": float(timestamp),
            "observation.state": obs["joint_pos"].tolist(),
            "observation.ee_pos": obs["ee_position"].tolist(),
            "observation.target_pos": obs["target_pos"].tolist(),
            "observation.image_path": image_path,
            "action": np.asarray(action, dtype=np.float32).tolist(),
            "reward": float(reward),
            "done": bool(done),
        })

    def save_episode(self) -> str:
        """把当前缓冲写为一个 parquet 文件

        Returns:
            parquet 文件路径
        """
        if not self._buffer:
            return ""

        df = pd.DataFrame(self._buffer)
        table = pa.Table.from_pandas(df, schema=self.SCHEMA, preserve_index=False)
        fname = f"{self.episode_prefix}{self._current_episode:04d}.parquet"
        path = os.path.join(self.episode_dir, fname)
        pq.write_table(table, path, compression="snappy")

        print(f"  [dataset] saved episode {self._current_episode}: "
              f"{len(self._buffer)} frames -> {path}")

        self._current_episode += 1
        self._buffer = []
        return path

    # ----------------- 读取接口 -----------------

    def load_episode(self, episode_idx: int) -> pd.DataFrame:
        """加载单个 episode"""
        fname = f"{self.episode_prefix}{episode_idx:04d}.parquet"
        path = os.path.join(self.episode_dir, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Episode {episode_idx} not found: {path}")
        return pq.read_table(path).to_pandas()

    def load_all(self) -> pd.DataFrame:
        """加载全部 episode,拼接成一个大 DataFrame"""
        dfs = []
        for f in sorted(os.listdir(self.episode_dir)):
            if f.startswith(self.episode_prefix) and f.endswith(".parquet"):
                dfs.append(pq.read_table(os.path.join(self.episode_dir, f)).to_pandas())
        if not dfs:
            return pd.DataFrame()
        return pd.concat(dfs, ignore_index=True)

    def list_episodes(self) -> list[int]:
        """列出所有 episode 序号"""
        eps = []
        for f in os.listdir(self.episode_dir):
            if f.startswith(self.episode_prefix) and f.endswith(".parquet"):
                try:
                    eps.append(int(f.replace(self.episode_prefix, "")
                                   .replace(".parquet", "")))
                except ValueError:
                    continue
        return sorted(eps)

    # ----------------- 统计接口 -----------------

    def compute_stats(self) -> dict:
        """计算数据集全局统计(均值/方差/范围),供归一化用"""
        df = self.load_all()
        if df.empty:
            return {}

        stats = {}
        for col in ["observation.state", "observation.ee_pos",
                    "observation.target_pos", "action"]:
            arr = np.array(df[col].tolist(), dtype=np.float32)
            stats[col] = {
                "mean": arr.mean(axis=0).tolist(),
                "std": arr.std(axis=0).tolist(),
                "min": arr.min(axis=0).tolist(),
                "max": arr.max(axis=0).tolist(),
            }

        stats["n_episodes"] = len(df["episode_index"].unique())
        stats["n_frames"] = len(df)
        stats["avg_episode_length"] = float(df.groupby("episode_index").size().mean())

        # 写盘
        stats_path = os.path.join(self.root, "stats.json")
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)
        print(f"  [dataset] stats written -> {stats_path}")
        return stats

    def write_info(self):
        """写数据集元信息"""
        eps = self.list_episodes()
        info = {
            "schema": [f.name for f in self.SCHEMA],
            "n_episodes": len(eps),
            "episode_indices": eps,
            "joint_names": ["shoulder_pan", "shoulder_lift", "elbow_flex",
                            "wrist_flex", "wrist_roll", "gripper"],
        }
        info_path = os.path.join(self.root, "dataset_info.json")
        with open(info_path, "w") as f:
            json.dump(info, f, indent=2)
        print(f"  [dataset] info written -> {info_path}")

    def load_image(self, image_path: str) -> np.ndarray:
        """加载单帧图像"""
        full = os.path.join(self.root, image_path)
        img = cv2.imread(full, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Image not found: {full}")
        return img
