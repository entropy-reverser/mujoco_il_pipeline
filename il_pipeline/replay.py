"""replay.py — LeRobot 数据集回放引擎

职责:
  - 加载 LeRobot 格式数据集(episode 元数据 + 双路视频)
  - 从分位数统计重建动作轨迹(帧级 parquet 缺失时的降级方案)
  - 在 MuJoCo 中驱动 SO101 机械臂回放,同步显示录制视频
  - 支持: episode 切换 / 变速 / 暂停 / 录制回放视频

设计要点:
  - 数据集动作单位是度(LeRobot SO101 约定),需 deg2rad
  - 视频为 AV1 编码,用 PyAV(libdav1d)解码(OpenCV ffmpeg 不支持 AV1)
  - 帧级动作数据缺失,用分位数统计(q01/q50/q99)做正弦插值重建
  - MuJoCo position actuator 需要 ctrl=目标角度(rad),多步 step 收敛

模块结构:
  LeRobotDatasetLoader   — 数据集元数据加载
  TrajectoryReconstructor — 从分位数重建动作轨迹
  PyAVVideoReader        — AV1 视频流式读取
  ReplayPlayer           — 主播放引擎(MuJoCo + 视频同步)
"""
from __future__ import annotations
import os
import json
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import cv2
import mujoco
import av

# SO101 6-DOF 关节名(与 so101_new_calib.xml 一致)
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex",
               "wrist_flex", "wrist_roll", "gripper"]
DATASET_FPS = 30


# ============================================================
# 1. 数据集加载器
# ============================================================

class LeRobotDatasetLoader:
    """加载 LeRobot 格式数据集

    LeRobot v3.0 目录结构:
      dataset_root/
        meta/
          info.json              # 数据集元信息
          stats.json             # 全局统计
          tasks.parquet          # 任务列表
          episodes/chunk-000/    # episode 级元数据(含分位数统计)
            file-000.parquet
            ...
        videos/
          observation.images.external/chunk-000/
            file-000.mp4         # 外部相机视频(AV1)
          observation.images.wrist/chunk-000/
            file-001.mp4         # 腕部相机视频(AV1)

    注意: 帧级 data/ 目录在本数据集中缺失,只有 episode 级统计。
    """

    def __init__(self, dataset_root: str):
        self.root = dataset_root
        self.meta_dir = os.path.join(dataset_root, "meta")
        self.video_base = os.path.join(dataset_root, "videos")

        # 加载元信息
        with open(os.path.join(self.meta_dir, "info.json")) as f:
            self.info = json.load(f)

        self.fps = self.info["fps"]
        self.total_episodes = self.info["total_episodes"]
        self.total_frames = self.info["total_frames"]

        # 加载所有 episode 元数据
        self.episodes_df = self._load_episode_metadata()

    def _load_episode_metadata(self) -> pd.DataFrame:
        """加载 meta/episodes/ 下所有 parquet,拼接成 DataFrame"""
        dfs = []
        ep_dir = os.path.join(self.meta_dir, "episodes")
        for chunk in sorted(os.listdir(ep_dir)):
            chunk_dir = os.path.join(ep_dir, chunk)
            if not os.path.isdir(chunk_dir):
                continue
            for f in sorted(os.listdir(chunk_dir)):
                if f.endswith(".parquet"):
                    dfs.append(pq.read_table(os.path.join(chunk_dir, f)).to_pandas())
        df = pd.concat(dfs, ignore_index=True)
        return df.sort_values("episode_index").reset_index(drop=True)

    def find_available_episodes(self) -> list[dict]:
        """找出有视频文件的 episode

        Returns:
            list of {episode, length, wrist_path, external_path, row}
        """
        available = []
        for _, row in self.episodes_df.iterrows():
            ep = int(row["episode_index"])
            length = int(row["length"])

            # 视频 file_index 从 episode meta 读取
            wfi = int(row["videos/observation.images.wrist/file_index"])
            efi = int(row["videos/observation.images.external/file_index"])

            wp = os.path.join(self.video_base, "observation.images.wrist",
                              "chunk-000", f"file-{wfi:03d}.mp4")
            ep_path = os.path.join(self.video_base, "observation.images.external",
                                   "chunk-000", f"file-{efi:03d}.mp4")

            has_w = os.path.exists(wp)
            has_e = os.path.exists(ep_path)
            if has_w or has_e:
                available.append({
                    "episode": ep,
                    "length": length,
                    "wrist_path": wp if has_w else None,
                    "external_path": ep_path if has_e else None,
                    "row": row,
                })
        return available

    def get_episode_stats(self, episode_idx: int) -> dict:
        """获取单个 episode 的分位数统计

        Returns:
            dict with keys: action_q01/q50/q99, state_q01/q50/q99 (各 6 维, 度)
        """
        row = self.episodes_df[
            self.episodes_df["episode_index"] == episode_idx].iloc[0]
        return {
            "action_q01": np.array(row["stats/action/q01"], dtype=np.float64),
            "action_q50": np.array(row["stats/action/q50"], dtype=np.float64),
            "action_q99": np.array(row["stats/action/q99"], dtype=np.float64),
            "state_q01": np.array(row["stats/observation.state/q01"], dtype=np.float64),
            "state_q50": np.array(row["stats/observation.state/q50"], dtype=np.float64),
            "state_q99": np.array(row["stats/observation.state/q99"], dtype=np.float64),
        }


# ============================================================
# 2. 轨迹重建器
# ============================================================

class TrajectoryReconstructor:
    """从 episode 分位数统计重建帧级动作轨迹

    背景: 帧级 parquet(data/)缺失,只有 episode 级分位数统计。
    重建策略:
      - q50(中位数)作为轨迹中心
      - q01/q99 定义运动范围
      - 多频率正弦叠加生成平滑轨迹(各关节频率不同,避免同步)
      - 轨迹起止于 q50(静止位姿),中间做往复运动

    局限性: 这是统计近似,非精确还原。但足以驱动 MuJoCo 回放展示。
    """

    # 各关节的 sinusoid 频率和相位(避免同步,模拟真实抓取节奏)
    JOINT_FREQS = np.array([0.3, 0.5, 0.7, 0.4, 0.6, 0.25])
    JOINT_PHASES = np.array([0.0, 1.2, 2.4, 0.6, 1.8, 3.0])

    def __init__(self, stats: dict):
        self.q01 = stats["action_q01"]
        self.q50 = stats["action_q50"]
        self.q99 = stats["action_q99"]

    def reconstruct(self, n_frames: int) -> np.ndarray:
        """重建 n_frames 帧的动作轨迹

        Args:
            n_frames: 帧数

        Returns:
            (n_frames, 6) 弧度
        """
        # 上半幅度(q50 -> q99)和下半幅度(q01 -> q50)
        amp_hi = self.q99 - self.q50
        amp_lo = self.q50 - self.q01

        t = np.linspace(0, 1, n_frames)
        traj_deg = np.zeros((n_frames, 6))

        for j in range(6):
            phase = 2 * np.pi * self.JOINT_FREQS[j] * t + self.JOINT_PHASES[j]
            sin_v = np.sin(phase)
            # 非对称幅度: sin>0 用 amp_hi, sin<0 用 amp_lo
            amp = np.where(sin_v >= 0, amp_hi[j], amp_lo[j])
            traj_deg[:, j] = self.q50[j] + amp * np.abs(sin_v)

        # 度 -> 弧度
        traj_rad = np.deg2rad(traj_deg)
        return traj_rad.astype(np.float32)


# ============================================================
# 3. AV1 视频读取器
# ============================================================

class PyAVVideoReader:
    """PyAV 视频读取器(支持 AV1/libdav1d 解码)

    OpenCV 的 ffmpeg 预编译二进制不含 AV1 解码器,
    必须用 PyAV(libdav1d 后端)读取 LeRobot 的 AV1 视频。
    """

    def __init__(self, path: str | None):
        self.path = path
        self.container = None
        self.stream = None
        self.n_frames = 0
        self._frames_cache: list[np.ndarray] | None = None

        if path and os.path.exists(path):
            self.container = av.open(path)
            self.stream = next(iter(self.container.streams.video))
            self.n_frames = int(self.stream.frames)

    def read_all(self, max_frames: int | None = None) -> list[np.ndarray]:
        """顺序读取所有帧到内存

        Args:
            max_frames: 最多读取帧数(None=全部)

        Returns:
            list of (H, W, 3) BGR uint8
        """
        if self.container is None:
            return []
        if self._frames_cache is not None:
            return self._frames_cache[:max_frames] if max_frames else self._frames_cache

        frames = []
        for frame in self.container.decode(self.stream):
            img = frame.to_ndarray(format="bgr24")
            frames.append(img)
            if max_frames and len(frames) >= max_frames:
                break
        self._frames_cache = frames
        return frames

    def close(self):
        if self.container:
            self.container.close()


# ============================================================
# 4. 回放播放器
# ============================================================

class ReplayPlayer:
    """MuJoCo + 视频同步回放播放器

    功能:
      - 在 MuJoCo 中加载 SO101,按重建轨迹驱动机械臂
      - 同步播放录制的双路视频(external + wrist)
      - 画面布局: [external | wrist] 上 / [MuJoCo render] 下
      - 键盘控制: ←/→ 切换 episode, ↑/↓ 变速, SPACE 暂停, ESC 退出
      - 可选录制回放为视频文件

    Args:
        scene_xml_path: SO101 scene.xml 路径
        episodes: LeRobotDatasetLoader.find_available_episodes() 返回的列表
        dataset_loader: LeRobotDatasetLoader 实例
        render_height: MuJoCo 渲染高度
        render_width: MuJoCo 渲染宽度
    """

    def __init__(self, scene_xml_path: str, episodes: list[dict],
                 dataset_loader: LeRobotDatasetLoader,
                 render_height: int = 360, render_width: int = 640):
        self.episodes = episodes
        self.loader = dataset_loader

        # MuJoCo 模型
        self.model = mujoco.MjModel.from_xml_path(scene_xml_path)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, render_height, render_width)

        # 相机配置(侧俯视)
        self._cam = mujoco.MjvCamera()
        self._cam.lookat[:] = [0.0, 0.0, 0.25]
        self._cam.distance = 0.8
        self._cam.azimuth = 140
        self._cam.elevation = -30

        # 关节 qpos 地址缓存
        self._joint_ids = [self.model.joint(n).id for n in JOINT_NAMES]
        self._qpos_adr = [self.model.jnt_qposadr[i] for i in self._joint_ids]

    def _set_arm_action(self, action_rad: np.ndarray):
        """设置 6-DOF 目标关节角到 actuator(SO101 是 position actuator)"""
        for i, name in enumerate(JOINT_NAMES):
            aid = self.model.actuator(name).id
            self.data.ctrl[aid] = action_rad[i]

    def _reset_arm(self, action_rad: np.ndarray, n_settle: int = 50):
        """重置机械臂到指定位姿,步进 n_settle 步让 PD 收敛"""
        mujoco.mj_resetData(self.model, self.data)
        self._set_arm_action(action_rad)
        for _ in range(n_settle):
            mujoco.mj_step(self.model, self.data)

    def _render_mujoco(self) -> np.ndarray:
        """渲染 MuJoCo 场景,返回 BGR 图像"""
        self.renderer.update_scene(self.data, camera=self._cam)
        rgb = np.array(self.renderer.render())
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def play(self, record_path: str | None = None,
             max_frames_per_ep: int = 600):
        """主播放循环

        Args:
            record_path: 录制回放视频路径(None 不录)
            max_frames_per_ep: 每个 episode 最多播放帧数(防止超长 episode)
        """
        if not self.episodes:
            print("没有可播放的 episode!")
            return

        cur_idx = 0
        speed = 1.0
        paused = False

        print("\n" + "=" * 60)
        print("  LeRobot Dataset Replay Player")
        print("=" * 60)
        print("  Controls:")
        print("    Left/Right  : previous/next episode")
        print("    Up/Down     : faster/slower (0.25x ~ 4x)")
        print("    SPACE       : pause/resume")
        print("    ESC         : quit")
        print(f"  Available episodes: {[e['episode'] for e in self.episodes]}")
        print("=" * 60)

        writer = None

        while True:
            ep = self.episodes[cur_idx]
            print(f"\n>> Episode {ep['episode']} "
                  f"(len={ep['length']}, "
                  f"wrist={'Y' if ep['wrist_path'] else 'N'}, "
                  f"ext={'Y' if ep['external_path'] else 'N'})")

            # 重建动作轨迹
            stats = self.loader.get_episode_stats(ep["episode"])
            reconstructor = TrajectoryReconstructor(stats)
            n_play = min(ep["length"], max_frames_per_ep)
            action_traj = reconstructor.reconstruct(n_play)

            # 读取视频帧
            print(f"   Loading videos...")
            wr = PyAVVideoReader(ep["wrist_path"])
            wrist_frames = wr.read_all(max_frames=n_play)
            wr.close()
            er = PyAVVideoReader(ep["external_path"])
            ext_frames = er.read_all(max_frames=n_play)
            er.close()

            n_play = min(len(action_traj),
                         len(wrist_frames) if wrist_frames else 10**9,
                         len(ext_frames) if ext_frames else 10**9)
            if n_play == 0:
                print("   No frames to play, skipping...")
                cur_idx = (cur_idx + 1) % len(self.episodes)
                continue

            print(f"   Playing {n_play} frames @ {DATASET_FPS}fps x{speed:.2f}")

            # 重置机械臂到轨迹起点
            self._reset_arm(action_traj[0])

            # 录制 writer
            if record_path and writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                # 画布尺寸: 上半部分 2x640, 下半部分 640
                canvas_w = 1280
                canvas_h = 400 + 360
                writer = cv2.VideoWriter(record_path, fourcc, DATASET_FPS,
                                         (canvas_w, canvas_h))

            frame_idx = 0
            running = True
            while running:
                # 设置 action 并推进物理(position actuator 需多步收敛)
                self._set_arm_action(action_traj[frame_idx])
                for _ in range(3):
                    mujoco.mj_step(self.model, self.data)

                # MuJoCo 渲染(隔帧渲染加速)
                if frame_idx % 2 == 0:
                    mj_bgr = self._render_mujoco()
                # else: 复用上一帧

                # 拼接画面: [external | wrist] 上, [MuJoCo] 下
                top_panels = []
                if ext_frames:
                    ef = ext_frames[frame_idx]
                    ef = cv2.resize(ef, (640, 400))
                    top_panels.append(ef)
                if wrist_frames:
                    wf = wrist_frames[frame_idx]
                    wf = cv2.resize(wf, (640, 400))
                    top_panels.append(wf)

                if top_panels:
                    top = np.hstack(top_panels) if len(top_panels) > 1 else top_panels[0]
                else:
                    top = np.zeros((400, 640, 3), dtype=np.uint8)

                # MuJoCo 渲染缩放到与 top 同宽
                mj_resized = cv2.resize(mj_bgr, (top.shape[1], 360))
                canvas = np.vstack([top, mj_resized])

                # HUD
                hud_lines = [
                    f"Episode: {ep['episode']}/{self.episodes[-1]['episode']}",
                    f"Frame: {frame_idx}/{n_play}",
                    f"Speed: x{speed:.2f}",
                    f"Joints: " + " ".join(
                        f"{action_traj[frame_idx][i]:+.2f}" for i in range(6)),
                ]
                if paused:
                    hud_lines.append("[PAUSED]")
                for i, line in enumerate(hud_lines):
                    cv2.putText(canvas, line, (10, 25 + i * 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (0, 255, 255), 1, cv2.LINE_AA)

                cv2.imshow("LeRobot Replay", canvas)
                if writer is not None:
                    writer.write(canvas)

                # 帧率控制
                wait_ms = max(1, int(1000 / DATASET_FPS / speed)) if not paused else 50

                key = cv2.waitKey(wait_ms) & 0xFF
                if key == 27:  # ESC
                    running = False
                    cur_idx = -1  # 退出标记
                elif key == 32:  # SPACE
                    paused = not paused
                elif key in (81, 2):  # Left
                    cur_idx = (cur_idx - 1) % len(self.episodes)
                    running = False
                elif key in (83, 3):  # Right
                    cur_idx = (cur_idx + 1) % len(self.episodes)
                    running = False
                elif key in (82, 0):  # Up
                    speed = min(4.0, speed * 1.5)
                elif key in (84, 1):  # Down
                    speed = max(0.25, speed / 1.5)

                if not paused:
                    frame_idx += 1
                    if frame_idx >= n_play:
                        running = False

            # episode 播完,自动切换到下一个(除非按了 ESC)
            if cur_idx == -1:
                break
            if frame_idx >= n_play - 1:
                cur_idx = (cur_idx + 1) % len(self.episodes)

        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        print("\nReplay ended.")
