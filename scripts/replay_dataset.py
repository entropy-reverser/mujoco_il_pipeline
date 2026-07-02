"""scripts/replay_dataset.py — 回放 LeRobot 数据集

用法:
    python scripts/replay_dataset.py [--config config/default.yaml]
                                     [--episode 0]
                                     [--record data/replay.mp4]
                                     [--no-gui]

流程:
    1. 加载 LeRobot 数据集元数据(lerobot_dataset/lerobot_dataset)
    2. 找出有视频文件的 episode
    3. 在 MuJoCo 中加载 SO101,从分位数统计重建动作轨迹
    4. 同步播放: MuJoCo 机械臂回放 + 录制的双路视频
    5. 可选录制回放画面为视频

这是岗位面试题的核心功能: 在 MuJoCo 仿真器里让机械臂执行动作,
同步播放录制的视频。
"""
from __future__ import annotations
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..")))

from il_pipeline.replay import (LeRobotDatasetLoader, TrajectoryReconstructor,
                                PyAVVideoReader, ReplayPlayer, JOINT_NAMES)
from il_pipeline.utils import (find_lerobot_env_root, load_config,
                               resolve_path, get_project_root, banner)


def main():
    parser = argparse.ArgumentParser(description="回放 LeRobot 数据集")
    parser.add_argument("--config", default=None)
    parser.add_argument("--episode", type=int, default=-1,
                        help="起始 episode(-1=第一个可用)")
    parser.add_argument("--record", default=None,
                        help="录制回放视频路径(如 data/replay.mp4)")
    parser.add_argument("--no-gui", action="store_true",
                        help="无头模式: 不显示窗口,只录制视频")
    parser.add_argument("--max-frames", type=int, default=600,
                        help="每个 episode 最多播放帧数")
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_root = get_project_root()
    lerobot_root = find_lerobot_env_root()

    # 数据集路径
    dataset_root = os.path.join(lerobot_root, "lerobot_dataset", "lerobot_dataset")
    if not os.path.isdir(dataset_root):
        print(f"数据集不存在: {dataset_root}")
        return

    # SO101 scene 路径
    scene_xml = os.path.join(lerobot_root, "SO101", "SO101", "scene.xml")

    banner("LeRobot Dataset Replay")
    print(f"  dataset    : {dataset_root}")
    print(f"  scene_xml  : {scene_xml}")
    print(f"  record     : {args.record or '(none)'}")

    # 加载数据集
    loader = LeRobotDatasetLoader(dataset_root)
    print(f"  episodes   : {loader.total_episodes}")
    print(f"  frames     : {loader.total_frames}")
    print(f"  fps        : {loader.fps}")

    available = loader.find_available_episodes()
    print(f"  available  : {len(available)} episodes with video")
    for ep in available:
        print(f"    ep {ep['episode']:2d}: len={ep['length']:5d} "
              f"wrist={'Y' if ep['wrist_path'] else 'N'} "
              f"ext={'Y' if ep['external_path'] else 'N'}")

    if not available:
        print("没有可回放的 episode!")
        return

    # 选择起始 episode
    start_idx = 0
    if args.episode >= 0:
        for i, ep in enumerate(available):
            if ep["episode"] == args.episode:
                start_idx = i
                break

    # 无头模式: 只生成一段录制视频,不进入交互循环
    if args.no_gui:
        _headless_replay(loader, available, scene_xml, args.record,
                         args.max_frames, project_root, start_idx)
        return

    # 交互模式
    record_path = resolve_path(args.record, project_root) if args.record else None

    player = ReplayPlayer(scene_xml, available, loader)
    # 调整起始 episode
    player.episodes = available[start_idx:] + available[:start_idx]

    player.play(record_path=record_path, max_frames_per_ep=args.max_frames)


def _headless_replay(loader, episodes, scene_xml, record_path,
                     max_frames, project_root, ep_idx=0):
    """无头模式: 不开窗口,直接录制第一个 episode 的回放视频"""
    import cv2
    import mujoco
    import numpy as np

    if not record_path:
        record_path = resolve_path("data/replay_headless.mp4", project_root)
    print(f"\n  Headless mode -> recording to {record_path}")

    ep = episodes[ep_idx]
    stats = loader.get_episode_stats(ep["episode"])
    reconstructor = TrajectoryReconstructor(stats)
    n_play = min(ep["length"], max_frames)
    action_traj = reconstructor.reconstruct(n_play)

    # 加载视频
    wr = PyAVVideoReader(ep["wrist_path"])
    wrist_frames = wr.read_all(max_frames=n_play)
    wr.close()
    er = PyAVVideoReader(ep["external_path"])
    ext_frames = er.read_all(max_frames=n_play)
    er.close()

    n_play = min(len(action_traj),
                 len(wrist_frames) if wrist_frames else 10**9,
                 len(ext_frames) if ext_frames else 10**9)
    print(f"  Playing {n_play} frames (episode {ep['episode']})")

    # MuJoCo
    model = mujoco.MjModel.from_xml_path(scene_xml)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, 360, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.25]
    cam.distance = 0.8
    cam.azimuth = 140
    cam.elevation = -30

    # 重置到起点
    mujoco.mj_resetData(model, data)
    for i, name in enumerate(JOINT_NAMES):
        data.ctrl[model.actuator(name).id] = action_traj[0][i]
    for _ in range(50):
        mujoco.mj_step(model, data)

    # 用 PyAV 写视频(OpenCV mp4v 在此环境不稳定)
    import av as avlib
    os.makedirs(os.path.dirname(record_path) or ".", exist_ok=True)
    container = avlib.open(record_path, mode="w")
    stream = container.add_stream("h264", rate=30)
    stream.width = 1280
    stream.height = 760
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "23", "preset": "fast"}

    # 同时保存几张关键帧做 contact sheet
    sheet_frames = []
    sheet_indices = np.linspace(0, n_play - 1, min(6, n_play), dtype=int)

    for fi in range(n_play):
        # 设置动作
        for i, name in enumerate(JOINT_NAMES):
            data.ctrl[model.actuator(name).id] = action_traj[fi][i]
        for _ in range(3):
            mujoco.mj_step(model, data)

        if fi % 2 == 0:
            renderer.update_scene(data, camera=cam)
            mj_bgr = cv2.cvtColor(np.array(renderer.render()), cv2.COLOR_RGB2BGR)

        # 拼接(统一缩放到 640x400)
        panels = []
        if ext_frames:
            ef = ext_frames[fi]
            ef = cv2.resize(ef, (640, 400))
            panels.append(ef)
        if wrist_frames:
            wf = wrist_frames[fi]
            wf = cv2.resize(wf, (640, 400))
            panels.append(wf)
        top = np.hstack(panels) if len(panels) > 1 else panels[0]
        mj_resized = cv2.resize(mj_bgr, (top.shape[1], 360))
        canvas = np.vstack([top, mj_resized])

        cv2.putText(canvas, f"ep={ep['episode']} frame={fi}/{n_play}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 255), 1)
        # 写入 PyAV (需要 RGB)
        frame = avlib.VideoFrame.from_ndarray(
            cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)

        if fi in sheet_indices:
            sheet_frames.append(canvas)

        if fi % 100 == 0:
            print(f"    frame {fi}/{n_play}")

    # flush
    for packet in stream.encode():
        container.mux(packet)
    container.close()

    # 保存 contact sheet
    if sheet_frames:
        cols = min(3, len(sheet_frames))
        rows = (len(sheet_frames) + cols - 1) // cols
        h, w = sheet_frames[0].shape[:2]
        # 缩小每帧到 1/2
        sw, sh = w // 2, h // 2
        sheet = np.full((rows * (sh + 4) + 4, cols * (sw + 4) + 4, 3), 16, dtype=np.uint8)
        for i, im in enumerate(sheet_frames):
            r, c = i // cols, i % cols
            im_s = cv2.resize(im, (sw, sh))
            y, x = 4 + r * (sh + 4), 4 + c * (sw + 4)
            sheet[y:y + sh, x:x + sw] = im_s
        sheet_path = record_path.replace(".mp4", "_preview.png")
        cv2.imwrite(sheet_path, sheet)
        print(f"  Preview sheet -> {sheet_path}")

    print(f"\n  Done! Video saved -> {record_path} ({os.path.getsize(record_path) // 1024} KB)")


if __name__ == "__main__":
    main()
