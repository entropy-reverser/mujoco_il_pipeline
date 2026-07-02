"""scripts/visualize.py — 可视化数据集

用法:
    python scripts/visualize.py [--config config/default.yaml] [--episode 0]

功能:
    1. 加载指定 episode 的 parquet
    2. 拼接前 N 帧图像为 contact sheet
    3. 绘制关节角轨迹图
    4. 输出数据集统计概览
"""
from __future__ import annotations
import os
import sys
import argparse
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..")))

from il_pipeline.dataset import ILDataset
from il_pipeline.utils import load_config, resolve_path, get_project_root, banner


def make_contact_sheet(images: list[np.ndarray], cols: int = 4,
                       pad: int = 4) -> np.ndarray:
    """把多张图拼成网格"""
    n = len(images)
    if n == 0:
        return np.zeros((100, 100, 3), dtype=np.uint8)
    rows = (n + cols - 1) // cols
    h, w = images[0].shape[:2]
    sheet = np.full((rows * (h + pad) + pad, cols * (w + pad) + pad, 3),
                    16, dtype=np.uint8)
    for i, im in enumerate(images):
        r, c = i // cols, i % cols
        y, x = pad + r * (h + pad), pad + c * (w + pad)
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        sheet[y:y + h, x:x + w] = im
    return sheet


def plot_joint_trajectories(df, save_path: str, joint_names: list[str]):
    """绘制 6-DOF 关节角轨迹(用 OpenCV 画)"""
    W, H = 900, 500
    canvas = np.full((H, W, 3), 30, dtype=np.uint8)
    margin = 50
    plot_w = W - 2 * margin
    plot_h = H - 2 * margin

    n_frames = len(df)
    states = np.array(df["observation.state"].tolist(), dtype=np.float32)  # (N, 6)
    actions = np.array(df["action"].tolist(), dtype=np.float32)

    all_vals = np.concatenate([states.flatten(), actions.flatten()])
    y_min, y_max = float(all_vals.min()), float(all_vals.max())
    y_range = max(y_max - y_min, 1e-6)

    # 坐标轴
    cv2.line(canvas, (margin, margin), (margin, H - margin), (180, 180, 180), 1)
    cv2.line(canvas, (margin, H - margin), (W - margin, H - margin), (180, 180, 180), 1)
    cv2.putText(canvas, f"y=[{y_min:.2f}, {y_max:.2f}] rad", (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(canvas, f"frames={n_frames}", (W - 120, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(canvas, "Joint Trajectories (state=solid, action=dashed)",
                (W // 2 - 150, H - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
              (255, 0, 255), (255, 255, 0)]

    for j in range(6):
        # 状态(实线)
        pts = []
        for i in range(n_frames):
            x = margin + int(i / max(n_frames - 1, 1) * plot_w)
            y = H - margin - int((states[i, j] - y_min) / y_range * plot_h)
            pts.append((x, y))
        for i in range(1, len(pts)):
            cv2.line(canvas, pts[i - 1], pts[i], colors[j], 2)
        # 动作(虚线 - 用浅色)
        pts_a = []
        for i in range(n_frames):
            x = margin + int(i / max(n_frames - 1, 1) * plot_w)
            y = H - margin - int((actions[i, j] - y_min) / y_range * plot_h)
            pts_a.append((x, y))
        for i in range(1, len(pts_a), 2):  # 隔点画虚线
            cv2.line(canvas, pts_a[i - 1], pts_a[i],
                     tuple(c // 2 for c in colors[j]), 1)

        # 图例
        legend_x = W - margin - 100
        legend_y = margin + 15 + j * 20
        cv2.line(canvas, (legend_x, legend_y), (legend_x + 20, legend_y),
                 colors[j], 2)
        cv2.putText(canvas, joint_names[j][:12], (legend_x + 25, legend_y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    cv2.imwrite(save_path, canvas)
    print(f"  Joint trajectories -> {save_path}")


def main():
    parser = argparse.ArgumentParser(description="可视化数据集")
    parser.add_argument("--config", default=None)
    parser.add_argument("--episode", type=int, default=0,
                        help="要可视化的 episode 序号(-1 = 全部)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_root = get_project_root()
    dataset_root = resolve_path(cfg["dataset"]["root"], project_root)

    dataset = ILDataset(root=dataset_root,
                        image_subdir=cfg["dataset"]["image_subdir"],
                        episode_prefix=cfg["dataset"]["episode_prefix"])

    episodes = dataset.list_episodes()
    if not episodes:
        print("数据集为空,请先运行 collect_demo.py")
        return

    banner(f"Dataset Overview: {dataset_root}")
    print(f"  Episodes       : {episodes}")
    print(f"  Total episodes : {len(episodes)}")

    # 统计
    df_all = dataset.load_all()
    print(f"  Total frames   : {len(df_all)}")
    print(f"  Avg ep length  : {df_all.groupby('episode_index').size().mean():.1f}")
    print(f"  Success rate   : {df_all.groupby('episode_index')['done'].last().mean():.1%}")

    # 可视化指定 episode
    ep_idx = args.episode if args.episode >= 0 else episodes[0]
    if ep_idx not in episodes:
        print(f"  Episode {ep_idx} 不存在,用 {episodes[0]} 代替")
        ep_idx = episodes[0]

    df = dataset.load_episode(ep_idx)
    print(f"\n  Visualizing episode {ep_idx} ({len(df)} frames)")

    # 加载图像拼图
    images = []
    n_show = min(8, len(df))
    step = max(1, len(df) // n_show)
    for i in range(0, len(df), step):
        row = df.iloc[i]
        if row["observation.image_path"]:
            try:
                img = dataset.load_image(row["observation.image_path"])
                images.append(img)
            except Exception as e:
                print(f"  警告: 无法加载图像 {row['observation.image_path']}: {e}")

    out_dir = resolve_path("data/visualization", project_root)
    os.makedirs(out_dir, exist_ok=True)

    if images:
        sheet = make_contact_sheet(images, cols=4)
        sheet_path = os.path.join(out_dir, f"episode_{ep_idx:04d}_contact_sheet.png")
        cv2.imwrite(sheet_path, sheet)
        print(f"  Contact sheet  -> {sheet_path}")

    # 关节轨迹图
    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex",
                   "wrist_flex", "wrist_roll", "gripper"]
    traj_path = os.path.join(out_dir, f"episode_{ep_idx:04d}_trajectories.png")
    plot_joint_trajectories(df, traj_path, joint_names)

    banner("Visualization Done")


if __name__ == "__main__":
    main()
