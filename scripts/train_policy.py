"""scripts/train_policy.py — 训练 BC-MLP 策略

用法:
    python scripts/train_policy.py [--config config/default.yaml]
                                   [--epochs 200] [--batch-size 64]

流程:
    1. 加载 parquet 数据集
    2. 拼接 (obs_feature, action) 训练对
    3. numpy MLP 反向传播训练
    4. 保存权重到 npz
    5. 绘制 loss 曲线
"""
from __future__ import annotations
import os
import sys
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..")))

from il_pipeline.dataset import ILDataset
from il_pipeline.policy import make_policy
from il_pipeline.utils import load_config, resolve_path, get_project_root, banner


def build_training_data(dataset: ILDataset) -> tuple[np.ndarray, np.ndarray]:
    """从数据集构建训练数据

    Returns:
        features: (N, 12) [joint_pos(6), target_pos(3), ee_pos(3)]
        actions:  (N, 6)  专家动作
    """
    df = dataset.load_all()
    if df.empty:
        raise ValueError("数据集为空,请先运行 collect_demo.py")

    features = []
    actions = []
    for _, row in df.iterrows():
        feat = np.concatenate([
            np.array(row["observation.state"], dtype=np.float32),    # 6
            np.array(row["observation.target_pos"], dtype=np.float32),  # 3
            np.array(row["observation.ee_pos"], dtype=np.float32),   # 3
        ])
        features.append(feat)
        actions.append(np.array(row["action"], dtype=np.float32))

    return np.array(features, dtype=np.float32), np.array(actions, dtype=np.float32)


def plot_loss(loss_history: list[float], save_path: str):
    """绘制 loss 曲线(用 OpenCV 画,无需 matplotlib)"""
    import cv2
    if not loss_history:
        return
    W, H = 600, 400
    canvas = np.full((H, W, 3), 30, dtype=np.uint8)
    margin = 40
    plot_w = W - 2 * margin
    plot_h = H - 2 * margin

    max_loss = max(loss_history)
    min_loss = min(loss_history)
    loss_range = max(max_loss - min_loss, 1e-8)

    # 坐标轴
    cv2.line(canvas, (margin, margin), (margin, H - margin), (200, 200, 200), 1)
    cv2.line(canvas, (margin, H - margin), (W - margin, H - margin), (200, 200, 200), 1)
    cv2.putText(canvas, f"max={max_loss:.4f}", (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(canvas, f"min={min_loss:.4f}", (5, H - margin + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(canvas, f"epochs={len(loss_history)}", (W - 120, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(canvas, "BC-MLP Training Loss", (W // 2 - 80, H - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # loss 曲线
    n = len(loss_history)
    for i in range(1, n):
        x0 = margin + int((i - 1) / max(n - 1, 1) * plot_w)
        y0 = H - margin - int((loss_history[i - 1] - min_loss) / loss_range * plot_h)
        x1 = margin + int(i / max(n - 1, 1) * plot_w)
        y1 = H - margin - int((loss_history[i] - min_loss) / loss_range * plot_h)
        cv2.line(canvas, (x0, y0), (x1, y1), (0, 200, 100), 2)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    cv2.imwrite(save_path, canvas)
    print(f"  Loss curve saved -> {save_path}")


def main():
    parser = argparse.ArgumentParser(description="训练 BC-MLP 策略")
    parser.add_argument("--config", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_root = get_project_root()
    dataset_root = resolve_path(cfg["dataset"]["root"], project_root)

    # 加载数据
    dataset = ILDataset(root=dataset_root,
                        image_subdir=cfg["dataset"]["image_subdir"],
                        episode_prefix=cfg["dataset"]["episode_prefix"])
    features, actions = build_training_data(dataset)

    banner("Training Data Summary")
    print(f"  Dataset root   : {dataset_root}")
    print(f"  N samples      : {features.shape[0]}")
    print(f"  Obs dim        : {features.shape[1]}")
    print(f"  Action dim     : {actions.shape[1]}")
    print(f"  Episodes       : {len(dataset.list_episodes())}")

    # 构造策略
    policy_cfg = cfg["policy"]
    bc_cfg = policy_cfg.get("bc_mlp", {})
    epochs = args.epochs or bc_cfg.get("epochs", 200)
    batch_size = args.batch_size or bc_cfg.get("batch_size", 64)

    policy = make_policy(policy_cfg["type"], policy_cfg)

    banner(f"Training {policy_cfg['type']} (epochs={epochs}, batch={batch_size})")

    # 训练
    loss_history = policy.train(
        features, actions,
        epochs=epochs,
        batch_size=batch_size,
        verbose=True,
    )

    # 保存权重
    weights_path = resolve_path(policy_cfg["weights_path"], project_root)
    policy.save(weights_path)

    # 绘制 loss 曲线
    loss_plot = os.path.join(os.path.dirname(weights_path), "loss_curve.png")
    plot_loss(loss_history, loss_plot)

    banner("Training Done")
    print(f"  Final loss     : {loss_history[-1]:.6f}")
    print(f"  Weights        : {weights_path}")
    print(f"  Loss curve     : {loss_plot}")


if __name__ == "__main__":
    main()
