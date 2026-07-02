"""rollout.py — 策略评测 rollout 引擎

职责:
  - 加载训练好的策略,在 env 中 rollout 评估
  - 统计成功率/平均距离/平均步数等指标
  - 可选录制评测视频(用 OpenCV VideoWriter)

设计要点:
  - 确定性评测(固定种子)和随机评测(多 episode 平均)都支持
  - 指标参考 LeRobot eval 范式: success_rate / avg_distance / avg_steps
  - 视频录制用 cv2.VideoWriter(无需 ffmpeg 命令行)
"""
from __future__ import annotations
import os
import numpy as np
import cv2

from .policy import PolicyBase


def run_episode(env, policy: PolicyBase, obs_processor,
                render: bool = False, record_video: str | None = None,
                video_fps: int = 20) -> dict:
    """运行单个 episode 的 rollout

    Args:
        env: ReachEnv 实例
        policy: 策略模型
        obs_processor: 观测预处理器
        render: 是否实时渲染(无 GUI 时无效)
        record_video: 视频保存路径(None 不录)
        video_fps: 视频帧率

    Returns:
        episode 结果 dict
    """
    obs = env.reset()
    feature = obs_processor.to_feature(obs)

    writer = None
    if record_video:
        frame = env.render()
        h, w = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        os.makedirs(os.path.dirname(record_video) or ".", exist_ok=True)
        writer = cv2.VideoWriter(record_video, fourcc, video_fps, (w, h))

    total_reward = 0.0
    distances = []
    frames = []

    while True:
        action = policy.predict(feature)
        obs, reward, done, info = env.step(action)
        feature = obs_processor.to_feature(obs)

        total_reward += reward
        distances.append(info["distance"])

        if writer is not None:
            frame = env.render()
            # 在帧上叠加信息
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.putText(frame_bgr,
                        f"dist={info['distance']:.3f} step={info['step']}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 255), 1)
            writer.write(frame_bgr)
            frames.append(frame_bgr)

        if done:
            break

    if writer is not None:
        writer.release()

    return {
        "success": info["success"],
        "final_distance": info["distance"],
        "avg_distance": float(np.mean(distances)),
        "total_reward": total_reward,
        "n_steps": info["step"],
        "frames": frames if record_video else None,
    }


def evaluate(env, policy: PolicyBase, obs_processor,
             n_episodes: int = 8, seed: int | None = None,
             record_video: str | None = None) -> dict:
    """运行多 episode 评测,统计汇总指标

    Args:
        env: ReachEnv 实例
        policy: 策略模型
        obs_processor: 观测预处理器
        n_episodes: 评测 episode 数
        seed: 随机种子(None 用 env 默认)
        record_video: 只录第一个 episode

    Returns:
        汇总指标 dict
    """
    results = []
    print(f"\n{'=' * 60}")
    print(f"Evaluating policy over {n_episodes} episodes...")
    print(f"{'=' * 60}")

    for i in range(n_episodes):
        video_path = record_video if i == 0 else None
        result = run_episode(env, policy, obs_processor,
                             render=False, record_video=video_path)
        results.append(result)
        status = "SUCCESS" if result["success"] else "FAIL"
        print(f"  Episode {i + 1:2d}/{n_episodes}: {status} "
              f"dist={result['final_distance']:.4f} "
              f"steps={result['n_steps']} "
              f"reward={result['total_reward']:+.2f}")

    # 汇总统计
    success_rate = sum(r["success"] for r in results) / len(results)
    avg_final_dist = float(np.mean([r["final_distance"] for r in results]))
    avg_steps = float(np.mean([r["n_steps"] for r in results]))
    avg_reward = float(np.mean([r["total_reward"] for r in results]))

    summary = {
        "n_episodes": n_episodes,
        "success_rate": success_rate,
        "avg_final_distance": avg_final_dist,
        "avg_steps": avg_steps,
        "avg_reward": avg_reward,
        "results": results,
    }

    print(f"\n{'─' * 60}")
    print(f"  Success Rate     : {success_rate * 100:.1f}%")
    print(f"  Avg Final Dist   : {avg_final_dist:.4f} m")
    print(f"  Avg Steps        : {avg_steps:.1f}")
    print(f"  Avg Total Reward : {avg_reward:+.2f}")
    print(f"{'─' * 60}")

    return summary
