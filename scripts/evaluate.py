"""scripts/evaluate.py — 评测训练好的策略

用法:
    python scripts/evaluate.py [--config config/default.yaml] [--n-episodes 8]

流程:
    1. 加载训练好的策略权重
    2. 在 MuJoCo 中 rollout 评估
    3. 统计成功率/平均距离/步数
    4. 录制第一个 episode 的视频
"""
from __future__ import annotations
import os
import sys
import argparse
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..")))

from il_pipeline.env import ReachEnv
from il_pipeline.obs import make_obs_processor
from il_pipeline.policy import make_policy
from il_pipeline.rollout import evaluate
from il_pipeline.utils import (find_lerobot_env_root, load_config,
                               resolve_path, get_project_root, banner)


def main():
    parser = argparse.ArgumentParser(description="评测策略")
    parser.add_argument("--config", default=None)
    parser.add_argument("--n-episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_root = get_project_root()
    lerobot_root = find_lerobot_env_root()

    n_episodes = args.n_episodes or cfg["rollout"]["n_episodes"]

    # 构造环境
    scene_xml = resolve_path(cfg["env"]["scene_xml"], lerobot_root)
    env = ReachEnv(
        scene_xml_path=scene_xml,
        camera_cfg=cfg["env"]["camera"],
        task_cfg=cfg["env"]["task"],
        control_cfg=cfg["env"]["control"],
        seed=args.seed,
    )
    obs_proc = make_obs_processor(cfg["obs"])

    # 加载策略
    policy = make_policy(cfg["policy"]["type"], cfg["policy"])
    weights_path = resolve_path(cfg["policy"]["weights_path"], project_root)
    policy.load(weights_path)

    # 评测
    video_path = None if args.no_video else resolve_path(
        cfg["rollout"]["video_path"], project_root)

    summary = evaluate(
        env, policy, obs_proc,
        n_episodes=n_episodes,
        seed=args.seed,
        record_video=video_path,
    )

    # 保存结果
    results_path = resolve_path("data/eval_results.json", project_root)
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    # 去掉不可序列化的 frames
    summary_clean = {k: v for k, v in summary.items() if k != "results"}
    summary_clean["results"] = [
        {k: v for k, v in r.items() if k != "frames"} for r in summary["results"]
    ]
    with open(results_path, "w") as f:
        json.dump(summary_clean, f, indent=2)
    print(f"\n  Results saved -> {results_path}")

    env.close()


if __name__ == "__main__":
    main()
