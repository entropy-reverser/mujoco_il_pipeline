"""scripts/collect_demo.py — 采集专家演示数据

用法:
    python scripts/collect_demo.py [--config config/default.yaml] [--n-episodes 12]

流程:
    1. 加载 SO101 MuJoCo 环境
    2. 用 PD 专家策略 rollout 生成轨迹
    3. 每帧 OpenCV 预处理 + Parquet 落盘
    4. 计算数据集统计
"""
from __future__ import annotations
import os
import sys
import argparse

# 把项目根加入 sys.path
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..")))

from il_pipeline.env import ReachEnv
from il_pipeline.obs import make_obs_processor
from il_pipeline.dataset import ILDataset
from il_pipeline.teleop import make_expert
from il_pipeline.utils import (find_lerobot_env_root, load_config,
                               resolve_path, get_project_root, banner)


def main():
    parser = argparse.ArgumentParser(description="采集专家演示数据")
    parser.add_argument("--config", default=None, help="配置文件路径")
    parser.add_argument("--n-episodes", type=int, default=None,
                        help="覆盖配置里的 n_episodes")
    args = parser.parse_args()

    # 加载配置
    cfg = load_config(args.config)
    project_root = get_project_root()
    lerobot_root = find_lerobot_env_root()

    n_episodes = args.n_episodes or cfg["teleop"]["n_episodes"]

    # 构造环境
    scene_xml = resolve_path(cfg["env"]["scene_xml"], lerobot_root)
    env = ReachEnv(
        scene_xml_path=scene_xml,
        camera_cfg=cfg["env"]["camera"],
        task_cfg=cfg["env"]["task"],
        control_cfg=cfg["env"]["control"],
        seed=42,
    )

    # 观测预处理器
    obs_proc = make_obs_processor(cfg["obs"])

    # 数据集
    dataset_root = resolve_path(cfg["dataset"]["root"], project_root)
    dataset = ILDataset(
        root=dataset_root,
        image_subdir=cfg["dataset"]["image_subdir"],
        episode_prefix=cfg["dataset"]["episode_prefix"],
    )

    # 专家策略
    expert = make_expert(cfg["teleop"]["expert_type"], env, cfg["teleop"])

    banner(f"Collecting {n_episodes} expert demos")
    print(f"  scene_xml  : {scene_xml}")
    print(f"  dataset    : {dataset_root}")
    print(f"  expert     : {cfg['teleop']['expert_type']}")
    print(f"  max_steps  : {cfg['env']['task']['max_steps']}")
    print()

    success_count = 0
    for ep in range(n_episodes):
        obs = env.reset()
        feature = obs_proc.to_feature(obs)
        ep_reward = 0.0

        for step in range(cfg["env"]["task"]["max_steps"]):
            action = expert.expert_action(obs)
            # 预处理图像(存盘用)
            img = obs_proc.preprocess(
                obs["image_rgb"], obs["target_pos"], obs["ee_position"])

            obs, reward, done, info = env.step(action)
            feature = obs_proc.to_feature(obs)
            ep_reward += reward

            # 存帧
            dataset.add_frame(
                obs=obs,
                action=action,
                reward=reward,
                done=done,
                timestamp=step * env.model.opt.timestep * env.ctrl_cfg["n_substeps"],
                image=img,
            )

            if done:
                break

        # 存 episode
        dataset.save_episode()
        status = "SUCCESS" if info["success"] else "FAIL"
        if info["success"]:
            success_count += 1
        print(f"  Episode {ep + 1:2d}/{n_episodes}: {status} "
              f"final_dist={info['distance']:.4f} "
              f"steps={info['step']} reward={ep_reward:+.2f}")

    # 统计
    stats = dataset.compute_stats()
    dataset.write_info()

    banner("Collection Done")
    print(f"  Episodes collected : {n_episodes}")
    print(f"  Expert success     : {success_count}/{n_episodes} "
          f"({success_count / n_episodes * 100:.1f}%)")
    print(f"  Total frames       : {stats.get('n_frames', 0)}")
    print(f"  Avg episode length : {stats.get('avg_episode_length', 0):.1f} frames")
    print(f"  Dataset root       : {dataset_root}")

    env.close()


if __name__ == "__main__":
    main()
