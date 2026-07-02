"""env.py — MuJoCo SO101 任务环境封装

职责:
  - 加载 SO101 机械臂 + 动态拼装任务场景(目标点 + 相机)
  - 提供 reset/step/render 标准接口(类 gym 风格)
  - 维护 episode 内状态(步数、末端位置、目标位置)

设计要点:
  - 不修改 SO101 原始 XML,通过 MuJoCo 的 include + 运行时 site 注入目标
  - 用 mujoco.Renderer 做 offscreen 渲染(避免 GUI 依赖,可跑在无显示环境)
  - PD 控制由 teleop 模块负责,env 只接收 action(目标关节角)
"""
from __future__ import annotations
import os
import numpy as np
import mujoco

# SO101 6-DOF 关节名(与 so101_new_calib.xml 一致)
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex",
               "wrist_flex", "wrist_roll", "gripper"]

# 默认 home 位姿(关节角,弧度)
HOME_QPOS = np.array([0.0, 0.3, -0.6, 0.4, 0.0, 0.0])


class ReachEnv:
    """视觉伺服到达任务环境

    任务: SO101 末端需要到达场景中随机生成的目标点。
    观测: 相机 RGB 图像 + 关节状态。
    动作: 6-DOF 目标关节角(rad)。
    """

    def __init__(self, scene_xml_path: str, camera_cfg: dict, task_cfg: dict,
                 control_cfg: dict, seed: int | None = None):
        """
        Args:
            scene_xml_path: SO101 scene.xml 绝对路径
            camera_cfg: 相机配置 {height, width, pos, quat}
            task_cfg: 任务配置 {target_radius_range, target_height_range,
                                success_threshold, max_steps}
            control_cfg: 控制配置 {n_substeps, action_smoothing}
            seed: 随机种子
        """
        self.scene_xml_path = scene_xml_path
        self.cam_cfg = camera_cfg
        self.task_cfg = task_cfg
        self.ctrl_cfg = control_cfg

        self.rng = np.random.default_rng(seed)

        # 加载模型 — 用 SO101 的 so101_new_calib.xml(已含完整 worldbody)
        # 我们在 reset 时通过 mjModel 动态添加 target site(MuJoCo 运行时支持)
        self.model = mujoco.MjModel.from_xml_path(scene_xml_path)
        self.data = mujoco.MjData(self.model)

        # 关节 id 缓存
        self._joint_ids = [self.model.joint(n).id for n in JOINT_NAMES]
        self._qpos_adr = [self.model.jnt_qposadr[i] for i in self._joint_ids]
        self._qvel_adr = [self.model.jnt_dofadr[i] for i in self._joint_ids]

        # 末端 site id(SO101 末端在 wrist/body 链末端,用 gripper site 近似)
        # SO101 scene 里没有显式 end_effector site,用最后一个 body 的 site
        # 实际用 wrist 相关 body 的 xpos 作为末端
        self._ee_body_id = self._find_end_effector_body()

        # 渲染器
        self.renderer = mujoco.Renderer(
            self.model, camera_cfg["height"], camera_cfg["width"])
        self._cam = self._setup_camera()

        # 运行时状态
        self._step_count = 0
        self._target_pos = np.zeros(3)
        self._prev_action = HOME_QPOS.copy()

    def _find_end_effector_body(self) -> int:
        """找末端 body(SO101 的 wrist_roll_follower 或最后一个 body)"""
        # SO101 链: base -> shoulder -> upper_arm -> lower_arm ->
        #           wrist_roll -> wrist_roll_follower
        for name in ["wrist_roll_follower", "wrist_roll", "lower_arm",
                     "moving_jaw", "gripper"]:
            try:
                return self.model.body(name).id
            except KeyError:
                continue
        # fallback: 最后一个非 world body
        return self.model.nbody - 1

    def _setup_camera(self) -> mujoco.MjvCamera:
        """配置 MuJoCo 渲染相机"""
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.0, 0.0, 0.25]
        cam.distance = 1.0
        cam.azimuth = 130
        cam.elevation = -25
        return cam

    # ----------------- 核心接口 -----------------

    def reset(self) -> dict:
        """重置环境: 随机化目标位置,机械臂归位,返回首帧观测"""
        mujoco.mj_resetData(self.model, self.data)

        # 机械臂归位
        for i, adr in enumerate(self._qpos_adr):
            self.data.qpos[adr] = HOME_QPOS[i]
        mujoco.mj_forward(self.model, self.data)

        # 随机目标位置(在机械臂工作空间内)
        radius = self.rng.uniform(*self.task_cfg["target_radius_range"])
        angle = self.rng.uniform(0, np.pi)
        height = self.rng.uniform(*self.task_cfg["target_height_range"])
        self._target_pos = np.array([radius * np.cos(angle),
                                     radius * np.sin(angle) * 0.3,  # 限制 y
                                     height])

        # 在 MuJoCo 里用 site 可视化目标(运行时添加)
        self._inject_target_site()

        self._step_count = 0
        self._prev_action = HOME_QPOS.copy()

        # 物理稳定
        for _ in range(20):
            mujoco.mj_step(self.model, self.data)

        return self._get_obs()

    def _inject_target_site(self):
        """运行时把目标位置写入一个已有的 site,或用 geom 标记

        SO101 scene.xml 没有 target site,我们用 worldbody 的 geom
        不可动态添加,所以改用: 在 render 时叠加目标标记(OpenCV 画)
        这里只记录目标位置,渲染标记由 obs.py 的 preprocess 负责。
        """
        # 不修改 XML,目标位置由 obs 模块在图像上绘制
        pass

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, dict]:
        """执行一步

        Args:
            action: 6-DOF 目标关节角(rad)

        Returns:
            obs: 新观测
            reward: 步内奖励(负末端距离)
            done: 是否终止(成功或超步数)
            info: 辅助信息
        """
        action = np.clip(action, self._action_low(), self._action_high())

        # 动作平滑(指数滤波),避免抖动
        smooth = self.ctrl_cfg["action_smoothing"]
        action = smooth * self._prev_action + (1 - smooth) * action
        self._prev_action = action

        # 设置 actuator 控制目标(SO101 是 position actuator, ctrl 即目标角度)
        for i, name in enumerate(JOINT_NAMES):
            try:
                aid = self.model.actuator(name).id
                self.data.ctrl[aid] = action[i]
            except KeyError:
                # gripper 可能没有 actuator,跳过
                pass

        # 推进物理(PD 需要多步收敛)
        for _ in range(self.ctrl_cfg["n_substeps"]):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1

        # 计算奖励和终止
        ee_pos = self._get_ee_position()
        dist = float(np.linalg.norm(ee_pos - self._target_pos))
        reward = -dist

        success = dist < self.task_cfg["success_threshold"]
        timeout = self._step_count >= self.task_cfg["max_steps"]
        done = success or timeout

        info = {
            "ee_position": ee_pos.copy(),
            "target_position": self._target_pos.copy(),
            "distance": dist,
            "success": success,
            "step": self._step_count,
        }
        return self._get_obs(), reward, done, info

    def _get_obs(self) -> dict:
        """获取观测: 关节状态 + 末端位置 + 渲染图像"""
        qpos = np.array([self.data.qpos[a] for a in self._qpos_adr])
        qvel = np.array([self.data.qvel[a] for a in self._qvel_adr])
        ee_pos = self._get_ee_position()

        # 渲染图像
        self.renderer.update_scene(self.data, camera=self._cam)
        rgb = np.array(self.renderer.render())  # (H, W, 3)

        return {
            "joint_pos": qpos.astype(np.float32),
            "joint_vel": qvel.astype(np.float32),
            "ee_position": ee_pos.astype(np.float32),
            "image_rgb": rgb,
            "target_pos": self._target_pos.astype(np.float32),
        }

    def _get_ee_position(self) -> np.ndarray:
        """末端在世界坐标系的 xyz"""
        return self.data.xpos[self._ee_body_id].copy()

    def _action_low(self) -> np.ndarray:
        """关节角下限(从 model 读)"""
        return np.array([self.model.jnt_range[i][0] for i in self._joint_ids])

    def _action_high(self) -> np.ndarray:
        """关节角上限"""
        return np.array([self.model.jnt_range[i][1] for i in self._joint_ids])

    def render(self) -> np.ndarray:
        """渲染当前场景(带目标标记)"""
        self.renderer.update_scene(self.data, camera=self._cam)
        return np.array(self.renderer.render())

    def get_state(self) -> dict:
        """获取完整状态(供 ROS2 桥接用)"""
        return {
            "joint_pos": np.array([self.data.qpos[a] for a in self._qpos_adr]),
            "joint_vel": np.array([self.data.qvel[a] for a in self._qvel_adr]),
            "ee_position": self._get_ee_position(),
            "target_position": self._target_pos.copy(),
            "step": self._step_count,
        }

    def close(self):
        """释放资源"""
        self.renderer.close()
