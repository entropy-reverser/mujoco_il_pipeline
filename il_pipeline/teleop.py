"""teleop.py — 遥操作专家策略

职责:
  - 提供专家策略生成演示数据(模拟人类遥操作)
  - 实现 PD(比例微分)控制器: 雅可比伪逆 + 末端 PD

设计要点:
  - 真实遥操作需要人输入(键盘/手柄),这里用解析控制器模拟"专家"
  - PD 控制目标: 让末端跟踪目标位置
  - 雅可比伪逆: 把末端笛卡尔误差映射到关节角速度
  - 这是 IL 中"专家演示"的标准做法,展示对机器人控制的掌握
"""
from __future__ import annotations
import numpy as np
import mujoco


class PDSExpert:
    """基于 PD + 雅可比伪逆的专家策略

    控制律:
        ee_error = target_pos - ee_pos
        desired_ee_vel = kp_ee * ee_error
        joint_vel = J_pinv @ desired_ee_vel
        action = current_qpos + kv * joint_vel * dt

    Args:
        model: MuJoCo 模型
        data: MuJoCo 数据
        ee_body_id: 末端 body id
        joint_ids: 关节 id 列表
        qpos_adr: 关节 qpos 地址列表
        kp_ee: 末端位置比例增益
        kv: 关节速度增益
        tau_max: 最大关节速度限幅
    """

    def __init__(self, model, data, ee_body_id: int,
                 joint_ids: list[int], qpos_adr: list[int],
                 kp_ee: float = 2.0, kv: float = 0.3, tau_max: float = 3.0):
        self.model = model
        self.data = data
        self.ee_body_id = ee_body_id
        self.joint_ids = joint_ids
        self.qpos_adr = qpos_adr
        self.kp_ee = kp_ee
        self.kv = kv
        self.tau_max = tau_max
        self._n_joints = len(joint_ids)

    def expert_action(self, obs: dict) -> np.ndarray:
        """根据当前观测计算专家动作

        Args:
            obs: env 返回的观测 dict(含 joint_pos, ee_position, target_pos)

        Returns:
            6-DOF 目标关节角(rad)
        """
        target = obs["target_pos"]
        ee = obs["ee_position"]

        # 末端位置误差
        ee_error = target - ee  # (3,)

        # 计算雅可比(末端速度对关节速度)
        # MuJoCo 的 mj_jac 需要 jacp(位置) 和 jacr(旋转), point 和 body id
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        ee_point = self.data.xpos[self.ee_body_id].copy()
        mujoco.mj_jac(self.model, self.data, jacp, jacr,
                      ee_point, self.ee_body_id)

        # 提取与目标关节对应的列
        dof_adr = [self.model.jnt_dofadr[i] for i in self.joint_ids]
        J = jacp[:, dof_adr]  # (3, 6)

        # 雅可比伪逆(加阻尼避免奇异点)
        J_pinv = self._damped_pinv(J, damping=0.1)

        # 期望末端速度 = kp * 误差
        desired_ee_vel = self.kp_ee * ee_error

        # 映射到关节速度
        joint_vel_cmd = J_pinv @ desired_ee_vel  # (6,)

        # 限幅
        joint_vel_cmd = np.clip(joint_vel_cmd, -self.tau_max, self.tau_max)

        # 目标关节角 = 当前关节角 + kv * 关节速度 * dt
        current_qpos = np.array([self.data.qpos[a] for a in self.qpos_adr])
        action = current_qpos + self.kv * joint_vel_cmd

        # clip 到关节范围
        lows = np.array([self.model.jnt_range[i][0] for i in self.joint_ids])
        highs = np.array([self.model.jnt_range[i][1] for i in self.joint_ids])
        action = np.clip(action, lows, highs)

        return action.astype(np.float32)

    @staticmethod
    def _damped_pinv(J: np.ndarray, damping: float = 0.1) -> np.ndarray:
        """阻尼最小二乘伪逆(Levenberg-Marquardt 风格)

        J_pinv = J^T (J J^T + damping^2 I)^-1

        阻尼项防止奇异点处数值爆炸。
        """
        JJt = J @ J.T + (damping ** 2) * np.eye(J.shape[0])
        return J.T @ np.linalg.inv(JJt)


class KeyboardExpert:
    """键盘遥操作(占位实现,展示接口扩展点)

    真实使用时需要 cv2.waitKey 接收键盘输入,映射到关节角增量。
    Phase 2 可接入真实遥操作设备(SpaceMouse/手柄)。
    """

    def __init__(self, n_joints: int = 6, step: float = 0.05):
        self.n_joints = n_joints
        self.step = step
        self._current = np.zeros(n_joints, dtype=np.float32)

    def expert_action(self, obs: dict, key: int | None = None) -> np.ndarray:
        """根据键盘输入生成动作(占位)"""
        # 默认返回当前累积值,真实实现需要键盘事件循环
        return self._current.copy()


def make_expert(expert_type: str, env, cfg: dict):
    """工厂函数: 根据配置创建专家策略"""
    if expert_type == "pd":
        pd_cfg = cfg.get("pd", {})
        return PDSExpert(
            model=env.model,
            data=env.data,
            ee_body_id=env._ee_body_id,
            joint_ids=env._joint_ids,
            qpos_adr=env._qpos_adr,
            kp_ee=pd_cfg.get("kp", 2.0),
            kv=pd_cfg.get("kv", 0.3),
            tau_max=pd_cfg.get("tau_max", 3.0),
        )
    elif expert_type == "keyboard":
        return KeyboardExpert()
    else:
        raise ValueError(f"Unknown expert type: {expert_type}")
