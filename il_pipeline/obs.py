"""obs.py — OpenCV 观测图像预处理

职责:
  - 把 MuJoCo 渲染的 RGB 图像预处理成策略网络输入特征
  - 在图像上叠加任务目标标记(可视化 + 让目标出现在观测里)
  - 提供两种特征: 原始像素(resize+归一化) / 简化视觉特征(目标像素坐标)

设计要点:
  - 目标位置在 world frame,需要投影到图像像素(用 MuJoCo 相机投影)
  - 简化特征(目标像素偏移 + 关节角)让 BC-MLP 能快速学到策略,演示效果好
  - 全程用 OpenCV,匹配岗位"OpenCV 观测预处理"要求
"""
from __future__ import annotations
import cv2
import numpy as np


class ObsProcessor:
    """观测预处理器

    Args:
        image_size: 预处理后图像尺寸 (H, W)
        use_edge: 是否拼接 Canny 边缘特征(双通道)
        normalize: 是否归一化到 [0,1]
        use_hsv: 是否转 HSV(对光照变化鲁棒)
    """

    def __init__(self, image_size: tuple[int, int] = (96, 96),
                 use_edge: bool = True, normalize: bool = True,
                 use_hsv: bool = False):
        self.image_size = image_size
        self.use_edge = use_edge
        self.normalize = normalize
        self.use_hsv = use_hsv

    def preprocess(self, rgb: np.ndarray, target_pos_world: np.ndarray,
                   ee_pos_world: np.ndarray) -> np.ndarray:
        """主预处理函数

        Args:
            rgb: MuJoCo 渲染的 RGB 图像 (H, W, 3)
            target_pos_world: 目标在世界坐标系的 xyz
            ee_pos_world: 末端在世界坐标系的 xyz

        Returns:
            处理后的图像 (H, W, C), uint8 或 float32
        """
        # RGB -> BGR(OpenCV 默认)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # 在图像上绘制目标和末端标记(让目标信息进入观测)
        bgr = self._draw_markers(bgr, target_pos_world, ee_pos_world)

        # resize
        bgr = cv2.resize(bgr, (self.image_size[1], self.image_size[0]),
                         interpolation=cv2.INTER_AREA)

        # 颜色空间转换
        if self.use_hsv:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        channels = [bgr]

        # 边缘特征(可选)
        if self.use_edge:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            edge = cv2.Canny(gray, 50, 150)
            edge = edge[:, :, None]  # (H, W, 1)
            channels.append(edge)

        out = np.concatenate(channels, axis=-1)  # (H, W, C)

        if self.normalize:
            out = out.astype(np.float32) / 255.0

        return out

    def _draw_markers(self, bgr: np.ndarray,
                      target_pos: np.ndarray, ee_pos: np.ndarray) -> np.ndarray:
        """在图像上绘制目标(绿)和末端(红)标记

        使用简化的正交投影(xyz -> 像素),不依赖 MuJoCo 相机矩阵。
        这种近似对这个任务够用(相机俯视固定)。
        """
        h, w = bgr.shape[:2]
        # 简化投影: 取 xz 平面映射到图像
        # 相机看向原点,x->横向, z->纵向, y用于深度模糊
        def world_to_pixel(p):
            # 相机参数(与 env.py 的 camera 配置对应)
            # 视场约 1m,中心 (0, 0.25)
            px = int(w / 2 + p[0] * w / 1.2)
            py = int(h / 2 - (p[2] - 0.25) * h / 1.0)
            return np.clip(px, 0, w - 1), np.clip(py, 0, h - 1)

        # 目标(绿色实心圆)
        tx, ty = world_to_pixel(target_pos)
        cv2.circle(bgr, (tx, ty), 8, (0, 255, 0), -1)
        cv2.circle(bgr, (tx, ty), 8, (255, 255, 255), 2)

        # 末端(红色实心圆)
        ex, ey = world_to_pixel(ee_pos)
        cv2.circle(bgr, (ex, ey), 6, (0, 0, 255), -1)

        # 连线(显示距离)
        cv2.line(bgr, (tx, ty), (ex, ey), (255, 255, 0), 1)

        return bgr

    def to_feature(self, obs: dict) -> np.ndarray:
        """把观测转成 BC-MLP 可用的 1D 特征向量

        简化策略: 不用图像像素(那需要 CNN),而是用
        [joint_pos(6), target_pos(3), ee_pos(3)] = 12 维

        Args:
            obs: env 返回的观测 dict

        Returns:
            1D 特征向量 (12,)
        """
        feat = np.concatenate([
            obs["joint_pos"],      # 6
            obs["target_pos"],     # 3
            obs["ee_position"] if "ee_position" in obs
            else np.zeros(3),      # 3
        ]).astype(np.float32)
        return feat

    def image_to_feature(self, image: np.ndarray) -> np.ndarray:
        """把预处理后的图像展平为 1D 特征(供图像策略用)

        Args:
            image: preprocess() 的输出 (H, W, C)

        Returns:
            展平向量 (H*W*C,)
        """
        return image.flatten().astype(np.float32)


def make_obs_processor(cfg: dict) -> ObsProcessor:
    """从配置字典构造 ObsProcessor"""
    return ObsProcessor(
        image_size=tuple(cfg["image_size"]),
        use_edge=cfg["use_edge"],
        normalize=cfg["normalize"],
        use_hsv=cfg["use_hsv"],
    )
