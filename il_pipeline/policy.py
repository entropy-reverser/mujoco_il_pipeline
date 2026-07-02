"""policy.py — 策略模型 + 训练

职责:
  - 定义 PolicyBase 抽象接口(供 ACT/Diffusion Policy 后续接入)
  - 实现 BCMLP: 纯 numpy 实现的行为克隆 MLP(含前向/反向传播)
  - 提供 train/predict/save/load 完整生命周期

设计要点:
  - **纯 numpy 实现**: 不依赖 torch,展示对反向传播原理的掌握
  - **接口抽象**: PolicyBase 让 Phase 2 插入 torch 版 ACT 零成本
  - **MLP 结构**: obs(12) -> 128 -> 128 -> action(6), ReLU + 线性输出
  - **训练**: SGD + momentum, MSE loss, mini-batch
  - **权重存储**: npz 格式(无需 pickle,跨版本兼容)
"""
from __future__ import annotations
import os
import numpy as np


# ============================================================
# 策略抽象基类
# ============================================================

class PolicyBase:
    """策略基类: 定义 predict/train/save/load 接口

    子类需要实现:
      - predict(obs_feature) -> action
      - train(dataset, obs_processor) -> loss_history
      - save(path) / load(path)
    """

    def predict(self, obs_feature: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def train(self, features: np.ndarray, actions: np.ndarray,
              **kwargs) -> list[float]:
        raise NotImplementedError

    def save(self, path: str):
        raise NotImplementedError

    def load(self, path: str):
        raise NotImplementedError


# ============================================================
# ACT Policy 接口桩(Phase 2 实现)
# ============================================================

class ACTPolicyStub(PolicyBase):
    """Action Chunking Transformer 策略桩

    ACT(Aloha Control Transformer)是 LeRobot 主推的视觉策略:
      - 输入: 当前图像 + 关节状态
      - 输出: 未来 K 步动作序列(chunk)
      - 结构: Transformer encoder-decoder + CVAE

    Phase 2 接入 torch 后实现。这里只占位,展示对 ACT 架构的理解。
    """

    def __init__(self, chunk_size: int = 10, hidden_dim: int = 256,
                 n_heads: int = 4, n_layers: int = 4):
        self.chunk_size = chunk_size
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.n_layers = n_layers
        self._weights = None  # 占位

    def predict(self, obs_feature: np.ndarray) -> np.ndarray:
        raise NotImplementedError("ACT 需要 torch,Phase 2 实现")

    def train(self, *args, **kwargs):
        raise NotImplementedError("ACT 需要 torch,Phase 2 实现")


class DiffusionPolicyStub(PolicyBase):
    """Diffusion Policy 策略桩

    Diffusion Policy 用 DDPM 学习动作分布:
      - 输入: 观测条件(图像 + 状态)
      - 输出: 去噪后的动作序列
      - 训练: 加噪 -> 预测噪声 -> 迭代去噪

    Phase 2 接入 torch 后实现。
    """

    def __init__(self, n_diffusion_steps: int = 100, hidden_dim: int = 256):
        self.n_diffusion_steps = n_diffusion_steps
        self.hidden_dim = hidden_dim

    def predict(self, obs_feature: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Diffusion Policy 需要 torch,Phase 2 实现")


# ============================================================
# BC-MLP: 纯 numpy 行为克隆策略
# ============================================================

class BCMLP(PolicyBase):
    """行为克隆 MLP(纯 numpy 实现)

    结构: input -> Linear -> ReLU -> Linear -> ReLU -> Linear -> output

    特点:
      - 手写前向/反向传播(展示对深度学习原理的掌握)
      - SGD + momentum 优化器
      - MSE loss
      - He 初始化

    Args:
        obs_dim: 观测特征维度(默认 12: 6 关节角 + 3 目标位置 + 3 末端位置)
        action_dim: 动作维度(默认 6: 6-DOF 目标关节角)
        hidden_dims: 隐藏层维度列表
        lr: 学习率
        momentum: SGD 动量系数
    """

    def __init__(self, obs_dim: int = 12, action_dim: int = 6,
                 hidden_dims: list[int] = None,
                 lr: float = 1e-3, momentum: float = 0.9):
        if hidden_dims is None:
            hidden_dims = [128, 128]
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dims = hidden_dims
        self.lr = lr
        self.momentum = momentum

        # 初始化权重(He 初始化)
        dims = [obs_dim] + hidden_dims + [action_dim]
        self.weights = []
        self.biases = []
        self._velocities_w = []  # momentum 缓存
        self._velocities_b = []
        for i in range(len(dims) - 1):
            fan_in = dims[i]
            std = np.sqrt(2.0 / fan_in)  # He init
            w = np.random.randn(dims[i], dims[i + 1]).astype(np.float32) * std
            b = np.zeros(dims[i + 1], dtype=np.float32)
            self.weights.append(w)
            self.biases.append(b)
            self._velocities_w.append(np.zeros_like(w))
            self._velocities_b.append(np.zeros_like(b))

    # ----------------- 前向传播 -----------------

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list]:
        """前向传播,返回 (output, cache)

        Args:
            x: (batch, obs_dim)

        Returns:
            output: (batch, action_dim)
            cache: 中间值列表,供反向传播用
        """
        cache = {"x": x, "pre_acts": [], "acts": [x]}
        a = x
        n_layers = len(self.weights)

        for i in range(n_layers):
            z = a @ self.weights[i] + self.biases[i]  # (batch, dim)
            cache["pre_acts"].append(z)
            if i < n_layers - 1:
                a = np.maximum(0, z)  # ReLU
            else:
                a = z  # 最后一层线性输出
            cache["acts"].append(a)

        cache["output"] = a
        return a, cache

    def predict(self, obs_feature: np.ndarray) -> np.ndarray:
        """单样本推理(无 batch 维度)"""
        if obs_feature.ndim == 1:
            obs_feature = obs_feature[None, :]  # (1, obs_dim)
        out, _ = self.forward(obs_feature)
        return out[0]  # (action_dim,)

    # ----------------- 反向传播 -----------------

    def backward(self, cache: dict, grad_output: np.ndarray) -> tuple[list, list]:
        """反向传播

        Args:
            cache: forward 返回的缓存
            grad_output: (batch, action_dim) 输出梯度

        Returns:
            grads_w: 各层权重梯度
            grads_b: 各层偏置梯度
        """
        grads_w = [None] * len(self.weights)
        grads_b = [None] * len(self.biases)

        # 输出层: dL/dz = grad_output (线性层)
        grad_z = grad_output  # (batch, action_dim)

        for i in reversed(range(len(self.weights))):
            # dL/dW = a_{i-1}^T @ dL/dz
            a_prev = cache["acts"][i]  # (batch, dim_prev)
            grads_w[i] = a_prev.T @ grad_z / grad_z.shape[0]  # batch 平均
            grads_b[i] = grad_z.mean(axis=0)

            if i > 0:
                # dL/da_prev = dL/dz @ W^T
                grad_a_prev = grad_z @ self.weights[i].T
                # ReLU 梯度
                grad_z = grad_a_prev * (cache["pre_acts"][i - 1] > 0)

        return grads_w, grads_b

    # ----------------- 训练 -----------------

    def train(self, features: np.ndarray, actions: np.ndarray,
              epochs: int = 200, batch_size: int = 64,
              verbose: bool = True) -> list[float]:
        """训练 MLP

        Args:
            features: (N, obs_dim) 观测特征
            actions: (N, action_dim) 专家动作
            epochs: 训练轮数
            batch_size: mini-batch 大小
            verbose: 是否打印进度

        Returns:
            loss_history: 每个 epoch 的平均 loss
        """
        n = features.shape[0]
        loss_history = []

        for epoch in range(epochs):
            # 打乱
            perm = np.random.permutation(n)
            X_shuf = features[perm]
            y_shuf = actions[perm]

            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                xb = X_shuf[start:end]
                yb = y_shuf[start:end]

                # 前向
                pred, cache = self.forward(xb)
                # MSE loss: 0.5 * mean((pred - y)^2)
                diff = pred - yb
                loss = 0.5 * np.mean(diff ** 2)
                epoch_loss += loss
                n_batches += 1

                # 反向
                grad_output = diff / diff.shape[0]  # dL/dpred
                grads_w, grads_b = self.backward(cache, grad_output)

                # SGD + momentum 更新
                for i in range(len(self.weights)):
                    self._velocities_w[i] = (
                        self.momentum * self._velocities_w[i]
                        - self.lr * grads_w[i]
                    )
                    self._velocities_b[i] = (
                        self.momentum * self._velocities_b[i]
                        - self.lr * grads_b[i]
                    )
                    self.weights[i] += self._velocities_w[i]
                    self.biases[i] += self._velocities_b[i]

            epoch_loss /= max(n_batches, 1)
            loss_history.append(float(epoch_loss))

            if verbose and (epoch % 20 == 0 or epoch == epochs - 1):
                print(f"  [BCMLP] epoch {epoch:3d}/{epochs} "
                      f"loss={epoch_loss:.6f}")

        return loss_history

    # ----------------- 持久化 -----------------

    def save(self, path: str):
        """保存权重到 npz"""
        params = {}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            params[f"W{i}"] = w
            params[f"b{i}"] = b
        params["obs_dim"] = np.array(self.obs_dim)
        params["action_dim"] = np.array(self.action_dim)
        params["hidden_dims"] = np.array(self.hidden_dims)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(path, **params)
        print(f"  [BCMLP] weights saved -> {path}")

    def load(self, path: str):
        """从 npz 加载权重"""
        data = np.load(path)
        self.obs_dim = int(data["obs_dim"])
        self.action_dim = int(data["action_dim"])
        self.hidden_dims = data["hidden_dims"].tolist()
        n_layers = len(self.hidden_dims) + 1
        self.weights = [data[f"W{i}"] for i in range(n_layers)]
        self.biases = [data[f"b{i}"] for i in range(n_layers)]
        self._velocities_w = [np.zeros_like(w) for w in self.weights]
        self._velocities_b = [np.zeros_like(b) for b in self.biases]
        print(f"  [BCMLP] weights loaded <- {path}")


# ============================================================
# 工厂函数
# ============================================================

def make_policy(policy_type: str, cfg: dict) -> PolicyBase:
    """根据配置创建策略

    Args:
        policy_type: "bc_mlp" / "act_stub" / "diffusion_stub"
        cfg: 策略配置字典
    """
    if policy_type == "bc_mlp":
        bc_cfg = cfg.get("bc_mlp", {})
        return BCMLP(
            obs_dim=bc_cfg.get("obs_dim", 12),
            action_dim=bc_cfg.get("action_dim", 6),
            hidden_dims=bc_cfg.get("hidden_dims", [128, 128]),
            lr=bc_cfg.get("lr", 1e-3),
        )
    elif policy_type == "act_stub":
        return ACTPolicyStub()
    elif policy_type == "diffusion_stub":
        return DiffusionPolicyStub()
    else:
        raise ValueError(f"Unknown policy type: {policy_type}")
