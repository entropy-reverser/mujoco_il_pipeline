"""mujoco_il_pipeline — MuJoCo 模仿学习数据闭环

子模块:
  env      - MuJoCo SO101 任务环境封装
  obs      - OpenCV 观测图像预处理
  dataset  - LeRobot 风格 Parquet episode 数据管理
  teleop   - 脚本专家策略(用于演示数据采集)
  policy   - 策略模型基类 + numpy BC-MLP 实现
  rollout  - 策略评测 rollout 引擎
"""
__version__ = "0.1.0"
