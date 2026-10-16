# Weighing environment

This package contains the Isaac Lab physical environment used by the weighing agent: spoon motion, rigid powder particles, action decoding, and the USD scene assets. Endpoint data collection and perception training are outside this release.

The task wrapper in `weighing/task_environment.py` adds target-mass reward, success, overshoot, and timeout semantics.

---

# 中文翻译

## 称量环境

本包包含称量智能体使用的 Isaac Lab 物理环境：勺子运动、刚体粉末粒子、动作解码和 USD 场景资产。本次发布不包含 endpoint 数据采集和感知训练。

`weighing/task_environment.py` 中的任务包装器负责添加目标质量 reward、成功、过冲和超时语义。
