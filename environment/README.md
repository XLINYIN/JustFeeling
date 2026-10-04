# 粉末与勺子环境

本包提供 Isaac Lab 中仅包含勺子和刚体粉末的物理环境，不包含 SAC learner、replay buffer、目标质量 reward 或称量终止策略。环境用于 endpoint 试探以及生成供感知模型编码的固定历史。

## 公共接口

```python
from environment.powder_env import PowderSpoonEnv, PowderSpoonEnvCfg

env = PowderSpoonEnv(PowderSpoonEnvCfg())
observation, info = env.reset()
observation, reward, terminated, truncated, info = env.step_macro(
    "incline", amplitude=20.0, speed_factor=0.15, evaluate=False
)
mass = env.get_powder_metrics().mass_on_spoon_kg
```

`step_macro` 会执行一个 Ruckig 基元动作（`incline`、`shake`、`roll` 或 `settle`）直到完成。默认 `evaluate=False`：仿真会推进并返回测量值，但不会因为目标质量、过冲或任务超时而终止 episode。内部仍有宏动作步数上限，用于保护失败的运动轨迹。

物理实现来自已验证的并行刚体粉末运行时。`727demo.usd` 和 `SimSpoon.usd` 必须同时存在，并且必须先创建 Isaac Lab 的 `SimulationApp` 再导入物理模块。

环境的公开 observation 保持最小化，只包含质量、前一时刻质量和上一个基元动作。粉末材料参数与粒子位姿保留在仿真器侧，仅通过测量接口访问。

目标质量任务包装器位于 `weighing.task_environment.PowderWeighingTaskEnv`，负责 reward、成功、过冲和超时语义，不会被本试探环境导入。
