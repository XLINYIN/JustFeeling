# Clean powder-weighing SAC environment

最后更新：2026-09-21

这是从当前 `TruePowderWeighting_D0p3mm` 整理出的独立仿真运行副本。它只保留运行
Isaac Lab 粉末称量环境、勺子动作控制、离散刚体粉末和 SAC 核心网络所需的文件，
不包含旧 AoR 搜索、旧探测数据、评估结果、训练 checkpoint 或服务器输出。

这份副本是当前称量环境的**干净基线**，不是新 endpoint-only 感知协议的完整实现。
新的 incline/shake 感知采集器和主动幅度策略尚未写入这里；称量 macro 中的 Roll 仍然
保留；方案约束记录在上级
目录的 [SAC README](../README.md) 中。

## 目录内容

### 仿真运行时

| 文件 | 用途 |
|---|---|
| `PowderWeighingDirectEnv.py` | Isaac Lab DirectRLEnv；并行刚体粉末、勺子、reset、奖励、终止和 macro action |
| `PowderAgentAction.py` | 将 SAC 的 `[0, 1]^4` 动作解码为物理动作参数 |
| `PowderMotionController.py` | 基于 Ruckig 的勺子运动 primitive |
| `PowderParticles.py` | PBD 粒子创建工具，供环境保留接口使用 |
| `RigidPowderParticles.py` | 当前主路径使用的独立刚体代表颗粒和 reset 逻辑 |
| `RigidPowderContactModel.py` | 粉末接触与离散动力学辅助模型 |
| `727demo.usd` | 环境使用的主 USD 场景 |
| `SimSpoon.usd` | `727demo.usd` 的勺子子层资产，必须与主 USD 保持同目录 |
| `RunPowderWeighingEnv.py` | 无 SAC 训练的 Isaac Lab smoke runner |

### SAC 核心

| 文件 | 用途 |
|---|---|
| `sac_agent.py` | SAC learner、checkpoint 和训练状态 |
| `sac_networks.py` | Actor、Twin-Q、观察缩放和 soft update |
| `replay_buffer.py` | Numpy 经验回放 |
| `sac_context_adapter.py` | 旧 8 维任务状态到 7 维任务状态加 8 维 context 的转换 |

## 当前环境接口

### 原始并行环境 observation

当前并行环境的原始 observation 为 8 维：

```text
[
    current_mass_kg,
    target_mass_kg,
    normalized_mass_change,
    angle_of_repose_div_60,
    last_shake_amplitude,
    last_shake_speed,
    last_shake_incline,
    last_roll_amplitude,
]
```

`sac_context_adapter.py` 会删除 AoR 通道，保留 7 维任务状态，并追加 8 维 episode-fixed
context，形成 15 维 context-conditioned SAC observation。这个接口属于当前旧 v3
context 路径；新协议不会把 AoR 作为感知模型或部署模型输入。

### SAC action

Actor 输出 `[0, 1]^4`：

```text
[shake_amplitude, shake_speed, shake_incline, roll_amplitude]
```

环境端的默认映射为：

| 维度 | 物理参数 | 当前范围 |
|---|---|---:|
| `shake_amplitude` | Shake 距离 | 2--15 mm |
| `shake_speed` | 速度因子 | 0.10--0.25 |
| `shake_incline` | Shake 时下倾角 | 0--30° |
| `roll_amplitude` | Roll 角度 | 0--15° |

### 一个称量 macro action

每个 SAC action 不是一个单独物理时间步，而是完整的动作模板：

```text
Roll
→ 固定短暂稳定
→ Incline 到当前 action 的角度
→ Shake
→ Incline 回到默认勺头上翘姿态
→ 稳定并计算 reward / success / overshoot
```

协议约定中，Roll 只负责把勺面上的粉床摊平，避免局部堆积；粉末释放由 Shake
阶段承担。中间的 Roll、Incline 和 Shake 阶段都不单独产生 reward 或终止信号，
最终质量在复位后统一用于称量结果。当前实现仍使用 PhysX 的正常颗粒接触动力学，
因此 Roll 或 Incline 在极端粉末状态下可能出现少量物理损失；这部分损失在当前方案中
允许并接受，不额外施加零损失约束。

动作模板的阶段顺序固定，SAC 学习的是连续动作参数和后续 macro action 的选择。一个
episode 可以执行多个 macro action，直到成功、粉末不足、超时或达到 episode 上限。 

reset 后还会执行一次不计入 replay 的初始准备，使粉末和勺子进入统一起点。环境内部
的粒子状态、粉末参数和状态模板只用于仿真推进与公平 reset，不进入部署 observation。

## 奖励和终止

当前奖励主要由以下部分组成：

- 目标质量误差；
- 粉床高度离散度的训练期惩罚；
- 达到目标容差的成功奖励；
- 粉末低于目标下限时的 overshoot 惩罚。

终止条件包括成功、粉末不足和 episode timeout。具体权重和容差由
`PowderWeighingEnvCfg` 或 runner 参数设置。

## 仿真动力学边界

- 主路径是离散刚体代表颗粒，不依赖感知模型读取粒子位置；
- 每个并行环境拥有独立的颗粒云、勺子控制器、材料参数和 reset 状态；
- 颗粒密度、摩擦、阻尼、内聚、形状、数量等是 simulator-side 参数；
- 这些参数可以用于定义仿真候选域，但不能写入新的 endpoint-only 感知记录；
- `727demo.usd` 和 `SimSpoon.usd` 是运行时资产，复制或同步时不能只复制其中一个。

### 默认参数提醒

这份副本沿用源环境的默认基线：`particle_count=1000`、`particle_radius=0.5 mm`、
`density=2000 kg/m³`。目录名中的 `D0p3mm` 不会自动把运行时改成 0.3 mm、3500
粒子；若要运行 0.3 mm 实验，必须在 runner 或新的实验配置中显式覆盖粒径、粒子数、
装料范围和目标质量，并把这些设置写入实验 manifest。

## 运行 smoke test

在 Isaac Lab 环境中，从本目录运行：

```bash
cd New_True_Powder_Weighting/clean_env
OMNI_KIT_ACCEPT_EULA=YES \
  /opt/miniconda3/envs/isaaclab3/bin/python \
  RunPowderWeighingEnv.py \
  --headless \
  --num-envs 1 \
  --agent-steps 1
```

Windows 本地路径下，将 Python 路径替换为已安装 Isaac Lab 的解释器。该 runner 只验证
环境能初始化、执行一个完整 macro action 并完成 reset，不代表新感知协议已经验证。

## 新感知协议接入位置

新的感知阶段应当作为称量 episode 前的独立协议，不应把连续质量或勺子位姿重新塞回
当前环境 observation。每一次感知试探应当：

```text
重新装填并摇平
→ 测量 m_before
→ 感知策略选择 incline / shake 及幅度（Incline 速度固定 0.15）
→ 执行动作
→ 复位前测量 m_after
→ 复位并清空
```

最终 endpoint 记录只包含动作参数、`m_before`、`m_after`、保留比例和有效性标志。
感知 latent 在独立装填的试探记录上生成；称量阶段再把 latent 作为 episode-fixed
context 提供给 SAC。

## 与旧代码的边界

本目录没有复制以下内容：

- `AoRSearch_dynamic` 和 AoR 数据生成工具；
- 旧 `SpoonProbeStudy` 连续质量/位姿探测数据；
- 训练和评估脚本的旧路径假设；
- checkpoint、catalog、readiness report 和服务器结果；
- `__pycache__`、日志和临时文件。

如果修改了环境 action、原始 observation 或 USD 资产，应同步更新本 README，并重新
运行 smoke test、环境契约测试和 SAC 维度检查，避免把旧 checkpoint 当作新环境结果。
