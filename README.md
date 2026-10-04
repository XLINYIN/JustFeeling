# JustFeeling

中文说明：[README.zh-CN.md](README.zh-CN.md)。AoR observation 对照版本位于 GitHub 分支 `aor-observation-backup`。

粉末称量项目的三个独立资产：感知智能体、勺子和粉末环境、称量智能体。

```text
JustFeeling/
├── perception/   endpoint 试探、无序历史编码器、行为 latent、训练结果
├── environment/  只有勺子和粉末的 Isaac Lab 物理环境
└── weighing/     称量任务边界、latent 观测适配器和 SAC
```

## 1. 感知智能体

入口：[perception/README.md](perception/README.md)

当前重新训练方案使用一个 16 维确定性 latent：

```text
无序 endpoint 历史（训练时每个粉末采样 5 个子集，每个子集随机采样 6–12 条）
  → DeepSets masked pooling
  → latent_z
  → 连续 AoR 回归辅助监督
```

模型输入只有动作类型、动作幅度、动作速度和质量比例。`powder_id`、AoR、绝对
质量、位姿、`probe_index` 和仿真参数不会进入模型。

当前感知数据使用 15–50° 的连续 AoR 范围。五个子集共享同一个粉末的 AoR
标签，并对十个子集对施加 latent 一致性损失；同一子集内部无放回采样，子集
之间允许重叠。

称量推理固定取该粉末前 15 条有效 endpoint 记录；这不会改变感知模型的训练协议。

旧的 posterior/响应预测权重已经清除。新的感知训练入口为
`perception/train_aor_latent.py`，四 GPU 启动脚本为
`train_aor_latent_4gpu.sh`。训练和测试按照粉末 ID 划分为 80/20，不使用验证集。

## 2. 环境

入口：[environment/README.md](environment/README.md)

```python
from environment.powder_env import PowderSpoonEnv, PowderSpoonEnvCfg
```

该包公开纯勺子和粉末环境：

- `evaluate=False` 是默认协议；
- 不执行 target-mass reward、success 或称量终止；
- `step_macro()` 支持 Incline、Shake、Roll、Settle；
- 每次 probe 可在复位前读取 `m_after`；
- USD 资产位于 `environment/assets/`，两个文件必须同时存在。

感知试探动作协议：

- Incline：0–30°，速度因子固定 0.15；
- Shake：2–15 mm，速度因子 0.10–0.25；
- 每次试探独立装填，模型只使用质量比例。

## 3. 称量智能体

入口：[weighing/README.md](weighing/README.md)

```python
from weighing.task_environment import PowderWeighingTaskEnv, PowderWeighingTaskEnvCfg
```

称量智能体的新 observation 将使用：

```text
7 维称量状态
+ 16 维确定性 latent_z
+ 历史数量比例
```

7 维称量状态包含当前质量比例、目标质量比例、上一次动作导致的质量减少比例和上一个动作的四个归一化参数，
不包含 AoR 和粒子内部状态。潜变量在每个粉末开始称量前由前 15 条有效 endpoint 记录计算一次，
随后在整个 episode 内保持不变。最终 observation 为 24 维；latent 本身不做跨项目归一化，历史数量使用 `15` 归一化。
旧的 `latent_mu/latent_logvar` checkpoint 不再兼容。

SAC 动作仍为四维连续动作，环境执行固定流程：

```text
Roll → Incline → Shake → restore → settle → task evaluation
```

称量任务和 SAC learner 已分离，多个 GPU 版本由多个采样 rank 提供经验，
rank0 中央 learner 使用一个全局 ReplayBuffer 更新共享网络，再广播参数。

所有实验配置唯一来自 `configs/latent_observation.json`：粉末粒子数固定为 1300，目标为初始质量的
30%–70% 连续均匀采样，成功条件为相对 Target 误差不超过 5%，过冲终止。训练从 30–35° 开始，随后按 5° 档向两侧扩展到 15–50°。

三聚体由三个体积等效的小球构成，每个三聚体的总质量与一个普通粒子相同；密度和数值质量缩放只用于物理计算。

## 配置与启动

可视化评估和训练都从同一个 JSON 配置读取，不再通过旧的命令行实验参数覆盖配置：

```bash
# 服务器目录
cd /data/260010243/JustFeeling_ba6a524

# 有头 Isaac Lab 可视化评估
./run_visual_headful.sh

# 自动使用当前可见的全部 GPU 训练
./train_max_gpu.sh
```

单粉末评估时修改 `configs/latent_observation.json` 中的
`run.powder_selection.index` 和 `run.episodes_per_powder`。训练恢复依赖 JSON 中的
`training.checkpoint`，rank0 会恢复共享 replay buffer 和 SAC 优化器状态。

## Completed training result and analysis

The completed four-GPU run is archived in
[`TRAINING_RESULT.md`](TRAINING_RESULT.md) and
`data/260010243/weighing_latent_observation_24d_1300/`. It used 8 environments
per GPU (32 total), recorded 6,517 episodes, and ended at curriculum stage 3
(`15--50°`). The final replay size was 14,569 transitions and the final
checkpoint is `checkpoints/sac_shared.pt`.

Over the last 200 episodes, success was 69.5%, mean target-relative absolute
error was 4.12%, and the median was 3.41%. Over the last 2,000 episodes, the
mean and median errors were 4.93% and 3.59%, with 67.15% success. The run
therefore performed better than the AoR-observation counterpart: the last-200
success rate was 5.0 percentage points higher and the mean error was 1.20
points lower; over the last 2,000 episodes the corresponding differences were
10.85 points and 2.48 points. This supports retaining the 16-dimensional
latent, which preserves more powder information than a single predicted AoR.

## 快速检查

感知和环境需要 Isaac Lab 或服务器上的对应运行时。称量 learner 可以先执行无仿真
smoke test：

```bash
python weighing/train_ratio_sac.py --smoke --device cpu \
  --output /tmp/ratio_sac_perception_smoke.pt
```

真实称量运行需要 endpoint 数据；推荐使用单一配置入口：

```bash
bash run_visual_headful.sh
```

## 当前边界

新的 AoR-supervised 感知模型尚未完成正式长时间训练。主动感知动作标签不属于当前
方案，固定随机试探流程用于生成 endpoint 历史。
