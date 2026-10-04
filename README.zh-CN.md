# JustFeeling：Latent 称量版本

这是粉末称量项目的主版本。感知模型先从 endpoint 试探历史中生成一个冻结的 16 维确定性潜变量，称量智能体再把这个潜变量作为 observation 的一部分输入 SAC。

当前实验的唯一配置源是 `configs/latent_observation.json`。其中固定使用 1300 个仿真粒子；endpoint catalog 只提供每个粉末的物理参数和 AoR 分档。
每个粉末开始称量前，感知模型从最多 30 条记录中取前 15 条有效记录，一次性生成 16 维 `latent_z` 以及 AoR 估计；称量过程中不更新它。

## 目录

- `perception/`：endpoint 数据协议、无序历史 DeepSets 编码器和感知模型训练。
- `environment/`：只有勺子和粉末的 Isaac Lab 物理环境。
- `weighing/`：称量任务环境、latent 适配器、SAC 网络和中央 learner。
- `train_max_gpu.sh`：自动使用当前可见 GPU 的训练入口。

## 感知模型

模型只使用历史试探中的以下信息：动作类型、动作幅度、动作速度和质量保留比例。模型不读取粉末 ID、真实 AoR、绝对质量、位姿或仿真参数。

```text
无序 endpoint 历史
    → DeepSets v2（masked mean/max/attention pooling）
    → 16 维 latent_z
    → 连续 AoR 回归辅助监督
```

当前 checkpoint 的训练范围是 AoR 15–50°，按粉末 ID 划分训练集和测试集，不使用验证集。训练上下文随机使用 6–12 条；称量推理时固定使用前 15 条有效历史记录，模型接口支持 6–30 条。

## 称量 observation

主版本的 observation 由两部分组成：

```text
7 维称量状态 + 16 维 latent_z + 历史数量 / 15 = 24 维 observation
```

7 个任务通道依次为当前质量比例、目标质量比例、上一次动作导致的质量减少比例，以及上一次动作的四个归一化参数。
质量比例都相对于 reset 后第一次动作前测得的初始质量；绝对质量不进入 observation 或 reward。latent 通道保留模型原始数值，不做跨项目归一化。
称量动作仍然是 4 个连续值，环境按照固定协议执行：

```text
Roll → Incline → Shake → restore → settle → task evaluation
```

训练使用一个全局 ReplayBuffer 和 rank0 中央 learner。各 GPU 只负责 Isaac 环境采样，rank0 更新共享 SAC 网络并广播参数；当前配置默认每张 GPU 8 个环境。

目标为初始质量的 30%–70% 连续均匀采样，最终相对 Target 误差不超过 5% 即成功，过冲终止。

课程学习从 30–35° 开始。平均相对质量误差在最近 200 个已完成回合内达到 5% 以内后，第二阶段加入 25–30° 和 35–40°，第三阶段加入 20–25° 和 40–45°，第四阶段加入 15–20° 和 45–50°。已解锁分档在每个全局环境批次中均衡采样。

## 当前数据和 checkpoint

- 粉末参数：endpoint catalog 中的全部粉末，AoR 15–50°；仿真粒子数统一为 1300。
- 粉末参数清单：`endpoint_powder_manifest_15_50_500_each.jsonl`。
- endpoint 历史：`endpoint_probes_15_50_500x7_30_deduplicated.jsonl`。
- 感知 checkpoint：`perception_aor_latent_15_50_5views_v2_h100_20260930/aor_latent_best.pt`。

服务器默认数据根目录为 `/data/260010243`。训练脚本读取 `configs/latent_observation.json`，并将新称量 checkpoint 写入 `data/260010243/weighing_latent_observation_24d_1300`。

三聚体由三个体积等效的小球组成，每个三聚体的总质量与一个普通粒子相同；密度和数值质量缩放只用于物理计算。

## 启动训练

```bash
bash train_max_gpu.sh
```

默认配置为每张 GPU 8 个环境、`learning_starts=400`、50 秒单回合时限、每个新 transition 执行一次 SAC 更新。新的 24 维 observation checkpoint 与旧 latent checkpoint 不混用。

## 已完成训练结果与分析

完整的四 GPU 训练结果见 [`TRAINING_RESULT.md`](TRAINING_RESULT.md) 和
`data/260010243/weighing_latent_observation_24d_1300/`。训练使用每张 GPU 8 个环境（共 32 个），共记录
6,517 个 episode，最终停留在第 3 阶段（`15–50°`）。最终 replay buffer 包含 14,569 条 transition，
最终权重为 `checkpoints/sac_shared.pt`。

最近 200 个 episode 的成功率为 69.5%，目标相对绝对误差平均值为 4.12%，中位数为 3.41%。最近
2,000 个 episode 的误差平均值和中位数分别为 4.93% 和 3.59%，成功率为 67.15%。与 AoR Observation
版本相比，最近 200 个 episode 的成功率高 5.0 个百分点、平均误差低 1.20 个百分点；最近 2,000 个
episode 的成功率高 10.85 个百分点、平均误差低 2.48 个百分点。这支持保留 16 维 latent：它比单个
预测 AoR 携带了更多对称量策略有用的粉末信息。

## 备份版本

AoR observation 对照版本位于 GitHub 分支 `aor-observation-backup`，它使用同一感知 checkpoint，但只把感知模型预测出的归一化 AoR 输入称量智能体，不输入 16 维 latent。
