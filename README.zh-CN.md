# JustFeeling：Latent 称量版本

这是粉末称量项目的主版本。感知模型先从 endpoint 试探历史中生成一个冻结的 16 维确定性潜变量，称量智能体再把这个潜变量作为 observation 的一部分输入 SAC。

## 目录

- `perception/`：endpoint 数据协议、无序历史 DeepSets 编码器和感知模型训练。
- `environment/`：只有勺子和粉末的 Isaac Lab 物理环境。
- `weighing/`：称量任务环境、latent 适配器、SAC 网络和中央 learner。
- `train_4gpu_latent.sh`：4 GPU 长时间训练入口。
- `train_8gpu_latent.sh`：8 GPU 训练入口。

## 感知模型

模型只使用历史试探中的以下信息：动作类型、动作幅度、动作速度和质量保留比例。模型不读取粉末 ID、真实 AoR、绝对质量、位姿或仿真参数。

```text
无序 endpoint 历史
    → DeepSets v2（masked mean/max/attention pooling）
    → 16 维 latent_z
    → 连续 AoR 回归辅助监督
```

当前 checkpoint 的训练范围是 AoR 15–50°，按粉末 ID 划分训练集和测试集，不使用验证集。每个粉末的历史上下文随机采样 6–12 条。

## 称量 observation

主版本的 observation 由两部分组成：

```text
7 维称量状态 + 16 维 latent_z + 历史数量 / 12
```

称量动作仍然是 4 个连续值，环境按照固定协议执行：

```text
Roll → Incline → Shake → restore → settle → task evaluation
```

4 GPU 训练使用一个全局 ReplayBuffer 和 rank0 中央 learner。各 GPU 只负责 Isaac 环境采样，rank0 更新共享 SAC 网络并广播参数。

课程学习从 30–35° 开始。平均相对质量误差在最近 200 个已完成回合内达到 5% 以内后，第二阶段加入 25–30° 和 35–40°，第三阶段加入 20–25° 和 40–45°，第四阶段加入 15–20° 和 45–50°。已解锁分档在每个全局环境批次中均衡采样。

## 当前数据和 checkpoint

- 粉末参数：3500 组，AoR 15–50°，每个 5° 分档约 500 组。
- 粉末参数清单：`endpoint_powder_manifest_15_50_500_each.jsonl`。
- endpoint 历史：`endpoint_probes_15_50_500x7_30_deduplicated.jsonl`。
- 感知 checkpoint：`perception_aor_latent_15_50_5views_v2_h100_20260930/aor_latent_best.pt`。

服务器默认数据根目录为 `/data/260010243`。训练脚本会自动使用新的 3500 组数据和最新 checkpoint，并将新称量 checkpoint 写入独立的 `weighing_central_latent_4gpu_all3500_15_50_50s` 目录。

## 启动训练

```bash
bash /data/260010243/JustFeeling_ba6a524/train_4gpu_latent.sh
```

默认配置为每张 GPU 4 个环境、`learning_starts=400`、50 秒单回合时限、每个新 transition 执行一次 SAC 更新。训练尚未包含旧的 2000 组 replay；新的输出目录会从空白经验池开始。

## 备份版本

AoR observation 对照版本位于 GitHub 分支 `aor-observation-backup`，它使用同一感知 checkpoint，但只把感知模型预测出的归一化 AoR 输入称量智能体，不输入 16 维 latent。
