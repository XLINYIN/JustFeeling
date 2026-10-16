# 称量实现

称量策略使用固定的八维输入。环境直接返回归一化 observation，不使用 latent/history 适配器，也不向策略输入绝对质量。

```text
current_mass/M0,
target_mass/M0,
last_action_mass_change/M0,
(AoR_deg - 15)/35,
last_action[4]
```

`M0` 在 reset 准备动作完成、第一次策略动作之前测量。目标每个 episode 从 `0.30*M0` 到 `0.70*M0` 连续采样。每个粉末有 30 条 endpoint 记录，推理使用前 15 条有效记录；AoR 每个粉末只预测一次，并在该粉末的所有 episode 中保持不变。

任务 reward 在 `configs/aor_observation.json` 中配置，默认形式为 `-abs(current_ratio-target_ratio) + success - overshoot`。平整度项已移除；目标相对误差不超过 5% 视为成功，低于目标下限 95% 的过冲为失败并终止 episode。

使用 `experiment_config.py` 校验唯一 JSON 配置源。单机可视化运行：

```bash
bash ../run_visual_headful.sh
```

分布式训练运行：

```bash
bash ../train_max_gpu.sh
```

脚本会发现所有可见 GPU 并为每张卡启动一个 worker，不再接受 catalog、checkpoint、seed 或 reward 的命令行覆盖。唯一的试验选择来自 `--config` 指定的 JSON 路径。
