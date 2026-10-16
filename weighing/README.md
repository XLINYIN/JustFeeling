# Weighing implementation

The weighing policy uses a fixed eight-dimensional input. The environment returns normalized observations directly; it does not use a latent/history adapter and it does not expose absolute mass to the policy.

```text
current_mass/M0,
target_mass/M0,
last_action_mass_change/M0,
(AoR_deg - 15)/35,
last_action[4]
```

M0 is measured after reset preparation and before the first policy action. Each episode samples its target uniformly from 0.30*M0 to 0.70*M0. Each powder has 30 endpoint records; inference uses the first 15 valid records. AoR is predicted once per powder and remains fixed across that powder's episodes.

The task reward is configured in configs/aor_observation.json and defaults to -abs(current_ratio-target_ratio) + success - overshoot. The flatness term has been removed. A target-relative error no greater than 5% is success; falling below 95% of the target is an overshoot failure and terminates the episode.

Use experiment_config.py to validate the single JSON configuration source. Run a single-machine visual session with:

```bash
bash ../run_visual_headful.sh
```

Run distributed training with:

```bash
bash ../train_max_gpu.sh
```

The launcher discovers every visible GPU and starts one worker per GPU. It no longer accepts catalog, checkpoint, seed, or reward overrides from the command line. The only trial selection comes from the JSON path passed through --config.
---

# 中文翻译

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

