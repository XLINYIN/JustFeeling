# 感知智能体

## 实机推理入口

使用 [deployment/perception/predict_endpoint.py](../deployment/perception/predict_endpoint.py) 接收不定长 endpoint 集合，
输出 16 维 `latent_z` 和连续 `aor_deg`。使用方法、输入单位、权重路径及
完整 Python API 见 [实机推理说明](../deployment/perception/README.md)。当前提供的是
15–50° V2 权重，训练历史长度为 6–12 条。部署权重位于
`deployment/aor_latent_v2_best.pt`。

本包负责 endpoint 试探和确定性感知模型。感知模型在称量智能体训练前冻结。

## 当前模型接口

`aor_latent.py` 实现当前模型。每条 endpoint 记录包含五个值：

```text
[incline_one_hot, shake_one_hot, normalized_amplitude,
 normalized_speed, mass_after / mass_before]
```

编码器是带 mask 的 DeepSets，输出一个确定性的 16 维 `latent_z`。模型不接收粉末 ID、AoR、绝对质量、位姿、probe index 或仿真参数。连续 AoR 回归头的预测结果在每个粉末开始称量前冻结一次，并作为 latent 称量适配器的输入。

每个粉末训练时采样五个无序上下文视图，分别包含 5、5、6、6、9 条有效 endpoint 记录；所有视图共享 AoR 标签，十个视图对都使用 latent 一致性损失。数据按完整粉末 ID 划分为 80% 训练集和 20% 测试集，不设置验证集。

训练入口：

```bash
python perception/train_aor_latent.py \
  --input data/260010243/endpoint_probes.jsonl \
  --output-dir data/260010243/perception_aor_latent \
  --latent-dim 16 --epochs 500
```

四 GPU 训练使用 `train_aor_latent_4gpu.sh`。生成的 `aor_latent_latest.pt` 是新称量接口使用的 checkpoint，必须在称量智能体训练前冻结。

## Endpoint 数据采集

`run_endpoint_probes.py` 调用 `environment.PowderSpoonEnv`。默认协议为 `evaluate=False`，每次试探独立装填：

```text
reset/refill → measure m_before → Incline 或 Shake
→ reset 前测量 m_after → 清理并开始下一次试探
```

Incline 使用 0–30 度和速度因子 0.15；Shake 使用 2–15 mm 和速度因子 0.10–0.25。JSON 中保留 `probe_index` 便于追溯，但该字段不会传入模型。

## 训练记录

原始 endpoint JSONL 文件作为数据保留。旧 posterior checkpoint 和响应预测结果不属于当前模型，已移除。新训练器只写入确定性 AoR checkpoint 和 `metrics.jsonl`。
