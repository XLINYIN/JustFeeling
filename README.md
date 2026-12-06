# 0.6 mm 大勺 · 连续动作 SAC 称量训练

使用冻结的六动作感知模型，23 维 observation 包括 16 维粉末潜变量和当前请求的动作序号除以 10。每步固定 shake 8 mm，策略连续输出速度因子（0.10–0.20）和倾角（0–15°）。目标是让勺上剩余质量达到初始装填量的 20%–70%。成功误差容差为初始质量的 3%，单步掉粉超过初始质量的 40% 触发软惩罚，每步代价 0.02，最多 10 步。

在 Linux 的 Isaac Sim / Isaac Lab 环境中，从本分支根目录运行：

```bash
CONFIG_PATH="$PWD/configs/stage2_best30600_4pct.json" bash train_6x16.sh
```

该配置使用每卡 6 个进程，每进程 16 个环境。空运行目录从课程 0 开始；已有训练目录按脚本恢复。按整批平均误差评估 4% 的进阶门槛，最后课程每个完整批次评估一次最优权重。训练所需粉末目录、试探记录和配套感知权重位于 `data/`。

## 已训练策略

`policy_inference/models/weighing_actor.pt` 是批次 45、71,957 梯度步的确定性推理权重。本批训练平均绝对误差为初始装填质量的 2.881%。本地验证示例：

```bash
python policy_inference/infer.py --input policy_inference/examples/reference.json
```

导出来源及文件哈希见 `policy_inference/models/source_checkpoint.json`。精确续训需要包含优化器、回放缓冲区及课程状态的完整训练检查点，由训练脚本在运行目录生成。本分支发布的批次 45 权重用于推理。

[JF-E 九种材料最终真机结果与 TCDPS（每种材料 10 次，仅汇总）](results/real_world_summary.md)
