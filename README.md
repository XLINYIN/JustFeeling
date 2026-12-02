# 0.3 mm Original · Hybrid SAC 称量智能体
本分支对应 2026-11-18 北京时间 05:33 的 12,954 步权重。动作固定 8 mm shake。速度因子 0.10 分支允许倾角 0–15°，0.15 分支允许 0–10°，末尾执行 5° roll。每次称量最多 10 个动作，单步掉粉超过初始质量的 20% 会产生额外惩罚。目标剩余质量为初始勺上质量的 10%–60%，成功要求绝对误差小于初始质量的 2%。

| 用途 | 文件 |
| --- | --- |
| 完整训练检查点，含回放和优化器 | `checkpoints/source_checkpoint_original_12954.pt` |
| 真机确定性称量策略 | `deploy_minimal/weighting/models/weighing_actor.pt` |
| 配套冻结感知权重 | `data/perception_best.pt` |

训练环境使用 Linux、Isaac Lab 和 RTX 5090。运行 `bash train_4x12.sh`，默认每卡 4 进程、每进程 12 环境。训练入口读取 `configs/hybrid_4x12.json`，空运行目录从零开始，已有运行使用常规检查点自动续训。本发布使用 Original 当时的课程配置，200 个任务的平均误差进阶门槛为 4% 初始质量。

真机部署时，把本分支的 `deploy_minimal/weighting` 与[感知分支](https://github.com/XLINYIN/JustFeeling/tree/0p3mm-original/perception)的 `deploy_minimal/prediction` 放在同一级。终端输入期望投放到接料秤的质量，单位 g。称量端使用完整五动作感知生成的 FeelingResult.json，速度与角度均使用确定性输出。

完整检查点 SHA-256 为 `717d3c660c430682dcfc7412f2ba7ca4252263f6c6d41837e8c7bb2573205611`，部署 Actor 为 `129586f94a8f5b9b10ae4cb004a58ed3eeaa44ae52ae6f04f263bd8ba8e9cc5c`。

## 真机称量结果

[NaCl、SiO₂、SiC、糖和 NaHCO₃ 的 20 mg 投放误差（共 25 次）](results/hardware_20mg_nacl_sio2_sic.md)
