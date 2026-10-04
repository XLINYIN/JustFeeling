# 粉末历史学习实验

这是用于检查 endpoint 试探历史是否包含粉末特定信息的隔离实验，不会修改当前感知或称量代码。

## 数据和划分

`data/endpoint_probes.jsonl` 是从 10243 服务器复制的 2,000 个粉末、20,000 条试探数据。每个粉末独立补料十次。模型只使用动作协议和 endpoint 保留比例，不使用绝对质量、AoR、`powder_id` 或 `probe_index`。

数据按完整 `powder_id` 分组划分：1,280 个粉末训练、320 个粉末模型选择、400 个粉末最终测试。原始测试划分使用种子 `20260923`，训练部分的第二次划分使用种子 `20260925`，不同划分之间没有共享粉末。

## 模型

- `action_only`：只根据当前动作预测响应，是衡量历史增益的基线。
- `deterministic_set`：DeepSets mask pooling 直接预测响应。
- `residual_set`：DeepSets 编码历史并预测相对 action-only 的修正。
- `ridge_latent`：action-only 响应加上学习到的 8 维残差基，通过正则最小二乘从历史残差估计 latent。

所有集合编码器都满足置换不变性。评估使用 K = 0、1、3、5、9 条上下文；`foreign_k9` 控制组使用另一个粉末的历史，但保持目标动作不变。

## H100 结果

服务器上的 `h100_v1/` 使用两个随机种子、每个模型 5,000 个优化步和 512 的 batch。两个种子的最终测试均值如下：

| 模型 | action-only / K0 比例 MAE | K=9 比例 MAE | K=9 质量 MAE | foreign K=9 比例 MAE |
|---|---:|---:|---:|---:|
| action_only | 0.03601 | 0.03601 | 60.0 mg | 0.03601 |
| deterministic_set | — | 0.03612 | 60.1 mg | 0.04183 |
| residual_set | 0.03741 | 0.02799 | 46.8 mg | 0.04479 |
| **ridge_latent** | 0.03601 | **0.02451** | **41.2 mg** | 0.04738 |

`ridge_latent` 从 K=0 增加到 K=9 后，比例 MAE 相对 action-only 基线下降约 31.9%。替换为其他粉末的历史后误差升至 0.04738，说明 latent 使用了粉末特定的响应信息。收益主要来自 Incline；Shake 对 action-only 基线已经较容易，因此历史增益较小。

## 复现

```bash
/opt/miniconda3/envs/isaaclab3/bin/python experiment.py \
  --input ../data/260010243/endpoint_probes.jsonl \
  --output h100_v1 \
  --steps 5000 --eval-every 500 --batch-size 512 \
  --models action_only deterministic_set residual_set ridge_latent \
  --seeds 41 43 --final-test
```

增加 `--steps 10000` 可将各模型 checkpoint 继续训练到 10,000 步。恢复签名会阻止混用不同数据、划分或模型配置。

## 交叉动作控制和长训练

`h100_grouped/` 增加了 `grouped_residual_set`，先分别汇聚 Incline 与 Shake，再形成共享响应编码；普通 K=9 结果与 `residual_set` 接近。交叉动作控制表明当前数据主要支持通过同动作历史获得粉末特定响应编码，尚不能证明得到完全与动作无关的流动性编码。

`h100_ridge_long/` 的 20,000 步双种子训练中，匹配上下文从 0、1、3、5 到 9 条时比例 MAE 为 0.03529、0.03242、0.02845、0.02488 和 0.02210；K=9 的质量 MAE 为 37.0 mg，匹配历史增益约为 37.4%。
