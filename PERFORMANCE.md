# Performance and checkpoints

The figures below summarize the four rank logs from the selected 0.6 mm AoR8
training run. The raw episode and metric logs are not published with this
branch. `relative_error` is the absolute target-relative mass error at episode
termination; success means `relative_error <= 0.05` before overshoot or timeout.

## Training summary

| Measure | Value |
| --- | ---: |
| Recorded episodes | 6,768 |
| Gradient updates in episode logs | 0–14,717 |
| Overall mean relative error | 12.69% |
| Overall success rate | 45.36% |
| Overall overshoot rate | 54.00% |
| Overall timeout rate | 1.94% |
| Last 200 episode mean relative error | 5.31% |
| Last 200 success / overshoot / timeout | 64.5% / 35.5% / 0.0% |
| Final curriculum-window mean error | 5.38% |

The last-200 window is ordered by gradient update count and is the same
fine-grained unit used by the project plots. The final curriculum-window value
is the mean of the last `relative_error_window_mean` record from each rank.

## Published policy checkpoint

The checkpoint is the complete format-v2 SAC state, including actor, critics,
optimizers, replay state, and RNG state. The duplicate AoR deployment weight in
the local deployment tree has the same SHA256 and is represented by this one
canonical file.

| File | Training state | Size | SHA256 |
| --- | --- | ---: | --- |
| `checkpoints/sac_shared.pt` | 15,109 environment steps; 14,717 gradient updates | 5,552,315 B | `36B64936E31D2EA8BB65153721C22FA092BD494BBE16DE0F5127E05CF1E43629` |

The 200-episode window ending at this checkpoint is 5.31% mean relative
error, with 64.5% success, 35.5% overshoot, and 0.0% timeout.

Source run: `weighing_aor_observation_8d_1300`. The perception checkpoint and
endpoint catalog used by that run remain external to this branch.

---

# 中文翻译

下面的数据汇总了选定的 0.6 mm AoR8 训练运行中的四个 rank 日志。原始 episode 和指标日志不随本分支发布。`relative_error` 是 episode 终止时相对于目标质量的绝对误差；在发生过冲或超时之前，`relative_error <= 0.05` 视为成功。

## 训练摘要

| 指标 | 数值 |
| --- | ---: |
| 已记录 episode | 6,768 |
| episode 日志中的梯度更新次数 | 0–14,717 |
| 全部 episode 相对误差均值 | 12.69% |
| 全部 episode 成功率 | 45.36% |
| 全部 episode 过冲率 | 54.00% |
| 全部 episode 超时率 | 1.94% |
| 最后 200 个 episode 相对误差均值 | 5.31% |
| 最后 200 个成功率 / 过冲率 / 超时率 | 64.5% / 35.5% / 0.0% |
| 最终课程窗口误差均值 | 5.38% |

最后 200 个 episode 的窗口按梯度更新次数排序，与项目图表使用的细粒度统计单位一致。最终课程窗口值是每个 rank 最后一个 `relative_error_window_mean` 记录的均值。

## 已发布的策略 checkpoint

该 checkpoint 是完整的 format-v2 SAC 状态，包含 actor、critic、优化器、replay 状态和 RNG 状态。本地 deployment 目录中的重复 AoR 权重具有相同的 SHA256，因此仓库只保留下面这个规范文件。

| 文件 | 训练状态 | 大小 | SHA256 |
| --- | --- | ---: | --- |
| `checkpoints/sac_shared.pt` | 15,109 个环境步；14,717 次梯度更新 | 5,552,315 B | `36B64936E31D2EA8BB65153721C22FA092BD494BBE16DE0F5127E05CF1E43629` |

截至该 checkpoint 的最后 200 个 episode 窗口，相对误差均值为 5.31%，成功率为 64.5%，过冲率为 35.5%，超时率为 0.0%。

源运行：`weighing_aor_observation_8d_1300`。该运行使用的感知 checkpoint 和 endpoint catalog 仍属于本分支之外的外部输入。
