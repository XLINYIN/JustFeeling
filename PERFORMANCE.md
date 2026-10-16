# Performance and checkpoints

The figures below summarize the four rank logs from the selected 0.6 mm
Latent16 narrow-action training run. Raw episode and metric logs are not
published with this branch. `relative_error` is the absolute target-relative
mass error at episode termination; success means `relative_error <= 0.05`
before overshoot or timeout.

## Training summary

| Measure | Value |
| --- | ---: |
| Recorded episodes | 6,517 |
| Gradient updates in episode logs | 0–14,203 |
| Overall mean relative error | 13.29% |
| Overall success rate | 44.15% |
| Overall overshoot rate | 54.92% |
| Overall timeout rate | 2.84% |
| Last 200 episode mean relative error | 4.12% |
| Last 200 success / overshoot / timeout | 69.5% / 28.0% / 3.5% |
| Final curriculum-window mean error | 4.18% |

The last-200 window is ordered by gradient update count and is the same
fine-grained unit used by the project plots. The final curriculum-window value
is the mean of the last `relative_error_window_mean` record from each rank.

## Published policy checkpoint

The checkpoint is the complete format-v2 SAC state, including actor, critics,
optimizers, replay state, and RNG state.

| File | Training state | Size | SHA256 |
| --- | --- | ---: | --- |
| `checkpoints/sac_shared.pt` | 14,537 environment steps; 14,149 gradient updates | 8,540,987 B | `5ACA2CDEEA1A3072DA52489F3FED374559C341DF4AA43B7D621B8F4802FFBD69` |

The 200-episode window ending at this checkpoint is 4.21% mean relative
error, with 68.5% success, 29.0% overshoot, and 3.5% timeout.

Source run: `weighing_latent_observation_24d_1300`. The 16-D perception
checkpoint and endpoint catalog used to construct the latent remain external
to this branch.

---

# 中文翻译

下面的数据汇总了选定的 0.6 mm Latent16 窄动作训练运行中的四个 rank 日志。原始 episode 和指标日志不随本分支发布。`relative_error` 是 episode 终止时相对于目标质量的绝对误差；在发生过冲或超时之前，`relative_error <= 0.05` 视为成功。

## 训练摘要

| 指标 | 数值 |
| --- | ---: |
| 已记录 episode | 6,517 |
| episode 日志中的梯度更新次数 | 0–14,203 |
| 全部 episode 相对误差均值 | 13.29% |
| 全部 episode 成功率 | 44.15% |
| 全部 episode 过冲率 | 54.92% |
| 全部 episode 超时率 | 2.84% |
| 最后 200 个 episode 相对误差均值 | 4.12% |
| 最后 200 个成功率 / 过冲率 / 超时率 | 69.5% / 28.0% / 3.5% |
| 最终课程窗口误差均值 | 4.18% |

最后 200 个 episode 的窗口按梯度更新次数排序，与项目图表使用的细粒度统计单位一致。最终课程窗口值是每个 rank 最后一个 `relative_error_window_mean` 记录的均值。

## 已发布的策略 checkpoint

该 checkpoint 是完整的 format-v2 SAC 状态，包含 actor、critic、优化器、replay 状态和 RNG 状态。

| 文件 | 训练状态 | 大小 | SHA256 |
| --- | --- | ---: | --- |
| `checkpoints/sac_shared.pt` | 14,537 个环境步；14,149 次梯度更新 | 8,540,987 B | `5ACA2CDEEA1A3072DA52489F3FED374559C341DF4AA43B7D621B8F4802FFBD69` |

截至该 checkpoint 的最后 200 个 episode 窗口，相对误差均值为 4.21%，成功率为 68.5%，过冲率为 29.0%，超时率为 3.5%。

源运行：`weighing_latent_observation_24d_1300`。用于构造 latent 的 16 维感知 checkpoint 和 endpoint catalog 仍属于本分支之外的外部输入。
