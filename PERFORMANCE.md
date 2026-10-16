# Performance and checkpoints

The figures below summarize the four rank logs from the selected 0.6 mm
LatentTrueAction wide-shake training run. Raw episode and metric logs are not
published with this branch. `relative_error` is the absolute target-relative
mass error at episode termination; success means `relative_error <= 0.05`
before overshoot or timeout.

## Training summary

| Measure | Value |
| --- | ---: |
| Recorded episodes | 10,932 |
| Gradient updates in episode logs | 0–14,695 |
| Overall mean relative error | 22.94% |
| Overall success rate | 39.75% |
| Overall overshoot rate | 60.23% |
| Overall timeout rate | 0.055% |
| Last 200 episode mean relative error | 4.47% |
| Last 200 success / overshoot / timeout | 73.5% / 26.5% / 0.0% |
| Final curriculum-window mean error | 4.45% |

The last-200 window is ordered by gradient update count and is the same
fine-grained unit used by the project plots. The final curriculum-window value
is the mean of the last `relative_error_window_mean` record from each rank.

## Published policy checkpoints

Every checkpoint present in the selected run is included. Each is the complete
format-v2 SAC state, including actor, critics, optimizers, replay state, and RNG
state. The stage files are snapshots taken immediately before the named
curriculum transition.

| File | Training state | 200-episode window at checkpoint | Size | SHA256 |
| --- | --- | --- | ---: | --- |
| `checkpoints/curriculum_stage_01_before_stage_02.pt` | 9,892 environment steps; 9,497 gradient updates | 5.70% error; 67.0% success; 33.0% overshoot; 0.0% timeout | 7,071,339 B | `453478B53ABB1203DD8E2A96F573932C4E23A84D0F211CDB78EAFB16412C18E1` |
| `checkpoints/curriculum_stage_02_before_stage_03.pt` | 10,486 environment steps; 10,091 gradient updates | 4.59% error; 71.5% success; 28.5% overshoot; 1.0% timeout | 7,252,651 B | `EE2ADF7C917C6ABB7F58C020A888DE61BF30DD6A9B0DDE8AD3961BEF9B8E9301` |
| `checkpoints/curriculum_stage_03_before_stage_04.pt` | 10,876 environment steps; 10,481 gradient updates | 4.48% error; 73.0% success; 27.0% overshoot; 0.0% timeout | 7,371,499 B | `841E4F7808AFBA8D8CF6BE98A9B3959921BE81FD0FDB10F003896A5820DE0BF8` |
| `checkpoints/sac_shared_snapshot_20261007_220123.pt` | 14,111 environment steps; 13,716 gradient updates | 4.20% error; 75.0% success; 25.0% overshoot; 0.0% timeout | 8,354,427 B | `F5C459C36A3398FFE47E479EE565FB384662F411C5CE47E2123367DBC3206C89` |
| `checkpoints/sac_shared.pt` | 15,090 environment steps; 14,695 gradient updates | 4.47% error; 73.5% success; 26.5% overshoot; 0.0% timeout | 8,651,515 B | `AADD6F34FDAFC9263B7872A82101C9020E804ABFB99F0CD3474BDE4D137C244F` |

Source run: `weighing_latent_true_action_24d_1300_incline30_aor2_25`. The
perception checkpoint and endpoint catalog used to construct the latent remain
external to this branch.

---

# 中文翻译

下面的数据汇总了选定的 0.6 mm LatentTrueAction 宽 Shake 训练运行中的四个 rank 日志。原始 episode 和指标日志不随本分支发布。`relative_error` 是 episode 终止时相对于目标质量的绝对误差；在发生过冲或超时之前，`relative_error <= 0.05` 视为成功。

## 训练摘要

| 指标 | 数值 |
| --- | ---: |
| 已记录 episode | 10,932 |
| episode 日志中的梯度更新次数 | 0–14,695 |
| 全部 episode 相对误差均值 | 22.94% |
| 全部 episode 成功率 | 39.75% |
| 全部 episode 过冲率 | 60.23% |
| 全部 episode 超时率 | 0.055% |
| 最后 200 个 episode 相对误差均值 | 4.47% |
| 最后 200 个成功率 / 过冲率 / 超时率 | 73.5% / 26.5% / 0.0% |
| 最终课程窗口误差均值 | 4.45% |

最后 200 个 episode 的窗口按梯度更新次数排序，与项目图表使用的细粒度统计单位一致。最终课程窗口值是每个 rank 最后一个 `relative_error_window_mean` 记录的均值。

## 已发布的策略 checkpoint

选定运行中的所有 checkpoint 都已包含在仓库中。每个 checkpoint 都是完整的 format-v2 SAC 状态，包含 actor、critic、优化器、replay 状态和 RNG 状态。阶段文件是在所命名课程转换发生前立即保存的快照。

| 文件 | 训练状态 | checkpoint 窗口（200 episode） | 大小 | SHA256 |
| --- | --- | --- | ---: | --- |
| `checkpoints/curriculum_stage_01_before_stage_02.pt` | 9,892 个环境步；9,497 次梯度更新 | 误差 5.70%；成功 67.0%；过冲 33.0%；超时 0.0% | 7,071,339 B | `453478B53ABB1203DD8E2A96F573932C4E23A84D0F211CDB78EAFB16412C18E1` |
| `checkpoints/curriculum_stage_02_before_stage_03.pt` | 10,486 个环境步；10,091 次梯度更新 | 误差 4.59%；成功 71.5%；过冲 28.5%；超时 1.0% | 7,252,651 B | `EE2ADF7C917C6ABB7F58C020A888DE61BF30DD6A9B0DDE8AD3961BEF9B8E9301` |
| `checkpoints/curriculum_stage_03_before_stage_04.pt` | 10,876 个环境步；10,481 次梯度更新 | 误差 4.48%；成功 73.0%；过冲 27.0%；超时 0.0% | 7,371,499 B | `841E4F7808AFBA8D8CF6BE98A9B3959921BE81FD0FDB10F003896A5820DE0BF8` |
| `checkpoints/sac_shared_snapshot_20261007_220123.pt` | 14,111 个环境步；13,716 次梯度更新 | 误差 4.20%；成功 75.0%；过冲 25.0%；超时 0.0% | 8,354,427 B | `F5C459C36A3398FFE47E479EE565FB384662F411C5CE47E2123367DBC3206C89` |
| `checkpoints/sac_shared.pt` | 15,090 个环境步；14,695 次梯度更新 | 误差 4.47%；成功 73.5%；过冲 26.5%；超时 0.0% | 8,651,515 B | `AADD6F34FDAFC9263B7872A82101C9020E804ABFB99F0CD3474BDE4D137C244F` |

源运行：`weighing_latent_true_action_24d_1300_incline30_aor2_25`。用于构造 latent 的感知 checkpoint 和 endpoint catalog 仍属于本分支之外的外部输入。
