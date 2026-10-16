# Performance comparison

This comparison uses the four-rank episode and metric logs for the selected
0.6 mm training runs. The raw logs are not included in the repository. Each
`last 200` value is calculated after ordering episodes by gradient update count;
it matches the project's 200-episode fine-grained metric. Overall values cover
all recorded episodes, including early curriculum stages, so they should not be
read as final-policy performance.

| Branch | Observation / action | Episodes | Max gradient updates | Overall mean error | Last 200 mean error | Last 200 success | Last 200 overshoot | Last 200 timeout | Checkpoints |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `aor8-shake2-15mm-incline0-30` | AoR8; shake 2–15 mm; incline 0–30° | 6,768 | 14,717 | 12.69% | 5.31% | 64.5% | 35.5% | 0.0% | 1 |
| `latent16-shake2-15mm-incline0-30` | Latent16; shake 2–15 mm; incline 0–30° | 6,517 | 14,203 | 13.29% | 4.12% | 69.5% | 28.0% | 3.5% | 1 |
| `latent16-shake2-25mm-incline0-30` | Latent16; shake 2–25 mm; incline 0–30° | 10,932 | 14,695 | 22.94% | 4.47% | 73.5% | 26.5% | 0.0% | 5 |

The narrow Latent16 run has the lowest last-200 mean error. The wide-shake
Latent16 run has the highest last-200 success rate and the lowest last-200
overshoot rate, while its all-episode mean is pulled upward by early training.
The AoR8 run is the only 8-dimensional observation policy. These are run-level
summaries, not a matched-seed benchmark; the action ranges and training
histories differ.

For checkpoint details, see each branch's `PERFORMANCE.md`.

---

# 中文翻译

## 性能对比

本对比使用三个选定 0.6 mm 训练运行的四个 rank 的 episode 和指标日志。原始日志不包含在仓库中。每个“最后 200”指标都按梯度更新次数排序后计算，与项目使用的 200-episode 细粒度指标一致。总体指标覆盖所有已记录的 episode，包括课程早期阶段，因此不应直接视为最终策略性能。

| 分支 | Observation / 动作 | Episode 数 | 最大梯度更新次数 | 总体误差均值 | 最后 200 次误差均值 | 最后 200 次成功率 | 最后 200 次过冲率 | 最后 200 次超时率 | Checkpoint 数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `aor8-shake2-15mm-incline0-30` | AoR8；Shake 2–15 mm；下倾角 0–30° | 6,768 | 14,717 | 12.69% | 5.31% | 64.5% | 35.5% | 0.0% | 1 |
| `latent16-shake2-15mm-incline0-30` | Latent16；Shake 2–15 mm；下倾角 0–30° | 6,517 | 14,203 | 13.29% | 4.12% | 69.5% | 28.0% | 3.5% | 1 |
| `latent16-shake2-25mm-incline0-30` | Latent16；Shake 2–25 mm；下倾角 0–30° | 10,932 | 14,695 | 22.94% | 4.47% | 73.5% | 26.5% | 0.0% | 5 |

窄动作 Latent16 运行的最后 200 次误差均值最低。宽动作 Latent16 运行的最后 200 次成功率最高、过冲率最低；它的全程误差均值受到训练早期阶段影响而偏高。AoR8 运行是唯一使用 8 维 observation 的策略。这些是运行级汇总，不是匹配随机种子的基准测试；动作范围和训练历史并不相同。

Checkpoint 详情请查看各分支的 `PERFORMANCE.md`。
