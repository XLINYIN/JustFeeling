# JustFeeling

粉末感知与称量智能体仓库。`main` 保留为分支索引；训练源码、配置和配套文件在对应版本分支中。

## 当前 0.3 mm 小勺版本

**[五次动作 / 20% 单步掉粉软惩罚](https://github.com/XLINYIN/JustFeeling/tree/weighing/0p3mm-little-spoon-drop20-steps5)**

当前小勺训练分支为 `weighing/0p3mm-little-spoon-drop20-steps5`，替代已删除的旧小勺感知采集、早期称量集成和摩擦修复分支。

- Shake 2–12 mm，速度因子 0.1–0.2，Incline 0–20°，最多五次完整动作。
- 每次掉粉超过 reset 后初始质量 M0 的 20% 时，追加 `−2 × max(0, 掉粉量/M0 − 0.20)`；这是软惩罚，不是物理硬上限。
- 目标为勺上剩余质量 20%–80% M0；成功误差小于 2% M0，课程进阶最近 200 任务均值误差小于 3% M0。
- 包含当前摩擦环境、23 维 observation 的 SAC 训练代码、冻结感知模型、粉末参数和试探数据。
- **本发布不包含已训练的新称量模型；尚无这一版的真机性能结论。**

```bash
git clone --single-branch --branch weighing/0p3mm-little-spoon-drop20-steps5 \
  https://github.com/XLINYIN/JustFeeling.git
cd JustFeeling
# 先激活已配置好的 Isaac Lab 环境。
ISAACLAB_PYTHON="$(command -v python)" bash train_max_gpu.sh
```

默认全部可见 GPU，每卡 12 环境，前台运行；首次从零训练，之后同一命令续跑。依赖、奖励、感知归一化和验证边界详见该分支 README。

## 保留的 0.6 mm 版本

| 分支 | Observation | 动作范围 |
| --- | --- | --- |
| [aor8-shake2-15mm-incline0-30](https://github.com/XLINYIN/JustFeeling/tree/aor8-shake2-15mm-incline0-30) | AoR，8 维 | Shake 2–15 mm，Incline 0–30° |
| [latent16-shake2-15mm-incline0-30](https://github.com/XLINYIN/JustFeeling/tree/latent16-shake2-15mm-incline0-30) | Latent16，24 维 | Shake 2–15 mm，Incline 0–30° |
| [latent16-shake2-25mm-incline0-30](https://github.com/XLINYIN/JustFeeling/tree/latent16-shake2-25mm-incline0-30) | Latent16，24 维 | Shake 2–25 mm，Incline 0–30° |

上述三个分支及其已有称量权重保持原样。其训练记录的汇总见 [0.6 mm 性能对比](PERFORMANCE_COMPARISON.md)；这些指标不适用于新的 0.3 mm 五动作版本。各分支的 `RELEASE_SCOPE.md` 说明其外部运行依赖。

## English

The current little-spoon release is [weighing/0p3mm-little-spoon-drop20-steps5](https://github.com/XLINYIN/JustFeeling/tree/weighing/0p3mm-little-spoon-drop20-steps5): 2–12 mm shake, speed factor 0.1–0.2, incline 0–20°, five-action budget, and a soft penalty for dropping more than 20% of the reset spoon mass in one action. It includes training code and matched frozen perception assets, but no trained weighing checkpoint or real-robot performance claim. The three independent 0.6 mm releases above are preserved.
