# 0.3 mm 小勺称量：五次动作与 20% 单步掉粉软惩罚

当前小勺版本：`weighing/0p3mm-little-spoon-drop20-steps5`，发布于 2026-11-07。

本分支包含当前称量训练代码、独立粉末/勺壁摩擦环境、粉末参数、试探记录和冻结感知权重。称量智能体从零训练；本发布没有附带这一版已训练的称量 checkpoint，也没有真机性能结论。

## 训练任务

`M0` 是每次 reset 和准备动作结束后、实际留在勺子上的质量，任务内固定。目标 `T` 是**勺上剩余质量**，连续均匀抽取 `0.2 M0` 至 `0.8 M0`。

| 项目 | 设置 |
| --- | --- |
| Shake 单程距离 | 2–12 mm |
| Shake 速度因子 | 0.1–0.2（无量纲，不是 m/s） |
| Incline | 0–20° |
| Incline / 回正速度因子 | 固定 0.15 |
| 动作末尾 Roll | 固定 5°，速度因子 0.15 |
| 完整动作顺序 | Incline → Shake 往返 → 恢复初始 pitch → Roll |
| 各动作阶段稳定等待 | 0.5 秒 |
| 最大完整动作数 | 5 次；第 5 次稳定后结算 |
| 成功 | `abs(M − T) / M0 < 0.02` |
| 课程进阶 | 最近 200 个任务平均 `abs(M − T) / M0 < 0.03` |
| SAC 熵系数 | 固定 `alpha = 0.2` |
| 并行环境 | 默认每张可见 GPU 12 个 |

归一化策略动作 `[a0, a1, a2] ∈ [0,1]^3` 的映射：

```text
distance_mm = 2 + 10 * a0
shake_speed_factor = 0.1 + 0.1 * a1
incline_degrees = 20 * a2
```

每个完整动作（包括末尾 Roll 和稳定等待）增加一次软惩罚：

```text
d = (M_before − M_after) / M0
reward_step_drop_penalty = −2 * max(0, d − 0.20)
reward_total = reward_progress + reward_terminal + reward_step_drop_penalty
```

掉粉 25%、30%、40% M0 分别额外扣 0.10、0.20、0.40。成功、过冲、动作耗尽时均计入；超过 20% 本身不触发终止，也不会在仿真里截断真实质量变化。它鼓励小幅控制，不能保证物理掉粉一定低于 20%。原过程、终点精度、过冲和耗尽奖励保留，完整参数见 [唯一实验配置](configs/latent_observation.json)。

Observation 为 23 维：当前质量/M0、目标质量/M0、上一动作掉粉量/M0、上一动作的三个归一化值、16 维感知潜变量、当前请求动作序号/5。最后一维依次为 0.2、0.4、0.6、0.8、1.0。

## 感知与物理环境

冻结感知模型、试探记录及其归一化沿用配套版本，**不能用新的称量动作范围替换感知归一化**：

- 六组感知试探：10/15/20° × 8/16 mm，速度因子 0.15。
- 感知归一化：倾角 0–30°、距离 2–16 mm、速度因子 0.1–0.25。
- 使用全部 2,000 个配套粉末，AoR 范围 25–45°；课程从 30–35° 开始扩展。
- 使用运动学 target 驱动勺子，独立设置粒子间与粒子/勺子接触摩擦。
- 1,560 个名义直径 0.3 mm 的刚性颗粒；保留原数值质量倍增与形状模型。该环境尚未完成特定真实粉末的标定。

三个数据文件已随分支发布；文件说明和哈希见 [data/README.md](data/README.md)。不要重新格式化 JSONL，感知加载器会校验记录文件的整文件哈希。

## 环境与启动

需要 Linux、NVIDIA GPU，以及能导入 `isaaclab.app`、`isaaclab_physx`、PyTorch、NumPy、Ruckig、Warp 的 Isaac Lab / Isaac Sim 环境。不能直接假定旧版 Isaac Lab API 兼容。启动脚本需要 Bash 5.1+、`flock`、`nvidia-smi`。可视化脚本要求用户提前激活 Python 环境，不包含 conda 激活操作。

本次验证服务器读取到的包版本：Python 3.12；`isaaclab 6.1.14`、`isaaclab_physx 1.1.3`、`isaacsim 6.0.0.0`、`torch 2.10.0+cu128`、`numpy 2.5.2`、`ruckig 0.19.4`、`warp-lang 1.13.0`。这是一份运行环境记录，不是可直接在普通 Python 环境里安装的依赖清单。

```bash
git clone --single-branch --branch weighing/0p3mm-little-spoon-drop20-steps5 \
  https://github.com/XLINYIN/JustFeeling.git
cd JustFeeling

# 先手动激活已配置好的 Isaac Lab 环境。
ISAACLAB_PYTHON="$(command -v python)" bash train_max_gpu.sh
```

默认使用全部可见 GPU，也遵循 `CUDA_VISIBLE_DEVICES`；可通过 `GPU_IDS=0,1` 指定。每卡一个 worker、12 个并行环境。脚本占用前台，Ctrl+C 请求正常保存退出；不要加 `nohup` 或 `&`。服务器既有默认 Python 路径可继续使用，其他设备通过 `ISAACLAB_PYTHON` 覆盖。

首次运行从零开始，后续使用相同命令续跑。checkpoint、重放和训练记录写入：

```text
data/0p3mm/weighing_action2_12_steps5_drop20_v1/
```

配置协议为 schema 7 / `precision_reset_initial_mass_drop20_v2`。旧四动作模型和 replay 不兼容；加载器会拒绝错误协议。保留阶段前保存、训练状态继承和最优 checkpoint 记录机制。

另一个终端只读监视最近 200 个任务：

```bash
python monitor_0p3mm_training.py
```

有头查看：`bash run_visual_headful.sh`。该入口使用同一配置文件；使用前核对其中 `run` 模式和 checkpoint 路径。

## 验证与发布范围

```bash
python -m unittest discover -s tests -p 'test_*.py'
python validate_five_actions.py --headless --device cuda:0 \
  --output validation/five_actions_manual
```

第二条命令要求输出目录不存在，只运行两环境的五次动作验证及一次 SAC 更新/保存恢复，不启动正式训练。

发布前本地 44 项测试通过。独立目录中缺少外部历史感知权重时，相应的旧模型拒绝对照测试会跳过；其余测试仍运行。服务器 H100 已通过两环境各五次完整动作、第 5 次耗尽结算、reset、SAC 更新和 checkpoint 恢复。超过 20% 的惩罚分支由单元/注入测试覆盖，该物理验证使用最小动作，未实际触发超额惩罚。尚未验证 5090 多卡长跑或这一版的真机性能。

本分支不包含历史小勺策略、旧称量权重、旧采集实验、训练日志、验证输出或真机部署包。三个 0.6 mm 版本仍在各自独立分支中；仓库首页提供入口。

## English summary

Current 0.3 mm little-spoon training release: shake 2–12 mm, speed factor 0.1–0.2, incline 0–20°, and at most five complete actions. A per-action penalty `-2 * max(0, dropped_mass / M0 - 0.20)` is added after settling. Targets and all error criteria use the reset spoon mass `M0`. Frozen perception weights and matching data are included. No trained weighing policy or real-robot performance claim is included in this release.
