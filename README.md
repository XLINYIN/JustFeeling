# JustFeeling

粉末称量项目的三个独立资产：感知智能体、勺子和粉末环境、称量智能体。

```text
JustFeeling/
├── perception/   endpoint 试探、无序历史编码器、行为 latent、训练结果
├── environment/  只有勺子和粉末的 Isaac Lab 物理环境
└── weighing/     称量任务边界、latent 观测适配器和 SAC
```

## 1. 感知智能体

入口：[perception/README.md](perception/README.md)

当前冻结模型是一个 8 维行为 latent：

```text
无序 endpoint 历史
  → DeepSets masked pooling
  → latent_mu / latent_logvar
  → 候选动作的剩余比例预测
```

模型输入只有动作类型、动作幅度、动作速度和质量比例。`powder_id`、AoR、绝对
质量、位姿、`probe_index` 和仿真参数不会进入模型。

已完成的 H100 训练权重位于：

```text
perception/checkpoints/behavioral_latent_seed41_best.pt
```

在未见粉末测试集上，使用 9 条历史预测留出 probe 的剩余比例 MAE 约为 0.0209，
对应剩余质量 MAE 约 35 mg。当前权重作为冻结 encoder 接入称量智能体。

## 2. 环境

入口：[environment/README.md](environment/README.md)

```python
from environment.powder_env import PowderSpoonEnv, PowderSpoonEnvCfg
```

该包公开纯勺子和粉末环境：

- `evaluate=False` 是默认协议；
- 不执行 target-mass reward、success 或称量终止；
- `step_macro()` 支持 Incline、Shake、Roll、Settle；
- 每次 probe 可在复位前读取 `m_after`；
- USD 资产位于 `environment/assets/`，两个文件必须同时存在。

感知试探动作协议：

- Incline：0–30°，速度因子固定 0.15；
- Shake：2–15 mm，速度因子 0.10–0.25；
- 每次试探独立装填，模型只使用质量比例。

## 3. 称量智能体

入口：[weighing/README.md](weighing/README.md)

```python
from weighing.task_environment import PowderWeighingTaskEnv, PowderWeighingTaskEnvCfg
```

称量智能体的默认 observation 为 24 维：

```text
7 维称量状态
+ 8 维 latent_mu
+ 8 维 latent_logvar
+ 历史数量 / 9
```

7 维称量状态包含当前质量比例、目标质量比例、质量误差和上一个动作的四个参数，
不包含 AoR 和粒子内部状态。`weighing/perception_adapter.py` 从 endpoint JSONL
加载历史并调用冻结感知模型。缺少历史记录时会显式报错；`--no-perception` 才是
无 latent 的对照实验。

SAC 动作仍为四维连续动作，环境执行固定流程：

```text
Roll → Incline → Shake → restore → settle → task evaluation
```

称量任务和 SAC learner 已分离，四 GPU 版本使用同步梯度更新一个共享网络。

## 快速检查

感知和环境需要 Isaac Lab 或服务器上的对应运行时。称量 learner 可以先执行无仿真
smoke test：

```bash
python weighing/train_ratio_sac.py --smoke --device cpu \
  --output /tmp/ratio_sac_perception_smoke.pt
```

真实称量运行需要 endpoint 数据：

```bash
$ISAACLAB_PYTHON weighing/run_isaac_ratio_sac.py \
  --probe-records data/260010243/endpoint_probes.jsonl \
  --history-count 5 --episodes 100
```

## 当前边界

感知模型已经可以生成有用的粉末行为 latent，但称量智能体还没有完成使用该 latent
后的正式训练和对照评估。主动感知动作标签仍是可选的模型伪标签，固定随机试探流程
可以独立生成 latent。
