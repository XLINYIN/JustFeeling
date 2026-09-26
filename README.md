# JustFeeling

感知智能体的端点试探、粉末响应建模和主动感知研究代码。

当前仓库按以下闭环组织：

```text
同一粉末的试探集合
        ↓
无序历史编码器
        ↓
粉末行为 latent
        ↓
候选动作响应预测 / 信息增益
        ↓
下一次试探动作
```

## 当前已经验证的内容

`perception_history_lab/` 是目前最稳定的实验主线。它比较了 Action-only、
DeepSets、Residual DeepSets 和 Ridge latent。数据按完整 `powder_id` 分组，
不让同一粉末跨越训练、验证和测试集。

在 2,000 个粉末、20,000 条端点试探数据上，Ridge latent 的两个随机种子在
4,000 条未见粉末测试样本上得到：

| 同一粉末历史数量 | 剩余比例 MAE |
|---:|---:|
| 0 | 0.03529 |
| 1 | 0.03242 |
| 3 | 0.02845 |
| 5 | 0.02488 |
| 9 | **0.02210** |

K=9 时剩余质量 MAE 约为 37 mg，Action-only 基线约为 59 mg。历史换成其他
粉末后误差升至约 0.04656。该结果证明历史能提供粉末特有的响应信息，但当前
信息主要来自相似动作，尚未证明 latent 是动作无关的物理性质表示。

## 目录

### `perception/`

端点协议、DeepSets masked pooling 编码器、旧响应训练器、四 GPU 响应训练器、
数据采集器和旧主动策略。

`train_perception_policy.py` 是早期的实验性策略训练器，它按 decoder 响应方差
选择动作，尚未作为最终信息增益策略验证。

### `perception_history_lab/`

当前响应预测实验：

- `models.py`：Action-only、Residual、Ridge latent 等模型；
- `experiment.py`：粉末级拆分、K 消融、foreign-history 对照和断点保存；
- `cross_action_eval.py`：跨动作、跨幅度控制评估；
- `audit_endpoint_identifiability.py`：端点数据可辨识性审计；
- `behavioral_latent.py`：多目标响应预测和 latent 不确定性模型；
- `train_behavioral_latent.py`：严格粉末级划分的多目标训练器；
- `generate_information_gain_labels.py`：基于 latent 不确定性下降的动作标签生成器；
- `README.md`：H100 实验记录和结果解释。

仓库中只保留结果摘要 JSON，不提交端点原始 JSONL、训练日志或 checkpoint。
原始数据位于服务器实验目录，运行时通过 `--input` 指定。

### `clean_env/`

端点采集所需的 Isaac Lab 刚体粉末环境、运动控制器和 USD 资产。运行采集需要
Isaac Lab、Omniverse、Warp、Ruckig 和 `isaaclab_physx` 环境。

### `powder_catalog.py`、`generate_powder_manifest.py`、`configs/`

读取 0.6 mm、AoR 15–35° 粉末参数表并生成采集用 manifest。

## 端点数据采集

```bash
export ISAACLAB_PYTHON=/opt/miniconda3/envs/isaaclab3/bin/python
$ISAACLAB_PYTHON perception/run_endpoint_probes.py \
  --headless \
  --catalog aor_training_d0p6mm_15_35deg.xlsx \
  --output data/endpoint_probes.jsonl \
  --powder-count 2000 \
  --probes-per-powder 10 \
  --min-aor 15 --max-aor 35 \
  --envs-per-rank 4
```

采集协议只保留 Incline 和 Shake：Incline 速度固定 0.15，Shake 速度因子在
0.10–0.25；每次试探独立重新装填，先记录 `m_after` 再复位。

## 响应模型实验

```bash
python perception_history_lab/experiment.py \
  --input data/endpoint_probes.jsonl \
  --output results \
  --steps 20000 --eval-every 1000 --batch-size 512 \
  --models action_only ridge_latent \
  --seeds 41 43 --final-test
```

训练脚本保存 `latest.pt` 和验证集最优的 `best.pt`，并在数据哈希、模型、随机
种子或批大小不一致时拒绝错误续跑。

## 多目标行为 latent 训练

该实验让同一组历史产生一个 latent，同时预测多个未观测动作，并输出响应的
预测方差：

```bash
python perception_history_lab/train_behavioral_latent.py \
  --input data/endpoint_probes.jsonl \
  --output behavioral_latent_run \
  --steps 10000 --batch-size 512 --targets-per-context 3 \
  --z-samples 4 --seeds 41 43
```

训练完成后，可用最佳 checkpoint 生成模型驱动的信息增益动作标签：

```bash
python perception_history_lab/generate_information_gain_labels.py \
  --input data/endpoint_probes.jsonl \
  --checkpoint behavioral_latent_run/seed41/best.pt \
  --output behavioral_latent_run/information_gain_labels.jsonl \
  --contexts 1000
```

这些标签用于训练主动感知策略，暂时不等同于已验证的在线策略。当前速度效应
在端点数据中很弱；若要让策略学习速度，需固定测量时刻或补充速度敏感的观测。

服务器上的 H100 实验（`behavioral_latent_h100`）已经完成：两个随机种子各训练
10,000 步，最佳验证步数分别为 9,000 和 9,500。未见粉末测试集上的 K=9 结果为
剩余比例 MAE 约 0.0209、剩余质量 MAE 约 34.9 mg；K=0 时分别约 0.0412 和
67.9 mg。4 个潜变量样本的预测区间覆盖率约 0.95–0.96，说明输出的不确定性
不是常数，且随历史增加而收缩。摘要保存在
`perception_history_lab/behavioral_latent_h100_summary.json`。

基于 seed 41 最佳模型生成了 1,000 条模型驱动的信息增益标签。当前标签中约
97.5% 选择 Incline，主要集中在 26.25–30°；这反映了当前候选动作和模型的不确定性
结构，必须再通过仿真闭环验证后才能作为主动策略监督。标签分布摘要在
`perception_history_lab/behavioral_latent_h100_label_summary.json`，原始 JSONL
保留在服务器实验目录，不提交到仓库。

## 当前研究下一步

下一阶段应使用这些标签训练主动感知策略，并在仿真器中与随机动作、固定动作
基线比较。仿真器参数只可作为训练阶段的辅助监督，部署时感知智能体仍只读取
端点动作和质量比例；模型驱动的标签不能替代真实环境中的信息增益评估。

## 环境依赖

普通历史模型需要 Python、PyTorch 和 NumPy。端点采集还需要 Isaac Lab 运行时；
`clean_env/README.md` 记录了仿真环境接口和动作协议。
