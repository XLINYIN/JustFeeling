# 实机 endpoint 推理

入口：`predict_endpoint.py`；模型定义：`aor_latent.py`。
仅依赖 Python 和 PyTorch，无需 Isaac、仿真环境或训练脚本。

随机实机试探动作由 `random_probe_generator.py` 生成。它只输出动作规格，
不会直接控制设备；控制器应在每个动作前重新装填粉末，并在复位前读取
`m_after`。

## 部署文件

复制以下文件到目标电脑，保持相对目录：

```text
deployment/perception/
  predict_endpoint.py
  random_probe_generator.py
  aor_latent.py
  endpoint_real_example.json
  aor_latent_v2_best.pt
```

权重已从 10243 下载至上述本地路径，是 2026-09-30 V2 第 370 epoch
checkpoint。加载时自动读取网络结构、隐藏层宽度、
AoR 范围和历史数量范围，不需要手动重建网络。

## 命令行

生成 10 个随机动作：

```bash
python deployment/perception/random_probe_generator.py \
  --count 10 --seed 20261004 --output probe_actions.json
```

只生成 Incline 或 Shake：

```bash
python deployment/perception/random_probe_generator.py --count 5 --kind incline
python deployment/perception/random_probe_generator.py --count 5 --kind shake
```

每条动作包含物理值和模型输入所需的归一化值：

```text
Incline: 0–30 degrees, speed_factor=0.15
Shake:   2–15 mm, speed_factor=0.10–0.25
```

`amplitude` 和 `speed` 是传给感知模型的归一化值；实机控制器应使用
`amplitude_deg` / `amplitude_mm` 与 `speed_factor`。动作输出中的
`requires_refill` 和 `measure_mass_after_before_reset` 是执行协议提示。

在 JustFeeling 目录运行（默认 CPU）：

```bash
python deployment/perception/predict_endpoint.py --input deployment/perception/endpoint_real_example.json
```

指定权重、GPU 和输出文件：

```bash
python deployment/perception/predict_endpoint.py --checkpoint deployment/perception/aor_latent_v2_best.pt --input my_endpoints.json --device cuda:0 --output result.json
```

`--input -` 可读取标准输入。示例 JSON 的质量/比例为演示数据，不是实测结果。

## 输入约定

输入为非空 JSON 数组，或 `{"probes": [...]}`。同一次调用的记录必须来自同一种粉末；
每次试探独立装填，按采集协议完成前处理，并在复位前测量动作后质量。

每条记录：

| 内容 | 字段与范围 |
|---|---|
| 动作类型 | `kind`: `incline` / `shake`（也接受 0 / 1） |
| 倾斜幅度 | `amplitude_deg`: 0–30°，向下为正 |
| 振动幅度 | `amplitude_mm`: 2–15 mm，正的位移幅值，不填仿真方向负号 |
| 归一化幅度 | 也可使用 `amplitude`: 0–1；倾斜 = 角度/30，振动 = (mm−2)/13 |
| 速度 | `speed_factor`: 0.10–0.25，或 `speed`: 归一化 0–1 |
| 倾斜速度 | 固定 0.15，允许省略；shake 必须提供速度 |
| 端点结果 | `retention_ratio` = 动作后质量/动作前质量，例如 70% 写作 0.70 |
| 质量替代输入 | `mass_before_mg` + `mass_after_mg`，或二者均使用 `_kg` |

归一化速度为 `(speed_factor−0.10)/0.15`，因子并非物理单位速度。
若同时提供比例与质量或多种动作表示，脚本会检查是否一致。
`valid=false`、空历史、非有限值、非正的动作前质量、越界动作均报错，
不会悄悄丢弃记录。保留比例容差与训练相同：大于 1.001 报错，1–1.001 截至 1。
粉末 ID、AoR 标签、probe_index 和其他仿真参数不会进入网络。

## Python API（推荐在线运行时使用）

从 JustFeeling 目录导入；初始化一次，重复调用：

```python
from deployment.perception.predict_endpoint import EndpointPerception

agent = EndpointPerception(device="cpu")
result = agent.predict(endpoint_records)  # list[dict]，每次可传不同数量
latent_z = result["latent_z"]            # 长度 16 的 list[float]
aor_deg = result["aor_deg"]              # 连续 AoR，单位：度
```

若只复制上面的部署文件，可将 deployment/perception 目录放到 Python 搜索路径，
再使用 `from predict_endpoint import EndpointPerception`。

## 不定长与输出含义

支持任意非空历史长度，使用全部记录，无随机子集采样、截断或多次预测平均。
模型直接对输入集合输出一个确定性 latent，再由同一个 latent 得出 AoR。
改变记录顺序应不改变结果（浮点计算可能有微小差异）。

当前 V2 训练范围是 6–12 条历史；输入范围外仍可推理，但返回
`within_training_history_range=false`，该长度下的精度尚未验证。
返回的 `history_count` 为实际输入数量，`checkpoint_sha256` 用于核对权重。

AoR 输出限制在 15–50°，它是仿真标签的预测，并非经过实机标定的测量。
此前约 4.13° 的指标来自仿真数据上五个子集预测取平均，不能直接视为这里
单个历史集合的实机误差。该脚本只根据已执行的 endpoint 结果推理，不控制设备动作。
