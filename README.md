# 0.3 mm Original · 试探动作采集
这里提供生成训练数据的八动作采集器、独立装填环境和冻结清单。1,200 种 Plate4 粉末各配三个勺面摩擦档，共 3,600 个组合。每个动作用独立装填重复三次，共 86,400 条记录。

Shake 固定 8 mm。速度因子 0.10 对应 0°、5°、10°、15°，速度因子 0.15 对应 5°、10°、15°、20°。感知模型从中选用五个动作。

在 Linux Isaac Lab 环境中运行 `bash run_forward.sh` 或 `bash run_reverse.sh`。查看采集进度用 `bash run_forward.sh --status`。详见 [采集与续跑说明](README.zh-CN.txt)。完成的感知训练数据见[感知分支](https://github.com/XLINYIN/JustFeeling/tree/0p3mm-original/perception/perception_training/data)。
