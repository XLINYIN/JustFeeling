# 0.6 mm 大勺 · 六动作试探数据采集

使用 Plate4 安息角落在 20–45° 的 2,000 种粉末，每 5° 一档，每档 400 种。每种粉末配三档勺面摩擦。每个组合固定 8 mm 行程，在速度因子 0.10 和 0.15 下分别测 5°、10°、15°。每个动作独立装填三次，完整采集共 108,000 条。

在装有 Isaac Sim / Isaac Lab 的 Linux GPU 机器上，进入本分支根目录运行：

```bash
bash run_forward.sh
```

另一台共享同一输出目录的采集机器可运行 `bash run_reverse.sh` 从反向补齐。输入清单保存在 `inputs/`，模拟资产保存在 `environment/`。完成后将 `runs/collection_v1/endpoint_records.jsonl` 和 `completion.json` 交给感知训练模块。
