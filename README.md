# 0.6 mm 大勺 · 六动作感知智能体

从六个 8 mm 试探动作的记录生成 16 维潜变量。训练监督量为安息角、粉末–粉末动摩擦和粉末–勺面动摩擦。发布权重为 `model/best.pt`，训练精度见 `model/evaluation.json`。

先在试探采集分支生成完整数据，将下列 PROBE_RUN 替换为该次采集的输出目录：

```bash
PROBE_RUN=/path/to/probes/runs/collection_v1
bash train.sh --input "$PROBE_RUN/endpoint_records.jsonl" --metadata "$PROBE_RUN/completion.json" --output-dir runs/train
```

训练环境使用 PyTorch，可用 PYTHON_BIN 指定 Python 解释器。推理参数见 `python predict.py --help`。
