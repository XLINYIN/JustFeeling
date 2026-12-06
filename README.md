# 0.3 mm Original · 五动作感知智能体
固定 8 mm shake，使用速度因子 0.10 下的 0°、5°、10°，以及 0.15 下的 5°、10°。模型输出 16 维潜变量，监督量为安息角、粉末间动摩擦和粉末与勺面的动摩擦。

0.15的15°试探动作被认为是不必要的

训练数据、训练入口和配套权重位于 `perception_training/`。要在独立目录复训，运行 `MODEL_OUT="$PWD/runs/perception" bash train_perception.sh`。Original 权重为 `perception_training/model/best.pt`。

实机感知入口位于 `deploy_minimal/prediction/`。离线示例可在分支根目录执行：
```bash
python deploy_minimal/prediction/infer.py --input deploy_minimal/prediction/examples/reference.json --output FeelingResult.json
```
感知权重 SHA-256 为 `624cc51da4588667ca447ce8313c008e6b7fabe8ef76ed0d2ccb62ea0ca3a84a`。与称量分支配套时，将两边的 prediction 和 weighting 文件夹放在同一 deploy_minimal 目录下。
