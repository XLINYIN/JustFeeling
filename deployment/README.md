# Latent 版本实机部署

本目录只包含实机策略推理所需的 actor 代码和最终权重。它不依赖 Isaac Lab、endpoint catalog、感知 checkpoint 或训练 replay buffer。

接口为：

```python
from deployment import LatentPolicy

policy = LatentPolicy("Deployment/weights/sac_shared.pt", device="cuda")
action = policy.predict(observation, deterministic=True)
```

输入 `observation` 必须是 24 维：

```text
[current_mass/M0, target_mass/M0, mass_change/M0,
 last_shake_amplitude, last_shake_speed, last_shake_incline,
 last_roll_amplitude, latent_z[16], history_count/15]
```

输出是四维 `[0, 1]` 连续动作，顺序为 `[shake_amplitude, shake_speed, shake_incline, roll_amplitude]`。默认使用确定性 actor 均值动作；`deterministic=False` 可用于随机探索。上游感知系统负责生成 `latent_z`，部署包不会自行运行 endpoint 感知模型。
