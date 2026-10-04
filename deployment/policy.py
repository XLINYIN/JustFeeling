"""Latent 称量策略的最小实机部署接口。

输入：24 维 latent observation。
输出：四维 [0, 1] 动作，顺序由实机动作协议定义。
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


def _mlp(input_dim: int, hidden_dims: Sequence[int], output_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = int(input_dim)
    for width in hidden_dims:
        layers.extend((nn.Linear(previous, int(width)), nn.ReLU()))
        previous = int(width)
    layers.append(nn.Linear(previous, int(output_dim)))
    return nn.Sequential(*layers)


class _Actor(nn.Module):
    """与训练时完全一致的 squashed Gaussian actor。"""

    def __init__(self, observation_dim: int, action_dim: int, hidden_dims: Sequence[int]):
        super().__init__()
        widths = tuple(int(width) for width in hidden_dims)
        if not widths:
            raise ValueError("actor hidden_dims cannot be empty")
        self.trunk = nn.Sequential(_mlp(observation_dim, widths[:-1], widths[-1]), nn.ReLU())
        self.mean = nn.Linear(widths[-1], action_dim)
        self.log_std = nn.Linear(widths[-1], action_dim)

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.trunk(observation)
        return self.mean(features), self.log_std(features).clamp(-20.0, 2.0)

    def action(self, observation: torch.Tensor, deterministic: bool) -> torch.Tensor:
        mean, log_std = self.forward(observation)
        if deterministic:
            pre_tanh = mean
        else:
            pre_tanh = Normal(mean, log_std.exp()).sample()
        return 0.5 * (torch.tanh(pre_tanh) + 1.0)


class LatentPolicy:
    """加载最终 Latent checkpoint，并把 observation 转成下一步动作。

    ``predict`` 支持形状 ``(24,)`` 或 ``(N, 24)``，返回对应的 ``(4,)`` 或
    ``(N, 4)``。实机部署建议使用 ``deterministic=True``。
    """

    observation_dim = 24
    action_dim = 4

    def __init__(self, checkpoint: str | Path | None = None, device: str = "cpu"):
        if checkpoint is None:
            checkpoint = Path(__file__).parent / "weights" / "sac_shared.pt"
        self.device = torch.device(device)
        payload = torch.load(Path(checkpoint), map_location=self.device, weights_only=False)
        config = payload.get("config", {})
        saved_obs = int(config.get("observation_dim", self.observation_dim))
        saved_action = int(config.get("action_dim", self.action_dim))
        if (saved_obs, saved_action) != (self.observation_dim, self.action_dim):
            raise ValueError(f"checkpoint schema is ({saved_obs}, {saved_action}), expected (24, 4)")
        hidden = tuple(config.get("actor_hidden_dims", (256, 256, 256)))
        self.actor = _Actor(self.observation_dim, self.action_dim, hidden).to(self.device)
        self.actor.load_state_dict(payload["actor"])
        self.actor.eval()
        for parameter in self.actor.parameters():
            parameter.requires_grad_(False)

    @torch.inference_mode()
    def predict(self, observation, deterministic: bool = True) -> np.ndarray:
        values = np.asarray(observation, dtype=np.float32)
        single = values.ndim == 1
        if single:
            values = values[None, :]
        if values.ndim != 2 or values.shape[1] != self.observation_dim:
            raise ValueError(f"observation must have shape (24,) or (N, 24), got {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError("observation contains NaN or infinite values")
        tensor = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        actions = self.actor.action(tensor, deterministic=deterministic).cpu().numpy()
        return actions[0] if single else actions

    __call__ = predict
