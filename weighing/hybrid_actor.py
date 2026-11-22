"""Categorical speed with two conditional angle heads; exact mode enumeration."""
import math
import torch
from torch import nn
from torch.distributions import Normal, Categorical
from sac_networks import _mlp, PolicySample

class HybridActor(nn.Module):
    def __init__(self, observation_dim, action_dim=2, hidden_dims=(256,256,256)):
        super().__init__()
        if action_dim != 2:
            raise ValueError('Hybrid action must be [mode, angle_fraction]')
        self.trunk = nn.Sequential(_mlp(observation_dim, hidden_dims[:-1], hidden_dims[-1]), nn.ReLU())
        self.speed_head = nn.Linear(hidden_dims[-1], 2)
        self.angle_heads = nn.ModuleList([nn.Linear(hidden_dims[-1], 2) for _ in range(2)])
        for layer in [self.speed_head, *self.angle_heads]:
            nn.init.uniform_(layer.weight, -0.003, 0.003)
            nn.init.zeros_(layer.bias)

    def branches(self, observations, deterministic=False):
        features = self.trunk(observations)
        log_modes = torch.log_softmax(self.speed_head(features), dim=-1)
        parameters = torch.stack([head(features) for head in self.angle_heads], dim=1)
        means, log_std = parameters.unbind(dim=-1)
        dist = Normal(means, log_std.clamp(-20., 2.).exp())
        raw = means if deterministic else dist.rsample()
        angle = (raw.tanh() + 1.) * .5
        # Stable log Jacobian of (tanh(x)+1)/2, entropy in normalized units.
        jacobian = math.log(2.) - 2. * (raw + nn.functional.softplus(-2. * raw))
        log_angles = dist.log_prob(raw) - jacobian
        modes = torch.arange(2, device=angle.device, dtype=angle.dtype).expand_as(angle)
        return log_modes.exp(), log_modes, torch.stack((modes, angle), dim=-1), log_angles

    def sample(self, observation, *, deterministic=False, with_log_prob=True):
        probs, log_modes, actions, log_angles = self.branches(observation, deterministic)
        mode = probs.argmax(dim=-1) if deterministic else Categorical(probs=probs).sample()
        index = torch.arange(len(mode), device=mode.device)
        action = actions[index, mode]
        log_prob = (log_modes + log_angles)[index, mode, None] if with_log_prob else None
        if deterministic:
            mean_action = action
        else:
            with torch.no_grad():
                _, _, mean_actions, _ = self.branches(observation, True)
                mean_action = mean_actions[index, probs.argmax(dim=-1)]
        return PolicySample(action, log_prob, mean_action)

def branch_values(critic, observations, actions):
    batch = len(observations)
    expanded = observations[:, None, :].expand(-1, 2, -1).reshape(batch * 2, -1)
    q1, q2 = critic(expanded, actions.reshape(batch * 2, 2))
    return torch.minimum(q1, q2).reshape(batch, 2)
