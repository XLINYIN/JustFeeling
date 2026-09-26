"""Multi-target behavioral latent model for endpoint probe histories."""
from __future__ import annotations

import torch
from torch import nn


def _mlp(n_in: int, n_out: int, width: int = 128) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(n_in, width), nn.LayerNorm(width), nn.SiLU(),
        nn.Linear(width, width), nn.SiLU(), nn.Linear(width, n_out),
    )


class BehavioralLatent(nn.Module):
    """Permutation-invariant posterior over a powder's response behavior.

    Context rows contain [incline_one_hot, shake_one_hot, amplitude, speed,
    retention_ratio]. The target action is separate, so one posterior z can
    predict multiple held-out actions from the same context.
    """

    def __init__(self, feature_dim: int = 5, latent_dim: int = 8,
                 hidden_dim: int = 128, max_history: int = 9):
        super().__init__()
        self.feature_dim = feature_dim
        self.latent_dim = latent_dim
        self.max_history = max_history
        self.item = _mlp(feature_dim, hidden_dim)
        self.posterior = _mlp(hidden_dim + 1, hidden_dim)
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = _mlp(latent_dim + 4, 2, hidden_dim)

    def encode(self, context: torch.Tensor, mask: torch.Tensor):
        if context.ndim != 3 or context.shape[-1] != self.feature_dim:
            raise ValueError("context must have shape [batch, history, 5]")
        h = self.item(context)
        weight = mask.to(h.dtype).unsqueeze(-1)
        count = weight.sum(dim=1)
        pooled = (h * weight).sum(dim=1) / count.clamp_min(1.0)
        state = self.posterior(torch.cat((pooled, count / float(self.max_history)), -1))
        mu = self.mu(state)
        logvar = self.logvar(state).clamp(-10.0, 5.0)
        return mu, logvar

    @staticmethod
    def sample(mu: torch.Tensor, logvar: torch.Tensor, samples: int = 1):
        eps = torch.randn((samples,) + mu.shape, device=mu.device, dtype=mu.dtype)
        return mu.unsqueeze(0) + eps * torch.exp(0.5 * logvar).unsqueeze(0)

    def response_params(self, z: torch.Tensor, actions: torch.Tensor):
        """Return logit mean and log standard deviation for retention."""
        if z.ndim == 2:
            mean, logstd = self.decoder(torch.cat((z, actions), -1)).split(1, -1)
            return mean.squeeze(-1), logstd.squeeze(-1).clamp(-5.0, 1.0)
        # z [samples, batch, latent], actions [batch, action] or
        # [batch, targets, action].
        if actions.ndim == 2:
            actions = actions.unsqueeze(0).expand(z.shape[0], -1, -1)
            z = z
        elif actions.ndim == 3:
            targets = actions.shape[1]
            actions = actions.unsqueeze(0).expand(z.shape[0], -1, -1, -1)
            z = z.unsqueeze(2).expand(-1, -1, targets, -1)
        else:
            raise ValueError("actions must have shape [batch, 4] or [batch, targets, 4]")
        flat = torch.cat((z, actions), -1)
        out = self.decoder(flat.reshape(-1, flat.shape[-1])).reshape(*flat.shape[:-1], 2)
        mean, logstd = out.split(1, -1)
        return mean.squeeze(-1), logstd.squeeze(-1).clamp(-5.0, 1.0)

    def forward(self, context, mask, target_actions, z_samples: int = 1):
        mu, logvar = self.encode(context, mask)
        z = self.sample(mu, logvar, z_samples)
        mean, logstd = self.response_params(z, target_actions)
        return mu, logvar, mean, logstd

    def deterministic_response(self, context, mask, actions):
        mu, logvar = self.encode(context, mask)
        mean, logstd = self.response_params(mu, actions)
        return torch.sigmoid(mean), logstd, mu, logvar


def logit_ratio(ratio: torch.Tensor) -> torch.Tensor:
    clipped = ratio.clamp(1.0e-4, 1.0 - 1.0e-4)
    return torch.log(clipped) - torch.log1p(-clipped)


def gaussian_logit_nll(mean, logstd, target_ratio):
    target = logit_ratio(target_ratio)
    std = logstd.exp()
    return 0.5 * (((target - mean) / std).square() + 2.0 * logstd)


def kl_standard_normal(mu, logvar):
    return 0.5 * (mu.square() + logvar.exp() - logvar - 1.0).mean()
