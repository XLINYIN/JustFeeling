"""Endpoint-only response models. No AoR, powder ID, mass, or probe index inputs."""
from __future__ import annotations

import torch
from torch import nn


def mlp(n_in, n_out, width=128):
    return nn.Sequential(nn.Linear(n_in, width), nn.SiLU(),
                         nn.Linear(width, width), nn.SiLU(), nn.Linear(width, n_out))


class ActionOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(4, 1)

    def forward(self, context, mask, action):
        return self.net(action).squeeze(-1).sigmoid()


class SetLatent(nn.Module):
    """A deterministic, query-independent eight-dimensional powder code."""
    def __init__(self, base=None):
        super().__init__()
        self.base = base
        if base is not None:
            for p in base.parameters():
                p.requires_grad_(False)
        self.probe = mlp(6 if base else 5, 128)
        self.to_latent = mlp(129, 8)
        self.decoder = mlp(12, 1)

    def encode(self, context, mask):
        x = context
        if self.base is not None:
            b = self.base(None, None, context[..., :4])
            x = torch.cat((context, (context[..., 4] - b).unsqueeze(-1)), -1)
        h = self.probe(x)
        count = mask.sum(-1, keepdim=True)
        pooled = (h * mask.unsqueeze(-1)).sum(-2) / count.clamp_min(1)
        z = self.to_latent(torch.cat((pooled, count / 9.0), -1))
        return z * (count > 0)

    def decode(self, z, action):
        offset = self.decoder(torch.cat((z, action), -1)).squeeze(-1)
        if self.base is None:
            return offset.sigmoid()
        b = self.base(None, None, action).clamp(1e-5, 1 - 1e-5)
        return (torch.logit(b) + offset).sigmoid()

    def forward(self, context, mask, action):
        return self.decode(self.encode(context, mask), action)


class RidgeLatent(nn.Module):
    """Learn a response basis; infer one latent by regularized least squares.

    The latent depends on a set of history action/retention pairs only. It can
    be cached and passed to a weighing policy; the next action is not an
    encoder input. This is a response representation, not a calibrated
    posterior distribution over physical material parameters.
    """
    def __init__(self, base):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.basis = mlp(4, 8, width=64)
        self.register_buffer("ridge", torch.tensor(0.1))

    def phi(self, action):
        return self.basis(action).tanh()

    def encode(self, context, mask):
        p = self.phi(context[..., :4]) * mask.unsqueeze(-1)
        residual = context[..., 4] - self.base(None, None, context[..., :4])
        gram = p.transpose(-2, -1) @ p
        eye = torch.eye(8, device=p.device, dtype=p.dtype)
        rhs = p.transpose(-2, -1) @ (residual * mask).unsqueeze(-1)
        return torch.linalg.solve(gram + self.ridge * eye, rhs).squeeze(-1)

    def decode(self, z, action):
        return (self.base(None, None, action) + (self.phi(action) * z).sum(-1)).clamp(0, 1)

    def forward(self, context, mask, action):
        return self.decode(self.encode(context, mask), action)


class GroupedResidualSet(nn.Module):
    """Action-grouped context encoder with a shared powder correction code."""
    def __init__(self, base):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.item = mlp(5, 64, width=64)
        self.encoder = mlp(130, 16, width=128)  # two 64-d action pools + two counts
        self.decoder = mlp(20, 1, width=128)

    def encode(self, context, mask):
        base = self.base(None, None, context[..., :4])
        residual = context[..., 4] - base
        h = self.item(torch.cat((context[..., :4], residual.unsqueeze(-1)), -1))
        active = mask.to(h.dtype)
        pools = []
        counts = []
        for kind in (0, 1):
            kind_mask = active * context[..., kind]
            count = kind_mask.sum(-1, keepdim=True)
            pools.append((h * kind_mask.unsqueeze(-1)).sum(-2) / count.clamp_min(1.0))
            counts.append(count / 9.0)
        return self.encoder(torch.cat((*pools, *counts), -1))

    def forward(self, context, mask, action):
        z = self.encode(context, mask)
        base = self.base(None, None, action).clamp(1e-5, 1 - 1e-5)
        correction = self.decoder(torch.cat((z, action), -1)).squeeze(-1)
        return (torch.logit(base) + correction).sigmoid()
