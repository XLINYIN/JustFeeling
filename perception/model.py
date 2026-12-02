"""Feeling-AoR DeepSet Attention V2, six probes, three dynamic-friction targets."""
from __future__ import annotations
import math
import torch
from torch import nn

MODEL_VERSION = 'feeling_set_v2_six_probe_large_spoon_d06_aor_dynamic_pair_v1'
ACTIONS = ((.1, 5.), (.1, 10.), (.1, 15.), (.15, 5.), (.15, 10.), (.15, 15.))
FEATURE_NAMES = ('incline_deg/30', '(shake_mm-2)/14', '(speed_factor-0.10)/0.15', 'retention_ratio')
TARGET_NAMES = ('aor_deg', 'powder_dynamic_friction', 'spoon_dynamic_friction')
# Fixed physical design bounds, not statistics fitted on validation/test labels.
TARGET_MIN = (20., 0., 0.)
TARGET_MAX = (45., 2.2, .85)


class ResidualItemBlock(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.up = nn.Linear(hidden_dim, hidden_dim * 2)
        self.down = nn.Linear(hidden_dim * 2, hidden_dim)
        self.activation = nn.SiLU()

    def forward(self, value):
        return value + self.down(self.activation(self.up(self.norm(value))))


def selected_features(observations):
    """Six physical observations OR six normalized 4D records; no labels."""
    if len(observations) != len(ACTIONS):
        raise ValueError('Exactly six observations required, one per selected action')
    rows, seen = [], set()
    for item in observations:
        if isinstance(item, dict):
            angle, shake, speed = float(item['incline_deg']), float(item['shake_mm']), float(item['shake_speed_factor'])
            ratio = float(item['retention_ratio'])
            if item.get('valid', True) is not True:
                raise ValueError('Observation is marked invalid')
            row = [angle / 30., (shake - 2.) / 14., (speed - .1) / .15, ratio]
        else:
            if len(item) != 4:
                raise ValueError('Normalized records must have four dimensions')
            row = [float(x) for x in item]
            angle, shake, speed, ratio = row[0] * 30, row[1] * 14 + 2, row[2] * .15 + .1, row[3]
        if not all(math.isfinite(v) for v in row) or not 0 <= ratio <= 1 or not math.isclose(shake, 8., abs_tol=1e-5):
            raise ValueError('Expected finite features, shake8mm and retention in [0,1]')
        matches = [i for i, (v, a) in enumerate(ACTIONS) if math.isclose(speed, v, abs_tol=1e-6) and math.isclose(angle, a, abs_tol=1e-5)]
        if len(matches) != 1 or matches[0] in seen:
            raise ValueError('Duplicate or unknown action in six-probe history')
        seen.add(matches[0]); rows.append(row)
    return rows


class FeelingTripleEncoder(nn.Module):
    def __init__(self, hidden_dim=256, latent_dim=16, feature_dim=4,
                 target_min=TARGET_MIN, target_max=TARGET_MAX):
        super().__init__()
        if feature_dim != 4 or latent_dim != 16 or hidden_dim < 4:
            raise ValueError('Expected 4D input, 16D latent, hidden_dim>=4')
        if len(target_min) != 3 or len(target_max) != 3 or not all(math.isfinite(a+b) and b>a for a,b in zip(target_min,target_max)):
            raise ValueError('Invalid target ranges')
        self.hidden_dim, self.latent_dim = hidden_dim, latent_dim
        self.item_encoder = nn.Sequential(nn.Linear(4, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
                                          ResidualItemBlock(hidden_dim), ResidualItemBlock(hidden_dim))
        self.attention_score = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim // 2),
                                             nn.SiLU(), nn.Linear(hidden_dim // 2, 1))
        self.set_encoder = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim * 2), nn.LayerNorm(hidden_dim * 2), nn.SiLU(),
                                         nn.Linear(hidden_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
                                         nn.Linear(hidden_dim, latent_dim))
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(latent_dim, hidden_dim // 2), nn.SiLU(),
                                                 nn.Linear(hidden_dim // 2, 1)) for _ in TARGET_NAMES])
        self.register_buffer('target_min', torch.tensor(target_min, dtype=torch.float32))
        self.register_buffer('target_span', torch.tensor([b-a for a,b in zip(target_min,target_max)], dtype=torch.float32))

    def get_config(self):
        return dict(hidden_dim=self.hidden_dim, latent_dim=self.latent_dim, feature_dim=4,
                    target_min=self.target_min.cpu().tolist(), target_max=(self.target_min+self.target_span).cpu().tolist())

    def normalize_targets(self, y):
        return (y - self.target_min) / self.target_span

    def forward(self, context, mask=None):
        if context.ndim != 3 or context.shape[-1] != 4 or not context.is_floating_point():
            raise ValueError('Expected floating [batch,6,4] input')
        if mask is None:
            mask = torch.ones(context.shape[:2], dtype=torch.bool, device=context.device)
        if mask.dtype != torch.bool or mask.shape != context.shape[:2] or not mask.any(dim=1).all():
            raise ValueError('Invalid observation mask')
        if not torch.isfinite(context[mask]).all():
            raise ValueError('Nonfinite observation')
        items = self.item_encoder(context.masked_fill(~mask.unsqueeze(-1), 0))
        weights = mask.to(items.dtype).unsqueeze(-1)
        mean_pool = (items * weights).sum(dim=1) / weights.sum(dim=1)
        max_pool = items.masked_fill(~mask.unsqueeze(-1), torch.finfo(items.dtype).min).max(dim=1).values
        logits = self.attention_score(items).squeeze(-1).masked_fill(~mask, torch.finfo(items.dtype).min)
        attention_pool = (items * torch.softmax(logits, dim=1).unsqueeze(-1)).sum(dim=1)
        latent = self.set_encoder(torch.cat((mean_pool, max_pool, attention_pool), dim=-1))
        normalized = torch.sigmoid(torch.cat([head(latent) for head in self.heads], dim=-1))
        return dict(latent=latent, normalized=normalized, physical=self.target_min+normalized*self.target_span)
