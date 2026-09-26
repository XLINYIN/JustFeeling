"""Construct the 15-D SAC observation from task state and spoon-only context."""

from __future__ import annotations

import numpy as np
import torch


LEGACY_TASK_OBSERVATION_DIM = 8
TASK_WITHOUT_AOR_DIM = 7
POWDER_CONTEXT_DIM = 8
CONTEXT_CONDITIONED_OBSERVATION_DIM = 15
TASK_KEEP_INDICES = (0, 1, 2, 4, 5, 6, 7)


def context_conditioned_observation(observation, context):
    """Remove the legacy AoR channel and append an episode-fixed context."""
    if isinstance(observation, torch.Tensor):
        if observation.shape[-1] != LEGACY_TASK_OBSERVATION_DIM:
            raise ValueError("legacy task observation must have final dimension 8")
        context_tensor = torch.as_tensor(
            context, dtype=observation.dtype, device=observation.device
        )
        if context_tensor.shape != (*observation.shape[:-1], POWDER_CONTEXT_DIM):
            raise ValueError("context shape must match the observation batch and end in 8")
        if not torch.isfinite(context_tensor).all():
            raise ValueError("context must be finite")
        keep = torch.as_tensor(TASK_KEEP_INDICES, device=observation.device)
        return torch.cat((observation.index_select(-1, keep), context_tensor), dim=-1)

    values = np.asarray(observation, dtype=np.float32)
    context_values = np.asarray(context, dtype=np.float32)
    if values.shape[-1] != LEGACY_TASK_OBSERVATION_DIM:
        raise ValueError("legacy task observation must have final dimension 8")
    if context_values.shape != (*values.shape[:-1], POWDER_CONTEXT_DIM):
        raise ValueError("context shape must match the observation batch and end in 8")
    if not np.isfinite(context_values).all():
        raise ValueError("context must be finite")
    return np.concatenate((values[..., TASK_KEEP_INDICES], context_values), axis=-1)
